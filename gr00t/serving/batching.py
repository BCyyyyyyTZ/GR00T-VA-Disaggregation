from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import copy
import inspect
import queue
import threading
import time
import traceback
import uuid
from typing import Any

import numpy as np
import torch

try:
    from gr00t.policy.policy import BasePolicy
except ImportError:  # pragma: no cover - compatibility with N1.5-only trees
    from gr00t.model.policy import BasePolicy


@dataclass
class _BatchingRequest:
    request_id: str
    observation: dict[str, Any]
    options: dict[str, Any] | None
    batched_observation: bool
    enqueue_ns: int
    event: threading.Event = field(default_factory=threading.Event)
    result: Any | None = None
    timing: dict[str, float] | None = None
    error: BaseException | None = None


class MonolithicBatchingPolicy(BasePolicy):
    """FCFS serving-time batching wrapper for the existing monolithic policy path."""

    def __init__(
        self,
        policy: BasePolicy,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 1.0,
        result_timeout_s: float = 120.0,
    ):
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be non-negative")
        try:
            super().__init__(strict=getattr(policy, "strict", False))
        except TypeError:  # N1.5 BasePolicy has no __init__.
            pass
        self._policy = policy
        self._policy_accepts_options = _callable_accepts_options(policy.get_action)
        self._max_batch_size = max_batch_size
        self._max_wait_ms = max_wait_ms
        self._result_timeout_s = result_timeout_s
        self._queue: queue.Queue[object] = queue.Queue()
        self._backlog: deque[object] = deque()
        self._closed = False
        self._last_policy_timing = threading.local()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def check_observation(self, observation: dict[str, Any]) -> None:
        if hasattr(self._policy, "check_observation"):
            self._policy.check_observation(observation)

    def check_action(self, action: dict[str, Any]) -> None:
        if hasattr(self._policy, "check_action"):
            self._policy.check_action(action)

    def _get_action(
        self,
        observation: dict[str, Any],
        options: dict[str, Any] | None = None,
    ) -> Any:
        return self.get_action(observation, options)

    def get_action(
        self,
        observations: dict[str, Any],
        options: dict[str, Any] | None = None,
    ) -> Any:
        if self._closed:
            raise RuntimeError("Monolithic batching policy is shut down")
        request = _BatchingRequest(
            request_id=str(uuid.uuid4()),
            observation=observations,
            options=options,
            batched_observation=_observation_is_batched(observations),
            enqueue_ns=time.monotonic_ns(),
        )
        self._queue.put(request)
        if not request.event.wait(self._result_timeout_s):
            raise TimeoutError(f"Timed out waiting for batched policy result {request.request_id}")
        if request.error is not None:
            raise RuntimeError(f"Batched policy request failed: {request.error}") from request.error
        self._last_policy_timing.value = dict(request.timing or {})
        assert request.result is not None
        return request.result

    def get_modality_config(self):
        return self._policy.get_modality_config()

    def get_last_policy_timing(self) -> dict[str, float]:
        return dict(getattr(self._last_policy_timing, "value", {}))

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        if hasattr(self._policy, "reset"):
            return self._policy.reset(options)
        return {}

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(_ShutdownBatcher())
        self._worker.join(timeout=5)
        if hasattr(self._policy, "shutdown"):
            self._policy.shutdown()

    def close(self) -> None:
        self.shutdown()

    def _run(self) -> None:
        while True:
            try:
                message = self._next_message(block=True)
            except queue.Empty:
                continue
            if isinstance(message, _ShutdownBatcher):
                return
            if not isinstance(message, _BatchingRequest):
                continue
            batch = self._collect_fcfs_batch(message)
            self._process_batch(batch)

    def _collect_fcfs_batch(self, head: _BatchingRequest) -> list[_BatchingRequest]:
        batch = [head]
        compatibility_key = _request_compatibility_key(head)
        deadline_ns = time.monotonic_ns() + int(self._max_wait_ms * 1_000_000)
        while len(batch) < self._max_batch_size:
            try:
                candidate = self._next_fcfs_candidate(deadline_ns)
            except queue.Empty:
                break
            if isinstance(candidate, _ShutdownBatcher):
                self._backlog.appendleft(candidate)
                break
            if not isinstance(candidate, _BatchingRequest):
                continue
            if _request_compatibility_key(candidate) != compatibility_key:
                self._backlog.appendleft(candidate)
                break
            batch.append(candidate)
        return batch

    def _process_batch(self, batch: list[_BatchingRequest]) -> None:
        start_ns = time.monotonic_ns()
        try:
            batched_observation = _stack_observations(
                [request.observation for request in batch],
                already_batched=batch[0].batched_observation,
            )
            batched_options = _stack_request_options(batch)
            forward_start_ns = time.monotonic_ns()
            batched_result = _call_policy_get_action(
                self._policy,
                batched_observation,
                batched_options,
                accepts_options=self._policy_accepts_options,
            )
            forward_ms = (time.monotonic_ns() - forward_start_ns) / 1_000_000
            row_results = _split_batched_result(batched_result, batch)
            for request, result in zip(batch, row_results, strict=True):
                request.result = result
                request.timing = {
                    "baseline_batch_wait_ms": max(0.0, (start_ns - request.enqueue_ns) / 1_000_000),
                    "baseline_batch_forward_ms": forward_ms,
                    "baseline_effective_batch": float(len(batch)),
                    "policy_effective_batch": float(len(batch)),
                }
                request.event.set()
        except Exception as exc:
            error = RuntimeError(f"{exc}\n{traceback.format_exc()}")
            for request in batch:
                request.error = error
                request.event.set()

    def _next_fcfs_candidate(self, deadline_ns: int) -> object:
        if self._max_wait_ms == 0:
            return self._next_message(block=False)
        remaining_s = (deadline_ns - time.monotonic_ns()) / 1_000_000_000
        if remaining_s <= 0:
            raise queue.Empty
        return self._next_message(block=True, timeout=remaining_s)

    def _next_message(self, *, block: bool, timeout: float | None = None) -> object:
        if self._backlog:
            return self._backlog.popleft()
        if timeout is None:
            return self._queue.get(block=block)
        return self._queue.get(block=block, timeout=timeout)


@dataclass(frozen=True)
class _ShutdownBatcher:
    pass


def _stack_observations(
    observations: list[dict[str, Any]],
    *,
    already_batched: bool,
) -> dict[str, Any]:
    return _cat_tree(observations, already_batched=already_batched)


def _cat_tree(values: list[Any], *, already_batched: bool) -> Any:
    first = values[0]
    if isinstance(first, dict):
        return {
            key: _cat_tree([value[key] for value in values], already_batched=already_batched)
            for key in first
        }
    if torch.is_tensor(first):
        return torch.cat(values, dim=0) if already_batched else torch.stack(values, dim=0)
    if isinstance(first, np.ndarray):
        return np.concatenate(values, axis=0) if already_batched else np.stack(values, axis=0)
    if isinstance(first, tuple):
        if already_batched:
            merged = []
            for value in values:
                merged.extend(value)
            return tuple(copy.deepcopy(merged))
        return tuple(copy.deepcopy(value) for value in values)
    if isinstance(first, list):
        if already_batched:
            merged = []
            for value in values:
                merged.extend(copy.deepcopy(value))
            return merged
        return [copy.deepcopy(value) for value in values]
    return first


def _split_batched_result(result: Any, batch: list[_BatchingRequest]) -> list[Any]:
    batch_size = len(batch)
    if isinstance(result, tuple) and len(result) == 2:
        action, info = result
        row_actions = _split_batched_action(action, batch)
        row_infos = _split_batched_info(info, batch)
        return [(row_actions[row], row_infos[row]) for row in range(batch_size)]
    return _split_batched_action(result, batch)


def _split_batched_action(result: Any, batch: list[_BatchingRequest]) -> list[dict[str, Any]]:
    batch_size = len(batch)
    rows = [dict() for _ in range(batch_size)]
    if not isinstance(result, dict):
        return [result for _ in range(batch_size)]
    for key, value in result.items():
        if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == batch_size:
            for row in range(batch_size):
                rows[row][key] = value[row : row + 1] if batch[row].batched_observation else value[row]
        elif isinstance(value, np.ndarray) and value.ndim > 0 and int(value.shape[0]) == batch_size:
            for row in range(batch_size):
                rows[row][key] = value[row : row + 1] if batch[row].batched_observation else value[row]
        else:
            for row in range(batch_size):
                rows[row][key] = value
    return rows


def _split_batched_info(info: Any, batch: list[_BatchingRequest]) -> list[Any]:
    batch_size = len(batch)
    if isinstance(info, dict):
        rows = [dict() for _ in range(batch_size)]
        for key, value in info.items():
            if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == batch_size:
                for row in range(batch_size):
                    rows[row][key] = value[row : row + 1] if batch[row].batched_observation else value[row]
            elif isinstance(value, np.ndarray) and value.ndim > 0 and int(value.shape[0]) == batch_size:
                for row in range(batch_size):
                    rows[row][key] = value[row : row + 1] if batch[row].batched_observation else value[row]
            else:
                for row in range(batch_size):
                    rows[row][key] = value
        return rows
    return [info for _ in range(batch_size)]


def _observation_compatibility_key(observation: dict[str, Any]):
    return _tree_compatibility_key(observation, include_scalar_values=False)


def _request_compatibility_key(request: _BatchingRequest):
    return (
        request.batched_observation,
        _observation_compatibility_key(request.observation),
        _options_compatibility_key(request.options),
    )


def _tree_compatibility_key(value: Any, *, include_scalar_values: bool = True):
    if isinstance(value, dict):
        return tuple(
            (key, _tree_compatibility_key(value[key], include_scalar_values=include_scalar_values))
            for key in sorted(value)
        )
    if torch.is_tensor(value):
        return ("tensor", tuple(value.shape), str(value.dtype))
    if isinstance(value, np.ndarray):
        return ("ndarray", tuple(value.shape), str(value.dtype))
    if isinstance(value, tuple):
        return (
            "tuple",
            len(value),
            tuple(
                _tree_compatibility_key(item, include_scalar_values=include_scalar_values)
                for item in value
            ),
        )
    if isinstance(value, list):
        return (
            "list",
            len(value),
            tuple(
                _tree_compatibility_key(item, include_scalar_values=include_scalar_values)
                for item in value
            ),
        )
    if include_scalar_values:
        return (type(value).__name__, repr(value))
    return (type(value).__name__,)


def _options_compatibility_key(options: dict[str, Any] | None):
    if not options:
        return ()
    return _tree_compatibility_key(options, include_scalar_values=True)


def _stack_request_options(batch: list[_BatchingRequest]) -> dict[str, Any] | None:
    options_list = [request.options or {} for request in batch]
    if not any(options_list):
        return None
    first_keys = set(options_list[0])
    if any(set(options) != first_keys for options in options_list):
        raise ValueError("Cannot batch requests with different option keys")
    return {
        key: _cat_tree(
            [options[key] for options in options_list],
            already_batched=batch[0].batched_observation,
        )
        for key in sorted(first_keys)
    }


def _callable_accepts_options(fn) -> bool:
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return True
    for parameter in parameters:
        if parameter.kind == inspect.Parameter.VAR_KEYWORD or parameter.name == "options":
            return True
    return False


def _call_policy_get_action(
    policy: BasePolicy,
    observation: dict[str, Any],
    options: dict[str, Any] | None,
    *,
    accepts_options: bool,
) -> Any:
    if accepts_options:
        return policy.get_action(observation, options)
    if options:
        raise ValueError("Batched policy options were provided, but the wrapped policy does not accept options")
    return policy.get_action(observation)


def _observation_is_batched(observation: dict[str, Any]) -> bool:
    for path, value in _iter_named_leaves(observation):
        if not (torch.is_tensor(value) or isinstance(value, np.ndarray)):
            continue
        leaf_path = ".".join(path)
        if "state" in leaf_path:
            return value.ndim >= 3
        if "video" in leaf_path:
            return value.ndim >= 5
    return True


def _iter_named_leaves(value: Any, path: tuple[str, ...] = ()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _iter_named_leaves(child, (*path, str(key)))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _iter_named_leaves(child, (*path, str(index)))
    else:
        yield path, value
