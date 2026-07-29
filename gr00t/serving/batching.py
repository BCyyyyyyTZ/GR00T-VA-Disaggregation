from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import queue
import threading
import time
import traceback
import uuid
from typing import Any

import numpy as np
import torch

from gr00t.model.policy import BasePolicy


@dataclass
class _BatchingRequest:
    request_id: str
    observation: dict[str, Any]
    enqueue_ns: int
    event: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None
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
        self._policy = policy
        self._max_batch_size = max_batch_size
        self._max_wait_ms = max_wait_ms
        self._result_timeout_s = result_timeout_s
        self._queue: queue.Queue[object] = queue.Queue()
        self._backlog: deque[object] = deque()
        self._closed = False
        self._last_policy_timing = threading.local()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def get_action(self, observations: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("Monolithic batching policy is shut down")
        request = _BatchingRequest(
            request_id=str(uuid.uuid4()),
            observation=observations,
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
        compatibility_key = _observation_compatibility_key(head.observation)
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
            if _observation_compatibility_key(candidate.observation) != compatibility_key:
                self._backlog.appendleft(candidate)
                break
            batch.append(candidate)
        return batch

    def _process_batch(self, batch: list[_BatchingRequest]) -> None:
        start_ns = time.monotonic_ns()
        try:
            batched_observation = _stack_observations([request.observation for request in batch])
            forward_start_ns = time.monotonic_ns()
            batched_result = self._policy.get_action(batched_observation)
            forward_ms = (time.monotonic_ns() - forward_start_ns) / 1_000_000
            row_results = _split_batched_result(batched_result, len(batch))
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


def _stack_observations(observations: list[dict[str, Any]]) -> dict[str, Any]:
    return _cat_tree(observations)


def _cat_tree(values: list[Any]) -> Any:
    first = values[0]
    if isinstance(first, dict):
        return {key: _cat_tree([value[key] for value in values]) for key in first}
    if torch.is_tensor(first):
        return torch.stack(values, dim=0)
    if isinstance(first, np.ndarray):
        return np.stack(values, axis=0)
    if isinstance(first, tuple):
        return tuple(_cat_tree([value[index] for value in values]) for index in range(len(first)))
    if isinstance(first, list):
        if not first or not isinstance(first[0], (dict, list, tuple)) and not torch.is_tensor(first[0]):
            return np.stack([np.asarray(value) for value in values], axis=0)
        return [_cat_tree([value[index] for value in values]) for index in range(len(first))]
    return first


def _split_batched_result(result: dict[str, Any], batch_size: int) -> list[dict[str, Any]]:
    rows = [dict() for _ in range(batch_size)]
    for key, value in result.items():
        if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == batch_size:
            for row in range(batch_size):
                rows[row][key] = value[row]
        elif isinstance(value, np.ndarray) and value.ndim > 0 and int(value.shape[0]) == batch_size:
            for row in range(batch_size):
                rows[row][key] = value[row]
        else:
            for row in range(batch_size):
                rows[row][key] = value
    return rows


def _observation_compatibility_key(observation: dict[str, Any]):
    return _tree_compatibility_key(observation)


def _tree_compatibility_key(value: Any):
    if isinstance(value, dict):
        return tuple((key, _tree_compatibility_key(value[key])) for key in sorted(value))
    if torch.is_tensor(value):
        return ("tensor", tuple(value.shape), str(value.dtype))
    if isinstance(value, np.ndarray):
        return ("ndarray", tuple(value.shape), str(value.dtype))
    if isinstance(value, tuple):
        return tuple(_tree_compatibility_key(item) for item in value)
    if isinstance(value, list):
        return tuple(_tree_compatibility_key(item) for item in value)
    return (type(value).__name__, repr(value))
