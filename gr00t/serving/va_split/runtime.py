from __future__ import annotations

from collections.abc import Callable
import contextlib
from dataclasses import replace
import os
import threading
import time
import uuid

import torch

from gr00t.serving.va_split.ae_process import AEProcess, AEWorker
from gr00t.serving.va_split.timing import queue_wait_and_transfer_ms, timed_queue_get
from gr00t.serving.va_split.types import (
    ActionResult,
    BatchRequestEnvelope,
    PrefixSlotReady,
    PrefixSlabInitComplete,
    ReleaseFeature,
    ReleaseFeatures,
    RequestEnvelope,
    Shutdown,
    VLMInitPrefixSlabRequest,
    VLMWarmupRequest,
    WarmupComplete,
    WorkerError,
)
from gr00t.serving.va_split.vlm_process import VLMProcess, VLMWorker


class LocalVASplitRuntime:
    """In-process runtime that exercises the same VLM/AE split as process mode."""

    def __init__(
        self,
        *,
        model,
        device: str,
        max_ae_batch_size: int = 999,
        max_prefix_slots: int | None = None,
    ):
        self.vlm_worker = VLMWorker(model=model, device=device, max_live_features=max_prefix_slots)
        self.ae_worker = AEWorker(
            model=model,
            device=device,
            max_batch_size=max_ae_batch_size,
            max_prefix_slots=max_prefix_slots,
        )

    def infer(self, observation: dict, sample_kwargs: dict) -> ActionResult:
        request_id = str(uuid.uuid4())
        ready = self.vlm_worker.handle_request(
            RequestEnvelope(
                request_id=request_id,
                observation=observation,
                sample_kwargs=dict(sample_kwargs),
                enqueue_ns=time.monotonic_ns(),
            )
        )
        self._admit_vlm_ready(ready)
        while request_id in self.ae_worker.active:
            results, releases = self.ae_worker.step_once()
            for release in releases:
                self._release_vlm_feature(release)
            for result in results:
                if result.request_id == request_id:
                    return result
        raise RuntimeError(f"Request {request_id} finished without an ActionResult")

    def infer_batch(self, observation: dict, sample_kwargs: dict) -> ActionResult:
        batch_size = _observation_batch_size(observation)
        batch_id = str(uuid.uuid4())
        request_ids = tuple(f"{batch_id}:{row}" for row in range(batch_size))
        ready_messages = self.vlm_worker.handle_batch_request(
            BatchRequestEnvelope(
                batch_id=batch_id,
                request_ids=request_ids,
                observation=observation,
                sample_kwargs=dict(sample_kwargs),
                enqueue_ns=time.monotonic_ns(),
            )
        )
        for ready in ready_messages:
            self._admit_vlm_ready(ready)
        results_by_id: dict[str, ActionResult] = {}
        while len(results_by_id) < batch_size:
            results, releases = self.ae_worker.step_once()
            for release in releases:
                self._release_vlm_feature(release)
            for result in results:
                results_by_id[result.request_id] = result
        return _combine_ordered_results(batch_id, request_ids, results_by_id)

    def warmup_ae(
        self,
        observation: dict,
        sample_kwargs: dict,
        batch_plan: tuple[tuple[int, int], ...],
    ) -> dict[str, float]:
        if not batch_plan:
            return {}
        warmup = self.vlm_worker.handle_warmup_request(
            VLMWarmupRequest(
                request_id=f"warmup-{uuid.uuid4()}",
                observation=observation,
                batch_plan=batch_plan,
                sample_kwargs=dict(sample_kwargs),
                enqueue_ns=time.monotonic_ns(),
            )
        )
        step_times = []
        try:
            from gr00t.serving.va_split.ae_process import COMPILE_WARMUP_STEP_COUNT

            for batch_size, repeats in batch_plan:
                if repeats <= 0:
                    raise ValueError("warmup repeats must be positive")
                for _ in range(repeats):
                    step_times.append(
                        self.ae_worker.warmup_denoise_batch(
                            warmup.feature,
                            batch_size=batch_size,
                            num_steps=warmup.num_steps,
                            sample_kwargs=warmup.sample_kwargs,
                            warmup_step_count=COMPILE_WARMUP_STEP_COUNT,
                        )
                    )
            return {
                "ae_warmup_steps": float(len(step_times) * COMPILE_WARMUP_STEP_COUNT),
                "ae_warmup_step_ms": sum(step_times) / len(step_times) if step_times else 0.0,
                "ae_warmup_step_count": float(COMPILE_WARMUP_STEP_COUNT),
            }
        finally:
            self.vlm_worker.release(ReleaseFeature(request_id=warmup.request_id, slot_id=-1))

    def init_prefix_slab(self, observation: dict, sample_kwargs: dict | None = None) -> dict[str, float]:
        if self.vlm_worker.max_live_features is None:
            return {}
        request = VLMInitPrefixSlabRequest(
            request_id=f"slab-warmup-{uuid.uuid4()}",
            observation=observation,
            sample_kwargs=dict(sample_kwargs or {}),
            enqueue_ns=time.monotonic_ns(),
        )
        ready = self.vlm_worker.handle_init_prefix_slab_request(request)
        self.ae_worker.set_shared_prefix_slab(ready)
        return dict(ready.timing or {})

    def _admit_vlm_ready(self, ready) -> None:
        if isinstance(ready, PrefixSlotReady):
            slab_message = self.vlm_worker.shared_slab_ready_message
            if slab_message is not None:
                self.ae_worker.set_shared_prefix_slab(slab_message)
            move = self.ae_worker.add_prefix_slot(ready)
            if move is not None:
                self.vlm_worker.release_features(
                    ReleaseFeatures(released=(), moves=(move,), active_count=None)
                )
        else:
            self.ae_worker.add_prefix(ready)

    def _release_vlm_feature(self, release: ReleaseFeature | ReleaseFeatures) -> None:
        if isinstance(release, ReleaseFeatures):
            self.vlm_worker.release_features(release)
        else:
            self.vlm_worker.release(release)

    def shutdown(self) -> None:
        return

    def reset(self) -> None:
        return


def _prepare_model(model_factory: Callable[[], object], device: str):
    model = model_factory()
    if hasattr(model, "to"):
        model = model.to(device)
    if hasattr(model, "eval"):
        model.eval()
    return model


def _apply_env_updates(env_updates: dict[str, str | None] | None) -> None:
    for key, value in (env_updates or {}).items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _run_vlm_process(
    model_factory,
    device,
    request_queue,
    prefix_queue,
    release_queue,
    max_vlm_batch_size,
    max_vlm_wait_ms,
    max_live_features,
    env_updates=None,
) -> None:
    _apply_env_updates(env_updates)
    model = _prepare_model(model_factory, device)
    VLMProcess(
        model=model,
        device=device,
        request_queue=request_queue,
        prefix_queue=prefix_queue,
        release_queue=release_queue,
        max_batch_size=max_vlm_batch_size,
        max_wait_ms=max_vlm_wait_ms,
        max_live_features=max_live_features,
    ).run()


def _run_ae_process(
    model_factory,
    device,
    prefix_queue,
    result_queue,
    release_queue,
    max_ae_batch_size,
    max_prefix_slots,
    env_updates=None,
) -> None:
    _apply_env_updates(env_updates)
    model = _prepare_model(model_factory, device)
    AEProcess(
        model=model,
        device=device,
        prefix_queue=prefix_queue,
        result_queue=result_queue,
        release_queue=release_queue,
        max_batch_size=max_ae_batch_size,
        max_prefix_slots=max_prefix_slots,
    ).run()


class ProcessVASplitRuntime:
    """Queue-based VLM/AE process runtime."""

    def __init__(
        self,
        *,
        model_factory: Callable[[], object],
        vlm_model_factory: Callable[[], object] | None = None,
        ae_model_factory: Callable[[], object] | None = None,
        device: str,
        max_ae_batch_size: int = 999,
        max_vlm_batch_size: int = 8,
        max_vlm_wait_ms: float = 1.0,
        max_prefix_slots: int | None = None,
        start_method: str = "spawn",
        result_timeout_s: float = 120.0,
        vlm_env_updates: dict[str, str | None] | None = None,
        ae_env_updates: dict[str, str | None] | None = None,
    ):
        if max_prefix_slots is None:
            max_prefix_slots = max_vlm_batch_size * 3
        self._result_timeout_s = result_timeout_s
        self._pending_results: dict[str, ActionResult] = {}
        self._pending_errors: dict[str | None, WorkerError] = {}
        self._shutdown_seen = False
        self._closed = False
        self._condition = threading.Condition()

        ctx = torch.multiprocessing.get_context(start_method)
        self._request_queue = ctx.Queue()
        self._prefix_queue = ctx.Queue()
        self._result_queue = ctx.Queue()
        self._release_queue = ctx.Queue()
        if vlm_model_factory is None:
            vlm_model_factory = model_factory
        if ae_model_factory is None:
            ae_model_factory = model_factory
        self._vlm_process = ctx.Process(
            target=_run_vlm_process,
            args=(
                vlm_model_factory,
                device,
                self._request_queue,
                self._prefix_queue,
                self._release_queue,
                max_vlm_batch_size,
                max_vlm_wait_ms,
                max_prefix_slots,
                vlm_env_updates,
            ),
            daemon=True,
        )
        self._ae_process = ctx.Process(
            target=_run_ae_process,
            args=(
                ae_model_factory,
                device,
                self._prefix_queue,
                self._result_queue,
                self._release_queue,
                max_ae_batch_size,
                max_prefix_slots,
                ae_env_updates,
            ),
            daemon=True,
        )
        self._vlm_process.start()
        self._ae_process.start()
        self._result_thread = threading.Thread(target=self._collect_results, daemon=True)
        self._result_thread.start()

    def infer(self, observation: dict, sample_kwargs: dict) -> ActionResult:
        if self._closed:
            raise RuntimeError("VA split runtime is shut down")
        request_id = str(uuid.uuid4())
        self._request_queue.put(
            RequestEnvelope(
                request_id=request_id,
                observation=observation,
                sample_kwargs=dict(sample_kwargs),
                enqueue_ns=time.monotonic_ns(),
            )
        )
        return self._wait_for_result(request_id)

    def infer_batch(self, observation: dict, sample_kwargs: dict) -> ActionResult:
        if self._closed:
            raise RuntimeError("VA split runtime is shut down")
        batch_size = _observation_batch_size(observation)
        batch_id = str(uuid.uuid4())
        request_ids = tuple(f"{batch_id}:{row}" for row in range(batch_size))
        self._request_queue.put(
            BatchRequestEnvelope(
                batch_id=batch_id,
                request_ids=request_ids,
                observation=observation,
                sample_kwargs=dict(sample_kwargs),
                enqueue_ns=time.monotonic_ns(),
            )
        )
        results_by_id = {request_id: self._wait_for_result(request_id) for request_id in request_ids}
        return _combine_ordered_results(batch_id, request_ids, results_by_id)

    def warmup_ae(
        self,
        observation: dict,
        sample_kwargs: dict,
        batch_plan: tuple[tuple[int, int], ...],
    ) -> dict[str, float]:
        if self._closed:
            raise RuntimeError("VA split runtime is shut down")
        if not batch_plan:
            return {}
        request_id = f"warmup-{uuid.uuid4()}"
        self._request_queue.put(
            VLMWarmupRequest(
                request_id=request_id,
                observation=observation,
                batch_plan=batch_plan,
                sample_kwargs=dict(sample_kwargs),
                enqueue_ns=time.monotonic_ns(),
            )
        )
        return self._wait_for_warmup(request_id)

    def init_prefix_slab(self, observation: dict, sample_kwargs: dict | None = None) -> dict[str, float]:
        if self._closed:
            raise RuntimeError("VA split runtime is shut down")
        request_id = f"slab-warmup-{uuid.uuid4()}"
        self._request_queue.put(
            VLMInitPrefixSlabRequest(
                request_id=request_id,
                observation=observation,
                sample_kwargs=dict(sample_kwargs or {}),
                enqueue_ns=time.monotonic_ns(),
            )
        )
        return self._wait_for_warmup(request_id)

    def _wait_for_result(self, request_id: str) -> ActionResult:
        deadline = time.monotonic() + self._result_timeout_s
        with self._condition:
            while True:
                if request_id in self._pending_results:
                    return self._pending_results.pop(request_id)
                if request_id in self._pending_errors:
                    raise _worker_error_to_runtime_error(self._pending_errors.pop(request_id))
                if None in self._pending_errors:
                    raise _worker_error_to_runtime_error(self._pending_errors[None])
                if self._shutdown_seen:
                    raise RuntimeError("VA split worker shut down before producing a result")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for VA split result {request_id}")
                self._condition.wait(timeout=remaining)

    def _wait_for_warmup(self, request_id: str) -> dict[str, float]:
        deadline = time.monotonic() + self._result_timeout_s
        with self._condition:
            while True:
                if request_id in self._pending_results:
                    result = self._pending_results.pop(request_id)
                    return dict(result.timing or {})
                if request_id in self._pending_errors:
                    raise _worker_error_to_runtime_error(self._pending_errors.pop(request_id))
                if None in self._pending_errors:
                    raise _worker_error_to_runtime_error(self._pending_errors[None])
                if self._shutdown_seen:
                    raise RuntimeError("VA split worker shut down before completing warmup")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for VA split warmup {request_id}")
                self._condition.wait(timeout=remaining)

    def _collect_results(self) -> None:
        while True:
            try:
                message, get_start_ns, get_end_ns = timed_queue_get(self._result_queue)
            except (EOFError, OSError):
                return
            with self._condition:
                if isinstance(message, ActionResult):
                    self._pending_results[message.request_id] = _mark_collected_result(
                        message,
                        get_start_ns=get_start_ns,
                        get_end_ns=get_end_ns,
                    )
                elif isinstance(message, WarmupComplete):
                    self._pending_results[message.request_id] = ActionResult(
                        request_id=message.request_id,
                        actions=None,
                        timing=dict(message.timing or {}),
                    )
                elif isinstance(message, PrefixSlabInitComplete):
                    self._pending_results[message.request_id] = ActionResult(
                        request_id=message.request_id,
                        actions=None,
                        timing=dict(message.timing or {}),
                    )
                elif isinstance(message, WorkerError):
                    self._pending_errors[message.request_id] = message
                elif isinstance(message, Shutdown):
                    self._shutdown_seen = True
                self._condition.notify_all()
            if isinstance(message, Shutdown):
                return

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._request_queue.put(Shutdown())
        for process in (self._vlm_process, self._ae_process):
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
        self._result_thread.join(timeout=5)

    def reset(self) -> None:
        return


def _observation_batch_size(observation: dict) -> int:
    for value in _iter_leaves(observation):
        if torch.is_tensor(value) or hasattr(value, "shape"):
            return int(value.shape[0])
    raise ValueError("Cannot infer observation batch size")


def _iter_leaves(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from _iter_leaves(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_leaves(child)
    else:
        yield value


def _worker_error_to_runtime_error(error: WorkerError) -> RuntimeError:
    detail = f"\n{error.traceback}" if error.traceback else ""
    return RuntimeError(f"VA split worker failed for {error.request_id}: {error.error}{detail}")


def _combine_ordered_results(
    batch_id: str,
    request_ids: tuple[str, ...],
    results_by_id: dict[str, ActionResult],
) -> ActionResult:
    ordered = [results_by_id[request_id] for request_id in request_ids]
    actions = torch.cat([result.actions for result in ordered], dim=0)
    timing = _aggregate_batch_timing(
        [dict(result.timing or {}) for result in ordered],
        batch_size=len(request_ids),
    )
    return ActionResult(request_id=batch_id, actions=actions, timing=timing)


def _aggregate_batch_timing(row_timings: list[dict[str, float]], *, batch_size: int) -> dict[str, float]:
    timing: dict[str, float] = {
        "effective_batch": float(batch_size),
        "policy_effective_batch": float(batch_size),
    }
    for key in (
        "vlm_prefix_forward_ms",
        "vlm_queue_wait_ms",
        "vlm_effective_batch",
        "ae_step_ms",
        "ae_step_total_ms",
        "vlm_request_queue_wait_ms",
        "vlm_request_transfer_ms",
        "prefix_queue_wait_ms",
        "prefix_transfer_ms",
        "prefix_admit_wait_ms",
        "prefix_lane_ingest_ms",
        "prefix_lane_compact_ms",
        "prefix_lane_overhead_ms",
        "prefix_shared_slab",
        "prefix_shared_slot_id",
        "ae_result_queue_wait_ms",
        "ae_result_transfer_ms",
        "va_split_transfer_ms",
        "va_split_queue_wait_ms",
    ):
        values = [float(row[key]) for row in row_timings if key in row]
        if values:
            timing[key] = sum(values) / len(values)
    ae_batch_values = [float(row["ae_effective_batch"]) for row in row_timings if "ae_effective_batch" in row]
    if ae_batch_values:
        timing["ae_effective_batch"] = sum(ae_batch_values) / len(ae_batch_values)
        timing["ae_effective_batch_mean"] = timing["ae_effective_batch"]
    return timing


def _mark_collected_result(
    result: ActionResult,
    *,
    get_start_ns: int | None = None,
    get_end_ns: int | None = None,
) -> ActionResult:
    timing = dict(result.timing or {})
    enqueue_ns = timing.pop("_ae_result_enqueue_ns", None)
    queue_wait_ms, transfer_ms = queue_wait_and_transfer_ms(enqueue_ns, get_start_ns, get_end_ns)
    timing["ae_result_queue_wait_ms"] = queue_wait_ms
    timing["ae_result_transfer_ms"] = transfer_ms
    timing["va_split_queue_wait_ms"] = queue_wait_ms
    timing["va_split_transfer_ms"] = transfer_ms
    return replace(result, timing=timing)
