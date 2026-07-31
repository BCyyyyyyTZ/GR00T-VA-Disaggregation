from __future__ import annotations

from collections import deque
from collections.abc import Hashable
from dataclasses import dataclass, replace
import copy
import queue
import time
import traceback
from typing import Any

import numpy as np
import torch

from gr00t.model.va_split_types import Gr00tPrefixFeature
from gr00t.serving.va_split.prefix_feature_pool import SharedPrefixFeatureSlab
from gr00t.serving.va_split.timing import synchronize_cuda_if_needed, timed_queue_get, queue_wait_and_transfer_ms
from gr00t.serving.va_split.types import (
    AEWarmup,
    BatchRequestEnvelope,
    PrefixReady,
    PrefixSlabReady,
    PrefixSlotReady,
    ReleaseFeature,
    ReleaseFeatures,
    RequestEnvelope,
    Shutdown,
    VLMInitPrefixSlabRequest,
    VLMWarmupRequest,
    WorkerError,
)


@dataclass
class BatchLiveFeature:
    feature: Gr00tPrefixFeature
    remaining_request_ids: set[str]


class VLMWorker:
    """Builds GR00T prefix features and keeps producer-side tensor references alive."""

    def __init__(self, model: Any, device: str, max_live_features: int | None = None):
        if max_live_features is not None and max_live_features <= 0:
            raise ValueError("max_live_features must be positive")
        self._model = model
        self._device = device
        self._max_live_features = max_live_features
        self.live_features: dict[str, Gr00tPrefixFeature] = {}
        self.live_batches: dict[str, BatchLiveFeature] = {}
        self._request_to_batch: dict[str, str] = {}
        self._shared_slab: SharedPrefixFeatureSlab | None = None
        self._shared_slab_ready_sent = False
        self._free_slot_ids: list[int] | None = None
        self._request_to_slot: dict[str, int] = {}

    @property
    def available_live_feature_slots(self) -> int | None:
        if self._shared_slab is not None:
            assert self._free_slot_ids is not None
            return len(self._free_slot_ids)
        if self._max_live_features is None:
            return None
        return self._max_live_features - len(self.live_features)

    @property
    def max_live_features(self) -> int | None:
        return self._max_live_features

    def has_live_feature_capacity(self, batch_size: int) -> bool:
        available = self.available_live_feature_slots
        return available is None or batch_size <= available

    def _live_feature_full_error(self) -> RuntimeError:
        active_count = (
            len(self._request_to_slot) if self._shared_slab is not None else len(self.live_features)
        )
        return RuntimeError(f"VLM live prefix feature slots are full ({active_count} active features)")

    @property
    def shared_slab_ready_message(self) -> PrefixSlabReady | None:
        if self._shared_slab is None or self._shared_slab_ready_sent:
            return None
        self._shared_slab_ready_sent = True
        return PrefixSlabReady(
            feature=self._shared_slab.feature,
            capacity=self._shared_slab.capacity,
        )

    def initialize_shared_slab(self, feature: Gr00tPrefixFeature) -> None:
        if self._max_live_features is None:
            return
        if self._shared_slab is not None:
            self._shared_slab.validate_compatible(feature)
            return
        self._shared_slab = SharedPrefixFeatureSlab.allocate(
            feature,
            capacity=self._max_live_features,
            copy_feature=False,
        )
        self._free_slot_ids = list(reversed(range(self._max_live_features)))

    def handle_request(self, request: RequestEnvelope) -> PrefixReady | PrefixSlotReady:
        return self.handle_batch([request])[0]

    def handle_batch(self, requests: list[RequestEnvelope]) -> list[PrefixReady | PrefixSlotReady]:
        if not requests:
            raise ValueError("VLMWorker.handle_batch requires at least one request")
        if not self.has_live_feature_capacity(len(requests)):
            raise self._live_feature_full_error()
        request_ids = tuple(request.request_id for request in requests)
        return self._handle_batched_observation(
            batch_id=f"batch-{request_ids[0]}",
            request_ids=request_ids,
            observation=_stack_request_observations([request.observation for request in requests]),
            sample_kwargs=_stack_request_sample_kwargs(requests),
            enqueue_ns_by_row=tuple(request.enqueue_ns for request in requests),
            dequeue_start_ns_by_row=tuple(request.dequeue_start_ns for request in requests),
            dequeue_ns_by_row=tuple(request.dequeue_ns for request in requests),
        )

    def handle_batch_request(self, request: BatchRequestEnvelope) -> list[PrefixReady | PrefixSlotReady]:
        if not self.has_live_feature_capacity(len(request.request_ids)):
            raise self._live_feature_full_error()
        return self._handle_batched_observation(
            batch_id=request.batch_id,
            request_ids=request.request_ids,
            observation=request.observation,
            sample_kwargs=dict(request.sample_kwargs),
            enqueue_ns_by_row=tuple(request.enqueue_ns for _ in request.request_ids),
            dequeue_start_ns_by_row=tuple(request.dequeue_start_ns for _ in request.request_ids),
            dequeue_ns_by_row=tuple(request.dequeue_ns for _ in request.request_ids),
        )

    def handle_warmup_request(self, request: VLMWarmupRequest) -> AEWarmup:
        if not request.batch_plan:
            raise ValueError("VLM warmup batch_plan must not be empty")
        max_batch_size = max(batch_size for batch_size, _repeats in request.batch_plan)
        if max_batch_size <= 0:
            raise ValueError("VLM warmup batch sizes must be positive")
        if not self.has_live_feature_capacity(1):
            raise self._live_feature_full_error()

        observation = _move_tensors_to_device(request.observation, self._device)
        synchronize_cuda_if_needed(self._device)
        feature = self._model.build_prefix_feature(observation)
        synchronize_cuda_if_needed(self._device)

        if int(feature.backbone_features.shape[0]) != 1:
            raise RuntimeError(
                "VLM warmup expects a single uncompiled N1.7 prefix row, got "
                f"{int(feature.backbone_features.shape[0])}"
            )
        self.initialize_shared_slab(feature)
        # Keep a single row: AE compile warmup admits B copies into the lane pool
        # (same view_prefix_batch path as online CB), instead of repeat_batch+narrow.
        batch_id = f"warmup-{request.request_id}"
        self.live_batches[batch_id] = BatchLiveFeature(
            feature=feature,
            remaining_request_ids={request.request_id},
        )
        self.live_features[request.request_id] = feature
        self._request_to_batch[request.request_id] = batch_id
        return AEWarmup(
            request_id=request.request_id,
            feature=feature,
            batch_plan=request.batch_plan,
            num_steps=int(request.sample_kwargs.get("num_steps", _model_num_steps(self._model))),
            sample_kwargs=dict(request.sample_kwargs),
            enqueue_ns=request.enqueue_ns,
        )

    def handle_init_prefix_slab_request(self, request: VLMInitPrefixSlabRequest) -> PrefixSlabReady:
        if self._max_live_features is None:
            raise RuntimeError("Cannot initialize a shared prefix slab without max_live_features")
        observation = _move_tensors_to_device(request.observation, self._device)
        synchronize_cuda_if_needed(self._device)
        start_ns = time.monotonic_ns()
        feature = self._model.build_prefix_feature(observation)
        synchronize_cuda_if_needed(self._device)
        elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000
        if int(feature.backbone_features.shape[0]) < 1:
            raise RuntimeError("VLM slab warmup produced an empty prefix feature batch")
        self.initialize_shared_slab(feature)
        assert self._shared_slab is not None
        self._shared_slab_ready_sent = True
        return PrefixSlabReady(
            request_id=request.request_id,
            feature=self._shared_slab.feature,
            capacity=self._shared_slab.capacity,
            timing={
                "vlm_slab_warmup_ms": elapsed_ms,
                "vlm_slab_capacity": float(self._shared_slab.capacity),
            },
        )

    def _handle_batched_observation(
        self,
        *,
        batch_id: str,
        request_ids: tuple[str, ...],
        observation: dict[str, Any],
        sample_kwargs: dict[str, Any],
        enqueue_ns_by_row: tuple[int, ...],
        dequeue_start_ns_by_row: tuple[int | None, ...],
        dequeue_ns_by_row: tuple[int | None, ...],
    ) -> list[PrefixReady | PrefixSlotReady]:
        if (
            len(enqueue_ns_by_row) != len(request_ids)
            or len(dequeue_start_ns_by_row) != len(request_ids)
            or len(dequeue_ns_by_row) != len(request_ids)
        ):
            raise ValueError("enqueue/dequeue timing must have one entry per request id")

        observation = _move_tensors_to_device(observation, self._device)
        synchronize_cuda_if_needed(self._device)
        start_ns = time.monotonic_ns()
        feature = self._model.build_prefix_feature(observation)
        synchronize_cuda_if_needed(self._device)
        elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000

        batch_size = int(feature.backbone_features.shape[0])
        if batch_size != len(request_ids):
            raise RuntimeError(
                f"VLM prefix batch size {batch_size} does not match {len(request_ids)} request ids"
            )

        self.initialize_shared_slab(feature)
        use_shared_slab = self._shared_slab is not None
        num_steps = int(sample_kwargs.get("num_steps", _model_num_steps(self._model)))
        ready_messages = []
        for row, request_id in enumerate(request_ids):
            enqueue_ns = enqueue_ns_by_row[row]
            dequeue_start_ns = dequeue_start_ns_by_row[row]
            dequeue_ns = dequeue_ns_by_row[row] or enqueue_ns
            queue_wait_ms, transfer_ms = _vlm_request_queue_timings(
                enqueue_ns=enqueue_ns,
                dequeue_start_ns=dequeue_start_ns,
                dequeue_ns=dequeue_ns,
            )
            slot_id = -1
            if use_shared_slab:
                slot_id = self._acquire_shared_slot()
                assert self._shared_slab is not None
                self._shared_slab.write_slot(slot_id, _prefix_feature_row_view(feature, row))
                self._request_to_slot[request_id] = slot_id
            else:
                self.live_features[request_id] = feature
                self._request_to_batch[request_id] = batch_id
                if batch_id not in self.live_batches:
                    self.live_batches[batch_id] = BatchLiveFeature(
                        feature=feature,
                        remaining_request_ids=set(request_ids),
                    )
            timing = {
                "vlm_prefix_forward_ms": elapsed_ms,
                "vlm_effective_batch": float(batch_size),
                "vlm_request_queue_wait_ms": queue_wait_ms,
                "vlm_request_transfer_ms": transfer_ms,
                "vlm_queue_wait_ms": max(0.0, (start_ns - dequeue_ns) / 1_000_000),
            }
            if use_shared_slab:
                timing["prefix_shared_slot_id"] = float(slot_id)
                ready_messages.append(
                    PrefixSlotReady(
                        request_id=request_id,
                        slot_id=slot_id,
                        num_steps=num_steps,
                        sample_kwargs=_sample_kwargs_for_row(sample_kwargs, row, batch_size),
                        timing=timing,
                    )
                )
                continue
            ready_messages.append(
                PrefixReady(
                    request_id=request_id,
                    feature=_prefix_feature_row_view(feature, row),
                    num_steps=num_steps,
                    sample_kwargs=_sample_kwargs_for_row(sample_kwargs, row, batch_size),
                    timing=timing,
                )
            )
        if use_shared_slab:
            synchronize_cuda_if_needed(self._device)
        return ready_messages

    def release(self, release: ReleaseFeature) -> None:
        if self._shared_slab is not None:
            self._request_to_slot.pop(release.request_id, None)
            self._rebuild_shared_free_slots()
        self.live_features.pop(release.request_id, None)
        batch_id = self._request_to_batch.pop(release.request_id, None)
        if batch_id is None:
            return
        live_batch = self.live_batches.get(batch_id)
        if live_batch is None:
            return
        live_batch.remaining_request_ids.discard(release.request_id)
        if not live_batch.remaining_request_ids:
            del self.live_batches[batch_id]

    def release_features(self, release: ReleaseFeatures) -> None:
        if self._shared_slab is None:
            for item in release.released:
                self.release(item)
            return
        released_ids = {item.request_id for item in release.released}
        for item in release.released:
            self._request_to_slot.pop(item.request_id, None)
            self.live_features.pop(item.request_id, None)
            batch_id = self._request_to_batch.pop(item.request_id, None)
            if batch_id is not None:
                live_batch = self.live_batches.get(batch_id)
                if live_batch is not None:
                    live_batch.remaining_request_ids.discard(item.request_id)
                    if not live_batch.remaining_request_ids:
                        del self.live_batches[batch_id]
        for move in release.moves:
            if move.request_id in released_ids:
                continue
            self._request_to_slot[move.request_id] = move.dst_slot_id
        self._rebuild_shared_free_slots()

    def _acquire_shared_slot(self) -> int:
        if self._free_slot_ids is None or not self._free_slot_ids:
            raise RuntimeError(
                f"VLM shared prefix slab is full ({len(self._request_to_slot)} active slots)"
            )
        return self._free_slot_ids.pop()

    def _rebuild_shared_free_slots(self) -> None:
        if self._shared_slab is None:
            return
        used_slots = set(self._request_to_slot.values())
        # Reserve the dense prefix needed by active + already-sent-but-not-yet-admitted requests.
        # This prevents VLM from overwriting rows that AE will compact/admit into.
        dense_reserve = len(self._request_to_slot)
        free_slots = [
            slot_id
            for slot_id in range(dense_reserve, self._shared_slab.capacity)
            if slot_id not in used_slots
        ]
        self._free_slot_ids = list(reversed(free_slots))


class VLMProcess:
    """Queue loop for short-window FCFS VLM prefix batching."""

    def __init__(
        self,
        *,
        model: Any,
        device: str,
        request_queue,
        prefix_queue,
        release_queue,
        max_batch_size: int = 8,
        max_wait_ms: float = 1.0,
        max_live_features: int | None = None,
    ):
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be non-negative")
        self.worker = VLMWorker(model=model, device=device, max_live_features=max_live_features)
        self._request_queue = request_queue
        self._prefix_queue = prefix_queue
        self._release_queue = release_queue
        self._max_batch_size = max_batch_size
        self._max_wait_ms = max_wait_ms
        self._backlog: deque[Any] = deque()

    def run(self) -> None:
        while True:
            self._drain_releases()
            available_slots = self.worker.available_live_feature_slots
            if available_slots is not None and available_slots <= 0:
                time.sleep(0.001)
                continue
            self._prefetch_request_backlog(max_messages=self._max_batch_size)
            try:
                message = self._next_request_message(timeout=0.01)
            except queue.Empty:
                continue
            if isinstance(message, Shutdown):
                self._prefix_queue.put(message)
                return
            if isinstance(message, VLMWarmupRequest):
                try:
                    self._prefix_queue.put(self.worker.handle_warmup_request(message))
                except Exception as exc:
                    self._prefix_queue.put(
                        WorkerError(
                            request_id=message.request_id,
                            error=str(exc),
                            traceback=traceback.format_exc(),
                        )
                    )
                continue
            if isinstance(message, VLMInitPrefixSlabRequest):
                try:
                    self._prefix_queue.put(self.worker.handle_init_prefix_slab_request(message))
                except Exception as exc:
                    self._prefix_queue.put(
                        WorkerError(
                            request_id=message.request_id,
                            error=str(exc),
                            traceback=traceback.format_exc(),
                        )
                    )
                continue
            if isinstance(message, BatchRequestEnvelope):
                if not self._defer_until_live_feature_capacity(message, len(message.request_ids)):
                    continue
                try:
                    for ready in self.worker.handle_batch_request(message):
                        self._put_prefix_ready(ready)
                except Exception as exc:
                    for request_id in message.request_ids:
                        self._prefix_queue.put(
                            WorkerError(request_id=request_id, error=str(exc), traceback=traceback.format_exc())
                        )
                continue
            if not isinstance(message, RequestEnvelope):
                self._prefix_queue.put(
                    WorkerError(request_id=None, error=f"Unexpected VLM message: {type(message)}")
                )
                continue
            if not self._defer_until_live_feature_capacity(message, 1):
                continue
            requests = [message]
            shutdown_after_batch = False
            try:
                requests, shutdown_after_batch = self._collect_fcfs_batch(message)
                for ready in self.worker.handle_batch(requests):
                    self._put_prefix_ready(ready)
            except Exception as exc:
                for request in requests:
                    self._prefix_queue.put(
                        WorkerError(
                            request_id=request.request_id,
                            error=str(exc),
                            traceback=traceback.format_exc(),
                        )
                    )
            if shutdown_after_batch:
                self._prefix_queue.put(Shutdown())
                return

    def _drain_releases(self) -> None:
        while True:
            try:
                message = self._release_queue.get_nowait()
            except queue.Empty:
                return
            if isinstance(message, ReleaseFeature):
                self.worker.release(message)
            elif isinstance(message, ReleaseFeatures):
                self.worker.release_features(message)

    def _put_prefix_ready(self, ready: PrefixReady | PrefixSlotReady) -> None:
        if isinstance(ready, PrefixSlotReady):
            slab_message = self.worker.shared_slab_ready_message
            if slab_message is not None:
                self._prefix_queue.put(slab_message)
        timing = dict(ready.timing or {})
        timing["_prefix_enqueue_ns"] = float(time.monotonic_ns())
        self._prefix_queue.put(replace(ready, timing=timing))

    def _collect_fcfs_batch(self, first_request: RequestEnvelope) -> tuple[list[RequestEnvelope], bool]:
        requests = [first_request]
        compatibility_key = _request_compatibility_key(first_request)
        shutdown_after_batch = False
        available_slots = self.worker.available_live_feature_slots
        max_batch_size = self._max_batch_size if available_slots is None else min(self._max_batch_size, available_slots)
        self._prefetch_request_backlog(max_messages=max_batch_size - len(requests))
        deadline_ns = time.monotonic_ns() + int(self._max_wait_ms * 1_000_000)

        while len(requests) < max_batch_size:
            try:
                message = self._next_fcfs_candidate(deadline_ns)
            except queue.Empty:
                break
            if isinstance(message, Shutdown):
                shutdown_after_batch = True
                break
            if not isinstance(message, RequestEnvelope):
                self._backlog.appendleft(message)
                break
            if _request_compatibility_key(message) != compatibility_key:
                self._backlog.appendleft(message)
                break
            requests.append(message)

        return requests, shutdown_after_batch

    def _prefetch_request_backlog(self, *, max_messages: int) -> None:
        for _ in range(max(0, max_messages)):
            try:
                message, get_start_ns, get_end_ns = timed_queue_get(self._request_queue, block=False)
                self._backlog.append(
                    _mark_dequeued_message(message, get_start_ns=get_start_ns, get_end_ns=get_end_ns)
                )
            except queue.Empty:
                return

    def _next_fcfs_candidate(self, deadline_ns: int) -> Any:
        if self._max_wait_ms == 0:
            return self._next_request_message_nowait()
        remaining_s = (deadline_ns - time.monotonic_ns()) / 1_000_000_000
        if remaining_s <= 0:
            raise queue.Empty
        return self._next_request_message(timeout=remaining_s)

    def _next_request_message(self, *, timeout: float) -> Any:
        if self._backlog:
            return self._backlog.popleft()
        message, get_start_ns, get_end_ns = timed_queue_get(self._request_queue, timeout=timeout)
        return _mark_dequeued_message(message, get_start_ns=get_start_ns, get_end_ns=get_end_ns)

    def _next_request_message_nowait(self) -> Any:
        if self._backlog:
            return self._backlog.popleft()
        message, get_start_ns, get_end_ns = timed_queue_get(self._request_queue, block=False)
        return _mark_dequeued_message(message, get_start_ns=get_start_ns, get_end_ns=get_end_ns)

    def _defer_until_live_feature_capacity(self, message: Any, batch_size: int) -> bool:
        available = self.worker.available_live_feature_slots
        if available is None or batch_size <= available:
            return True
        max_live_features = self.worker.max_live_features
        if max_live_features is not None and batch_size > max_live_features:
            request_ids = message.request_ids if isinstance(message, BatchRequestEnvelope) else (message.request_id,)
            for request_id in request_ids:
                self._prefix_queue.put(
                    WorkerError(
                        request_id=request_id,
                        error=f"Prefix batch size {batch_size} exceeds VLM live feature capacity {max_live_features}",
                    )
                )
            return False
        self._backlog.appendleft(message)
        time.sleep(0.001)
        return False


def _model_num_steps(model: Any) -> int:
    action_head = getattr(model, "action_head", None)
    num_steps = getattr(action_head, "num_inference_timesteps", None)
    if num_steps is None:
        num_steps = getattr(model, "num_inference_timesteps", None)
    if num_steps is None:
        return 4
    return int(num_steps)


def _mark_dequeued_message(message: Any, *, get_start_ns: int, get_end_ns: int) -> Any:
    if isinstance(message, RequestEnvelope | BatchRequestEnvelope):
        return replace(message, dequeue_start_ns=get_start_ns, dequeue_ns=get_end_ns)
    return message


def _vlm_request_queue_timings(
    *,
    enqueue_ns: int,
    dequeue_start_ns: int | None,
    dequeue_ns: int,
) -> tuple[float, float]:
    # Same attribution as queue_wait_and_transfer_ms: exclude blocked empty-queue
    # wait from transfer when dequeue_start precedes enqueue.
    if dequeue_start_ns is None:
        return max(0.0, (dequeue_ns - enqueue_ns) / 1_000_000), 0.0
    return queue_wait_and_transfer_ms(enqueue_ns, dequeue_start_ns, dequeue_ns)


def _move_tensors_to_device(value: Any, device: str) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_tensors_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_tensors_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_tensors_to_device(item, device) for item in value)
    return value


def _stack_request_observations(observations: list[dict[str, Any]]) -> dict[str, Any]:
    return _cat_tree(observations)


def _stack_request_sample_kwargs(requests: list[RequestEnvelope]) -> dict[str, Any]:
    first_kwargs = requests[0].sample_kwargs
    if any(set(request.sample_kwargs) != set(first_kwargs) for request in requests):
        raise ValueError("Cannot batch requests with different sample kwarg keys")
    stacked: dict[str, Any] = {}
    for key in first_kwargs:
        values = [request.sample_kwargs[key] for request in requests]
        first = values[0]
        if torch.is_tensor(first):
            if key == "noise" and first.ndim == 3:
                stacked[key] = torch.cat(values, dim=0)
            else:
                if any(not torch.equal(value, first) for value in values):
                    raise ValueError(f"Cannot batch requests with different tensor sample kwarg {key!r}")
                stacked[key] = first
        else:
            if any(value != first for value in values):
                raise ValueError(f"Cannot batch requests with different sample kwarg {key!r}")
            stacked[key] = first
    return stacked


def _cat_tree(values: list[Any]) -> Any:
    first = values[0]
    if isinstance(first, dict):
        return {key: _cat_tree([value[key] for value in values]) for key in first}
    if torch.is_tensor(first):
        return torch.cat(values, dim=0)
    if isinstance(first, np.ndarray):
        return np.concatenate(values, axis=0)
    if isinstance(first, tuple):
        return tuple(_cat_tree([value[index] for value in values]) for index in range(len(first)))
    if isinstance(first, list):
        merged = []
        for value in values:
            merged.extend(copy.deepcopy(value))
        return merged
    return first


def _prefix_feature_row_view(feature: Gr00tPrefixFeature, row: int) -> Gr00tPrefixFeature:
    return Gr00tPrefixFeature(
        backbone_features=feature.backbone_features.narrow(0, row, 1),
        backbone_attention_mask=(
            feature.backbone_attention_mask.narrow(0, row, 1)
            if feature.backbone_attention_mask is not None
            else None
        ),
        state_features=feature.state_features.narrow(0, row, 1),
        embodiment_id=feature.embodiment_id.narrow(0, row, 1),
        image_mask=(
            feature.image_mask.narrow(0, row, 1)
            if feature.image_mask is not None
            else None
        ),
    )


def _sample_kwargs_for_row(sample_kwargs: dict[str, Any], row: int, batch_size: int) -> dict[str, Any]:
    row_kwargs = dict(sample_kwargs)
    noise = row_kwargs.get("noise")
    if torch.is_tensor(noise) and noise.ndim == 3 and int(noise.shape[0]) == batch_size:
        row_kwargs["noise"] = noise.narrow(0, row, 1)
    return row_kwargs


def _request_compatibility_key(request: RequestEnvelope) -> Hashable:
    return (
        _tree_compatibility_key(request.observation, include_scalar_values=False),
        _sample_kwargs_compatibility_key(request.sample_kwargs),
    )


def _tree_compatibility_key(value: Any, *, include_scalar_values: bool = True) -> Hashable:
    if isinstance(value, dict):
        return tuple(
            (key, _tree_compatibility_key(value[key], include_scalar_values=include_scalar_values))
            for key in sorted(value)
        )
    if torch.is_tensor(value):
        batchless_shape = tuple(value.shape[1:]) if value.ndim > 0 else tuple(value.shape)
        return ("tensor", batchless_shape, str(value.dtype))
    if isinstance(value, np.ndarray):
        batchless_shape = tuple(value.shape[1:]) if value.ndim > 0 else tuple(value.shape)
        return ("ndarray", batchless_shape, str(value.dtype))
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


def _sample_kwargs_compatibility_key(sample_kwargs: dict[str, Any]) -> Hashable:
    key_items = []
    for key in sorted(sample_kwargs):
        value = sample_kwargs[key]
        if torch.is_tensor(value):
            shape = tuple(value.shape[1:]) if key == "noise" and value.ndim == 3 else tuple(value.shape)
            key_items.append((key, "tensor", shape, str(value.dtype)))
        else:
            key_items.append((key, type(value).__name__, repr(value)))
    return tuple(key_items)
