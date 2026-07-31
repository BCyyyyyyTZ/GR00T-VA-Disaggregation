from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import queue
import time
import traceback
from typing import Any

import torch

from gr00t.model.va_split_types import Gr00tDenoiseState
from gr00t.serving.va_split.prefix_feature_pool import PrefixFeatureLanePool, SharedPrefixFeatureSlab
from gr00t.serving.va_split.timing import (
    queue_wait_and_transfer_ms,
    synchronize_cuda_if_needed,
    timed_queue_get,
)
from gr00t.serving.va_split.types import (
    ActionResult,
    AEWarmup,
    PrefixReady,
    PrefixSlabReady,
    PrefixSlabInitComplete,
    PrefixSlotReady,
    PrefixSlotMove,
    ReleaseFeature,
    ReleaseFeatures,
    Shutdown,
    WarmupComplete,
    WorkerError,
)

# Online CB uses production num_steps (e.g. 5) for Dynamo guards, but only this
# many step_once calls are needed to cover view_prefix_batch + denoise shapes.
COMPILE_WARMUP_STEP_COUNT = 2


@dataclass
class AERequestState:
    request_id: str
    lane_id: int
    source_slot_id: int
    x_t: torch.Tensor
    step_idx: int
    num_steps: int
    dt: torch.Tensor
    started_ns: int
    timing: dict[str, float]
    ae_step_ms: list[float]
    ae_batch_sizes: list[int]
    lane_compact_ms: float = 0.0


class AEWorker:
    """Runs step-level continuous batching over active GR00T action requests."""

    def __init__(self, model: Any, device: str, max_batch_size: int, max_prefix_slots: int | None = None):
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if max_prefix_slots is None:
            max_prefix_slots = max_batch_size
        if max_prefix_slots <= 0:
            raise ValueError("max_prefix_slots must be positive")
        self._model = model
        self._device = device
        self._max_batch_size = max_batch_size
        self._max_prefix_slots = max_prefix_slots
        self._prefix_lanes = PrefixFeatureLanePool(max_lanes=max_prefix_slots)
        self._shared_prefix_slab: SharedPrefixFeatureSlab | None = None
        self._lanes: list[AERequestState | None] = [None for _ in range(max_prefix_slots)]
        self._active_count = 0
        self.active: dict[str, AERequestState] = {}

    @property
    def can_accept_prefix(self) -> bool:
        return self._active_count < self._max_prefix_slots

    @property
    def has_shared_prefix_slab(self) -> bool:
        return self._shared_prefix_slab is not None

    def can_accept_feature(self, ready: PrefixReady) -> bool:
        if self._has_shared_active_slots:
            return False
        return self.can_accept_prefix and (
            self._active_count == 0 or self._prefix_lanes.is_compatible(ready.feature)
        )

    def can_accept_slot(self, ready: PrefixSlotReady) -> bool:
        return (
            self._shared_prefix_slab is not None
            and self.can_accept_prefix
            and not self._has_copied_active_lanes
            and 0 <= ready.slot_id < self._max_prefix_slots
        )

    def set_shared_prefix_slab(self, ready: PrefixSlabReady) -> None:
        if self.active:
            raise RuntimeError("Cannot replace shared prefix slab while AE requests are active")
        if ready.capacity != self._max_prefix_slots:
            raise ValueError(
                f"shared prefix slab capacity {ready.capacity} does not match AE prefix slots "
                f"{self._max_prefix_slots}"
            )
        self._shared_prefix_slab = SharedPrefixFeatureSlab(ready.feature)

    def add_prefix(self, ready: PrefixReady) -> None:
        if self._active_count >= self._max_prefix_slots:
            raise RuntimeError(f"AE prefix lane pool is full ({self._max_prefix_slots} active requests)")
        if self._has_shared_active_slots:
            raise RuntimeError("Cannot mix copied prefix lanes with shared prefix slots")
        if self._active_count == 0:
            self._prefix_lanes.reset()
        sample_kwargs = dict(ready.sample_kwargs)
        noise = sample_kwargs.get("noise")
        if torch.is_tensor(noise):
            noise = noise.to(self._device)
        timing = _prepare_prefix_timing(ready.timing)

        batch_size = int(ready.feature.backbone_features.shape[0])
        denoise_state = self._model.init_denoise_state(batch_size, noise, ready.num_steps)
        lane_id = self._active_count
        synchronize_cuda_if_needed(self._device)
        ingest_start_ns = time.monotonic_ns()
        self._prefix_lanes.put_lane(lane_id, ready.feature)
        synchronize_cuda_if_needed(self._device)
        timing["prefix_lane_ingest_ms"] = (time.monotonic_ns() - ingest_start_ns) / 1_000_000

        state = AERequestState(
            request_id=ready.request_id,
            lane_id=lane_id,
            source_slot_id=ready.slot_id,
            x_t=denoise_state.x_t,
            step_idx=int(denoise_state.step_idx.reshape(-1)[0].item()),
            num_steps=ready.num_steps,
            dt=denoise_state.dt.reshape(-1)[0:1],
            started_ns=time.monotonic_ns(),
            timing=timing,
            ae_step_ms=[],
            ae_batch_sizes=[],
        )
        self.active[ready.request_id] = state
        self._lanes[lane_id] = state
        self._active_count += 1

    def add_prefix_slot(self, ready: PrefixSlotReady) -> PrefixSlotMove | None:
        if self._shared_prefix_slab is None:
            raise RuntimeError("AE received a prefix slot before shared slab initialization")
        if self._active_count >= self._max_prefix_slots:
            raise RuntimeError(f"AE prefix slot table is full ({self._max_prefix_slots} active requests)")
        if self._has_copied_active_lanes:
            raise RuntimeError("Cannot mix shared prefix slots with copied prefix lanes")
        if ready.slot_id < 0 or ready.slot_id >= self._max_prefix_slots:
            raise ValueError(f"shared prefix slot_id {ready.slot_id} outside AE slot table")
        lane_id = self._active_count
        if ready.slot_id < lane_id:
            raise RuntimeError(
                f"shared prefix slot_id {ready.slot_id} overlaps active dense prefix "
                f"0..{lane_id - 1}"
            )
        if self._lanes[lane_id] is not None:
            raise RuntimeError(f"shared prefix dense lane {lane_id} is already active")

        sample_kwargs = dict(ready.sample_kwargs)
        noise = sample_kwargs.get("noise")
        if torch.is_tensor(noise):
            noise = noise.to(self._device)
        timing = _prepare_prefix_timing(ready.timing)
        move: PrefixSlotMove | None = None
        ingest_ms = 0.0
        if ready.slot_id != lane_id:
            synchronize_cuda_if_needed(self._device)
            ingest_start_ns = time.monotonic_ns()
            self._shared_prefix_slab.move_slot(ready.slot_id, lane_id)
            synchronize_cuda_if_needed(self._device)
            ingest_ms = (time.monotonic_ns() - ingest_start_ns) / 1_000_000
            move = PrefixSlotMove(
                request_id=ready.request_id,
                src_slot_id=ready.slot_id,
                dst_slot_id=lane_id,
            )
        timing["prefix_lane_ingest_ms"] = ingest_ms
        timing["prefix_shared_slab"] = 1.0
        timing["prefix_shared_slot_id"] = float(lane_id)

        denoise_state = self._model.init_denoise_state(1, noise, ready.num_steps)
        state = AERequestState(
            request_id=ready.request_id,
            lane_id=lane_id,
            source_slot_id=lane_id,
            x_t=denoise_state.x_t,
            step_idx=int(denoise_state.step_idx.reshape(-1)[0].item()),
            num_steps=ready.num_steps,
            dt=denoise_state.dt.reshape(-1)[0:1],
            started_ns=time.monotonic_ns(),
            timing=timing,
            ae_step_ms=[],
            ae_batch_sizes=[],
        )
        self.active[ready.request_id] = state
        self._lanes[lane_id] = state
        self._active_count += 1
        return move

    def select_ready_lanes(self) -> list[AERequestState]:
        if self._active_count == 0:
            return []
        if self._has_shared_active_slots:
            return self._select_ready_shared_lanes()
        first = self._lanes[0]
        if first is None:
            raise RuntimeError("AE lane table is not dense")
        lanes: list[AERequestState] = []
        for lane in self._lanes[: min(self._active_count, self._max_batch_size)]:
            if lane is None:
                raise RuntimeError("AE lane table is not dense")
            if lane.num_steps != first.num_steps:
                break
            lanes.append(lane)
        return lanes

    def _select_ready_shared_lanes(self) -> list[AERequestState]:
        first = self._lanes[0]
        if first is None:
            raise RuntimeError("AE shared prefix lanes are not dense")
        lanes: list[AERequestState] = []
        for lane in self._lanes[: min(self._active_count, self._max_batch_size)]:
            if lane is None:
                raise RuntimeError("AE shared prefix lanes are not dense")
            if lane.num_steps != first.num_steps:
                break
            lanes.append(lane)
        return lanes

    def step_once(self) -> tuple[list[ActionResult], list[ReleaseFeature | ReleaseFeatures]]:
        batch = self.select_ready_lanes()
        if not batch:
            return [], []

        synchronize_cuda_if_needed(self._device)
        step_start_ns = time.monotonic_ns()
        if batch[0].source_slot_id >= 0:
            if self._shared_prefix_slab is None:
                raise RuntimeError("AE shared prefix slab is not initialized")
            prefix_batch = self._shared_prefix_slab.view_prefix_batch(batch[0].lane_id, len(batch))
        else:
            prefix_batch = self._prefix_lanes.view_prefix_batch(len(batch))
        denoise_batch = Gr00tDenoiseState(
            x_t=torch.cat([request.x_t for request in batch], dim=0),
            step_idx=torch.tensor(
                [request.step_idx for request in batch],
                device=self._device,
                dtype=torch.int32,
            ),
            num_steps=batch[0].num_steps,
            dt=torch.cat([request.dt.to(self._device) for request in batch], dim=0),
        )
        velocity = self._model.denoise_one_batch(prefix_batch, denoise_batch)

        for row, request in enumerate(batch):
            request.x_t = request.x_t + request.dt.to(request.x_t.device).view(1, 1, 1) * velocity[row : row + 1]
            request.step_idx += 1
        synchronize_cuda_if_needed(self._device)
        step_ms = (time.monotonic_ns() - step_start_ns) / 1_000_000

        results: list[ActionResult] = []
        released: list[ReleaseFeature] = []
        for request in batch:
            request.ae_step_ms.append(step_ms)
            request.ae_batch_sizes.append(len(batch))
            if request.step_idx >= request.num_steps:
                results.append(
                    ActionResult(
                        request_id=request.request_id,
                        actions=request.x_t,
                        timing=_finish_timing(request),
                    )
                )
                released.append(ReleaseFeature(request_id=request.request_id, slot_id=request.source_slot_id))

        if not released:
            return results, []
        if batch[0].source_slot_id >= 0:
            releases = self._remove_shared_lanes(released)
            return results, [releases]
        for lane_id in sorted(
            (request.lane_id for request in batch if request.step_idx >= request.num_steps),
            reverse=True,
        ):
            self._remove_lane(lane_id)
        return results, released

    def warmup_denoise_batch(
        self,
        feature,
        *,
        batch_size: int,
        num_steps: int,
        sample_kwargs: dict[str, Any],
        warmup_step_count: int = COMPILE_WARMUP_STEP_COUNT,
    ) -> float:
        """Warm ``denoise_one_batch`` via the online lane-pool / ``step_once`` path.

        Uses ``add_prefix`` + ``view_prefix_batch`` (same tensor views as CB serving)
        instead of ``repeat_batch`` + a direct denoise call. Runs ``warmup_step_count``
        steps with production ``num_steps`` so Dynamo guards match online.
        """
        if batch_size <= 0:
            raise ValueError("warmup batch_size must be positive")
        if batch_size > self._max_batch_size:
            raise ValueError(
                f"warmup batch_size {batch_size} exceeds AE max batch size {self._max_batch_size}"
            )
        if batch_size > self._max_prefix_slots:
            raise ValueError(
                f"warmup batch_size {batch_size} exceeds AE max prefix slots {self._max_prefix_slots}"
            )
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if warmup_step_count <= 0:
            raise ValueError("warmup_step_count must be positive")
        if warmup_step_count > num_steps:
            raise ValueError(
                f"warmup_step_count {warmup_step_count} exceeds num_steps {num_steps}"
            )

        feature_batch = int(feature.backbone_features.shape[0])
        if feature_batch < 1:
            raise ValueError("warmup feature batch size must be positive")
        row_feature = feature if feature_batch == 1 else feature.narrow_batch(1)

        row_kwargs = dict(sample_kwargs)
        noise = row_kwargs.get("noise")
        if torch.is_tensor(noise) and int(noise.shape[0]) > 1:
            row_kwargs["noise"] = noise.narrow(0, 0, 1)

        if self.active:
            self.clear_active()

        for index in range(batch_size):
            self.add_prefix(
                PrefixReady(
                    request_id=f"warmup-b{batch_size}-{index}",
                    feature=row_feature,
                    num_steps=num_steps,
                    sample_kwargs=row_kwargs,
                    slot_id=-1,
                    timing={},
                )
            )

        step_times: list[float] = []
        try:
            for step_index in range(warmup_step_count):
                if not self.active:
                    raise RuntimeError(
                        "AE warmup lost active lanes before finishing steps "
                        f"(completed {step_index}/{warmup_step_count})"
                    )
                start_ns = time.monotonic_ns()
                self.step_once()
                step_times.append((time.monotonic_ns() - start_ns) / 1_000_000)
        finally:
            if self.active:
                self.clear_active()

        return sum(step_times) / len(step_times) if step_times else 0.0

    def _remove_lane(self, lane_id: int) -> None:
        request = self._lanes[lane_id]
        if request is None:
            raise RuntimeError(f"Cannot remove empty AE lane {lane_id}")
        del self.active[request.request_id]
        if request.source_slot_id >= 0:
            self._lanes[lane_id] = None
            self._active_count -= 1
            return
        last_lane = self._active_count - 1
        if lane_id != last_lane:
            moved = self._lanes[last_lane]
            if moved is None:
                raise RuntimeError(f"Cannot compact empty AE lane {last_lane}")
            synchronize_cuda_if_needed(self._device)
            compact_start_ns = time.monotonic_ns()
            self._prefix_lanes.move_lane(last_lane, lane_id)
            synchronize_cuda_if_needed(self._device)
            moved.lane_compact_ms += (time.monotonic_ns() - compact_start_ns) / 1_000_000
            moved.lane_id = lane_id
            self._lanes[lane_id] = moved
        self._lanes[last_lane] = None
        self._active_count -= 1

    def _remove_shared_lanes(self, released: list[ReleaseFeature]) -> ReleaseFeatures:
        if self._shared_prefix_slab is None:
            raise RuntimeError("Cannot compact shared lanes before slab initialization")
        release_ids = {release.request_id for release in released}
        old_active_count = self._active_count
        survivors: list[AERequestState] = []
        for lane_id, request in enumerate(self._lanes[:old_active_count]):
            if request is None:
                raise RuntimeError(f"AE shared prefix lanes are not dense at lane {lane_id}")
            if request.request_id in release_ids:
                continue
            survivors.append(request)
        for release in released:
            self.active.pop(release.request_id, None)

        moves: list[PrefixSlotMove] = []
        compact_start_ns: int | None = None
        for dst_lane, moved in enumerate(survivors):
            src_lane = moved.lane_id
            if src_lane != dst_lane:
                if compact_start_ns is None:
                    synchronize_cuda_if_needed(self._device)
                    compact_start_ns = time.monotonic_ns()
                self._shared_prefix_slab.move_slot(src_lane, dst_lane)
                moves.append(
                    PrefixSlotMove(
                        request_id=moved.request_id,
                        src_slot_id=src_lane,
                        dst_slot_id=dst_lane,
                    )
                )
                moved.lane_id = dst_lane
                moved.source_slot_id = dst_lane
            self._lanes[dst_lane] = moved
        for lane_id in range(len(survivors), old_active_count):
            self._lanes[lane_id] = None
        self._active_count = len(survivors)

        compact_ms = 0.0
        if compact_start_ns is not None:
            synchronize_cuda_if_needed(self._device)
            compact_ms = (time.monotonic_ns() - compact_start_ns) / 1_000_000
        if moves and compact_ms > 0:
            per_move_ms = compact_ms / len(moves)
            for move in moves:
                moved = self.active.get(move.request_id)
                if moved is not None:
                    moved.lane_compact_ms += per_move_ms
        return ReleaseFeatures(
            released=tuple(released),
            moves=tuple(moves),
            active_count=self._active_count,
        )

    def clear_active(self) -> list[ReleaseFeature]:
        releases = [
            ReleaseFeature(request_id=request_id, slot_id=request.source_slot_id)
            for request_id, request in self.active.items()
        ]
        self.active.clear()
        self._lanes = [None for _ in range(self._max_prefix_slots)]
        self._active_count = 0
        return releases

    @property
    def _has_shared_active_slots(self) -> bool:
        return any(request.source_slot_id >= 0 for request in self.active.values())

    @property
    def _has_copied_active_lanes(self) -> bool:
        return any(request.source_slot_id < 0 for request in self.active.values())


class AEProcess:
    """Queue loop for GR00T AE continuous batching."""

    def __init__(
        self,
        *,
        model: Any,
        device: str,
        prefix_queue,
        result_queue,
        release_queue,
        max_batch_size: int,
        max_prefix_slots: int | None = None,
    ):
        self.worker = AEWorker(
            model=model,
            device=device,
            max_batch_size=max_batch_size,
            max_prefix_slots=max_prefix_slots,
        )
        self._prefix_queue = prefix_queue
        self._result_queue = result_queue
        self._release_queue = release_queue
        self._prefix_backlog: deque[object] = deque()

    def run(self) -> None:
        while True:
            self.drain_prefix_ready(block=not self.worker.active)
            if self.worker.active:
                self.step_active_once()

    def step_active_once(self) -> None:
        try:
            results, releases = self.worker.step_once()
        except Exception as exc:
            self._fail_active_requests(error=str(exc), traceback_text=traceback.format_exc())
            return
        for result in results:
            actions = result.actions.detach().cpu() if torch.is_tensor(result.actions) else result.actions
            timing = dict(result.timing or {})
            timing["_ae_result_enqueue_ns"] = float(time.monotonic_ns())
            self._result_queue.put(replace(result, actions=actions, timing=timing))
        for release in releases:
            self._release_queue.put(release)

    def drain_prefix_ready(self, *, block: bool) -> None:
        while True:
            try:
                message = self._next_prefix_message(block=block)
            except queue.Empty:
                return
            if isinstance(message, Shutdown):
                self._result_queue.put(message)
                raise SystemExit
            if isinstance(message, WorkerError):
                self._result_queue.put(message)
                continue
            if isinstance(message, PrefixSlabReady):
                try:
                    self.worker.set_shared_prefix_slab(message)
                    if message.request_id is not None:
                        self._result_queue.put(
                            PrefixSlabInitComplete(
                                request_id=message.request_id,
                                timing=dict(message.timing or {}),
                            )
                        )
                except Exception as exc:
                    self._result_queue.put(
                        WorkerError(
                            request_id=message.request_id,
                            error=str(exc),
                            traceback=traceback.format_exc(),
                        )
                    )
                if block:
                    block = False
                continue
            if isinstance(message, AEWarmup):
                self._handle_warmup(message)
                if block:
                    block = False
                continue
            if isinstance(message, PrefixSlotReady):
                if not self.worker.can_accept_slot(message):
                    if not self.worker.has_shared_prefix_slab:
                        self._prefix_backlog.append(message)
                        return
                    self._prefix_backlog.appendleft(message)
                    return
                try:
                    move = self.worker.add_prefix_slot(message)
                    if move is not None:
                        self._release_queue.put(
                            ReleaseFeatures(
                                released=(),
                                moves=(move,),
                                active_count=None,
                            )
                        )
                except Exception as exc:
                    self._result_queue.put(
                        WorkerError(
                            request_id=message.request_id,
                            error=str(exc),
                            traceback=traceback.format_exc(),
                        )
                    )
                    self._release_queue.put(
                        ReleaseFeature(request_id=message.request_id, slot_id=message.slot_id)
                    )
                if block:
                    block = False
                if not self.worker.can_accept_prefix:
                    return
                continue
            if not isinstance(message, PrefixReady):
                self._result_queue.put(
                    WorkerError(request_id=None, error=f"Unexpected AE message: {type(message)}")
                )
                continue
            if not self.worker.can_accept_feature(message):
                self._prefix_backlog.appendleft(message)
                return
            try:
                self.worker.add_prefix(message)
            except Exception as exc:
                self._result_queue.put(
                    WorkerError(request_id=message.request_id, error=str(exc), traceback=traceback.format_exc())
                )
                self._release_queue.put(ReleaseFeature(request_id=message.request_id, slot_id=message.slot_id))
            if block:
                block = False
            if not self.worker.can_accept_prefix:
                return

    def _handle_warmup(self, message: AEWarmup) -> None:
        try:
            step_times = []
            for batch_size, repeats in message.batch_plan:
                if repeats <= 0:
                    raise ValueError("warmup repeats must be positive")
                for _ in range(repeats):
                    step_times.append(
                        self.worker.warmup_denoise_batch(
                            message.feature,
                            batch_size=batch_size,
                            num_steps=message.num_steps,
                            sample_kwargs=message.sample_kwargs,
                            warmup_step_count=COMPILE_WARMUP_STEP_COUNT,
                        )
                    )
            self._result_queue.put(
                WarmupComplete(
                    request_id=message.request_id,
                    timing={
                        "ae_warmup_steps": float(len(step_times) * COMPILE_WARMUP_STEP_COUNT),
                        "ae_warmup_step_ms": (
                            sum(step_times) / len(step_times) if step_times else 0.0
                        ),
                        "ae_warmup_step_count": float(COMPILE_WARMUP_STEP_COUNT),
                    },
                )
            )
            self._release_queue.put(ReleaseFeature(request_id=message.request_id, slot_id=-1))
        except Exception as exc:
            if self.worker.active:
                self.worker.clear_active()
            self._result_queue.put(
                WorkerError(
                    request_id=message.request_id,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                )
            )
            self._release_queue.put(ReleaseFeature(request_id=message.request_id, slot_id=-1))

    def _next_prefix_message(self, *, block: bool) -> object:
        if self._prefix_backlog:
            first = self._prefix_backlog[0]
            if isinstance(first, PrefixSlotReady) and not self.worker.has_shared_prefix_slab:
                message, get_start_ns, get_end_ns = timed_queue_get(
                    self._prefix_queue,
                    block=block,
                )
                return _stamp_prefix_get_timing(
                    message, get_start_ns=get_start_ns, get_end_ns=get_end_ns
                )
            return self._prefix_backlog.popleft()
        if not block and not self.worker.can_accept_prefix:
            raise queue.Empty
        message, get_start_ns, get_end_ns = timed_queue_get(self._prefix_queue, block=block)
        return _stamp_prefix_get_timing(message, get_start_ns=get_start_ns, get_end_ns=get_end_ns)

    def _fail_active_requests(self, *, error: str, traceback_text: str) -> None:
        request_ids = list(self.worker.active)
        releases = self.worker.clear_active()
        for request_id in request_ids:
            self._result_queue.put(WorkerError(request_id=request_id, error=error, traceback=traceback_text))
        for release in releases:
            self._release_queue.put(release)


def _stamp_prefix_get_timing(message: object, *, get_start_ns: int, get_end_ns: int) -> object:
    if not isinstance(message, PrefixReady | PrefixSlotReady):
        return message
    timing = dict(message.timing or {})
    timing["_prefix_get_start_ns"] = float(get_start_ns)
    timing["_prefix_get_end_ns"] = float(get_end_ns)
    return replace(message, timing=timing)


def _prepare_prefix_timing(timing: dict[str, float] | None) -> dict[str, float]:
    result = dict(timing or {})
    prefix_enqueue_ns = result.pop("_prefix_enqueue_ns", None)
    prefix_get_start_ns = result.pop("_prefix_get_start_ns", None)
    prefix_get_end_ns = result.pop("_prefix_get_end_ns", None)
    queue_wait_ms, transfer_ms = queue_wait_and_transfer_ms(
        prefix_enqueue_ns, prefix_get_start_ns, prefix_get_end_ns
    )
    result["prefix_queue_wait_ms"] = queue_wait_ms
    result["prefix_transfer_ms"] = transfer_ms
    if prefix_get_end_ns is not None:
        result["prefix_admit_wait_ms"] = max(
            0.0, (time.monotonic_ns() - float(prefix_get_end_ns)) / 1_000_000
        )
    else:
        result["prefix_admit_wait_ms"] = 0.0
    return result


def _finish_timing(request: AERequestState) -> dict[str, float]:
    timing = dict(request.timing)
    if request.ae_step_ms:
        timing["ae_step_ms"] = sum(request.ae_step_ms) / len(request.ae_step_ms)
        timing["ae_step_total_ms"] = sum(request.ae_step_ms)
    if request.ae_batch_sizes:
        timing["ae_effective_batch"] = sum(request.ae_batch_sizes) / len(request.ae_batch_sizes)
    ingest_ms = float(timing.get("prefix_lane_ingest_ms", 0.0))
    compact_ms = float(request.lane_compact_ms)
    timing["prefix_lane_compact_ms"] = compact_ms
    timing["prefix_lane_overhead_ms"] = ingest_ms + compact_ms
    return timing
