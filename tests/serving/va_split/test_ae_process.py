from __future__ import annotations

import queue

import torch

from gr00t.model.va_split_types import Gr00tDenoiseState, Gr00tPrefixFeature
from gr00t.serving.va_split.ae_process import AEProcess, AEWorker
from gr00t.serving.va_split.types import (
    PrefixReady,
    PrefixSlabReady,
    PrefixSlotReady,
    ReleaseFeatures,
    WorkerError,
)


class FakeAEModel:
    def __init__(self):
        self.batch_sizes = []

    def init_denoise_state(self, batch_size, noise, num_steps):
        if noise is None:
            noise = torch.zeros(batch_size, 2, 1)
        return Gr00tDenoiseState(
            x_t=noise,
            step_idx=torch.zeros(batch_size, dtype=torch.int32),
            num_steps=num_steps,
            dt=torch.full((batch_size,), 1.0 / num_steps),
        )

    def denoise_one_batch(self, prefix_batch, denoise_batch):
        self.batch_sizes.append(denoise_batch.x_t.shape[0])
        return torch.ones_like(denoise_batch.x_t)


class FailingStepModel(FakeAEModel):
    def denoise_one_batch(self, prefix_batch, denoise_batch):
        raise RuntimeError("bad step")


class SimpleQueue:
    def __init__(self, messages=()):
        self._messages = list(messages)
        self.items = []

    def get(self, block=True):
        if not block and not self._messages:
            raise queue.Empty
        if not self._messages:
            raise queue.Empty
        return self._messages.pop(0)

    def get_nowait(self):
        return self.get(block=False)

    def put(self, item):
        self.items.append(item)


def _ready(request_id: str, *, num_steps: int = 1) -> PrefixReady:
    return PrefixReady(
        request_id=request_id,
        feature=Gr00tPrefixFeature(
            backbone_features=torch.ones(1, 3, 4),
            backbone_attention_mask=torch.ones(1, 3, dtype=torch.bool),
            state_features=torch.zeros(1, 1, 4),
            embodiment_id=torch.zeros(1, dtype=torch.long),
        ),
        num_steps=num_steps,
        sample_kwargs={"noise": torch.zeros(1, 2, 1)},
        timing={"vlm_prefix_forward_ms": 1.0},
    )


def _ready_with_prefix_len(request_id: str, prefix_len: int) -> PrefixReady:
    return PrefixReady(
        request_id=request_id,
        feature=Gr00tPrefixFeature(
            backbone_features=torch.ones(1, prefix_len, 4),
            backbone_attention_mask=torch.ones(1, prefix_len, dtype=torch.bool),
            state_features=torch.zeros(1, 1, 4),
            embodiment_id=torch.zeros(1, dtype=torch.long),
        ),
        num_steps=1,
        sample_kwargs={"noise": torch.zeros(1, 2, 1)},
    )


def _slab(capacity: int = 4) -> PrefixSlabReady:
    return PrefixSlabReady(
        capacity=capacity,
        feature=Gr00tPrefixFeature(
            backbone_features=torch.arange(capacity * 3 * 4, dtype=torch.float32).reshape(capacity, 3, 4),
            backbone_attention_mask=torch.ones(capacity, 3, dtype=torch.bool),
            state_features=torch.zeros(capacity, 1, 4),
            embodiment_id=torch.zeros(capacity, dtype=torch.long),
        ),
    )


def _slot_ready(request_id: str, slot_id: int, *, num_steps: int = 1) -> PrefixSlotReady:
    return PrefixSlotReady(
        request_id=request_id,
        slot_id=slot_id,
        num_steps=num_steps,
        sample_kwargs={"noise": torch.zeros(1, 2, 1)},
        timing={"vlm_prefix_forward_ms": 1.0},
    )


def test_ae_worker_warmup_uses_lane_pool_and_multiple_steps():
    model = FakeAEModel()
    worker = AEWorker(model=model, device="cpu", max_batch_size=4, max_prefix_slots=4)
    feature = Gr00tPrefixFeature(
        backbone_features=torch.ones(1, 3, 4),
        backbone_attention_mask=torch.ones(1, 3, dtype=torch.bool),
        state_features=torch.zeros(1, 1, 4),
        embodiment_id=torch.zeros(1, dtype=torch.long),
    )

    step_ms = worker.warmup_denoise_batch(
        feature,
        batch_size=3,
        num_steps=5,
        sample_kwargs={"noise": torch.zeros(1, 2, 1)},
        warmup_step_count=2,
    )

    assert step_ms >= 0.0
    # Two step_once calls at batch=3.
    assert model.batch_sizes == [3, 3]
    assert worker.active == {}


def test_ae_worker_warmup_rejects_batch_larger_than_prefix_slots():
    worker = AEWorker(model=FakeAEModel(), device="cpu", max_batch_size=8, max_prefix_slots=2)
    feature = Gr00tPrefixFeature(
        backbone_features=torch.ones(1, 3, 4),
        backbone_attention_mask=None,
        state_features=torch.zeros(1, 1, 4),
        embodiment_id=torch.zeros(1, dtype=torch.long),
    )
    try:
        worker.warmup_denoise_batch(
            feature,
            batch_size=3,
            num_steps=5,
            sample_kwargs={},
            warmup_step_count=2,
        )
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "prefix slots" in str(exc)


def test_ae_worker_batches_two_ready_requests_for_one_step():
    model = FakeAEModel()
    worker = AEWorker(model=model, device="cpu", max_batch_size=2)
    worker.add_prefix(_ready("req-1"))
    worker.add_prefix(_ready("req-2"))

    results, releases = worker.step_once()

    assert model.batch_sizes == [2]
    assert [result.request_id for result in results] == ["req-1", "req-2"]
    assert [release.request_id for release in releases] == ["req-1", "req-2"]
    for result in results:
        torch.testing.assert_close(result.actions, torch.ones(1, 2, 1))
        assert result.timing["ae_effective_batch"] == 2.0
    assert worker.active == {}


def test_ae_worker_shared_slots_use_stable_slab_views_without_ingest_or_compact():
    model = FakeAEModel()
    worker = AEWorker(model=model, device="cpu", max_batch_size=4, max_prefix_slots=4)
    worker.set_shared_prefix_slab(_slab(4))
    worker.add_prefix_slot(_slot_ready("req-0", 0))
    worker.add_prefix_slot(_slot_ready("req-1", 1))

    results, releases = worker.step_once()

    assert model.batch_sizes == [2]
    assert [result.request_id for result in results] == ["req-0", "req-1"]
    assert len(releases) == 1
    assert isinstance(releases[0], ReleaseFeatures)
    assert [release.slot_id for release in releases[0].released] == [0, 1]
    assert releases[0].moves == ()
    assert releases[0].active_count == 0
    assert worker.active == {}
    assert all(result.timing["prefix_lane_ingest_ms"] == 0.0 for result in results)
    assert all(result.timing["prefix_lane_compact_ms"] == 0.0 for result in results)
    assert all(result.timing["prefix_shared_slab"] == 1.0 for result in results)


def test_ae_worker_shared_slots_compact_finished_holes_to_dense_prefix():
    model = FakeAEModel()
    worker = AEWorker(model=model, device="cpu", max_batch_size=4, max_prefix_slots=4)
    worker.set_shared_prefix_slab(_slab(4))
    worker.add_prefix_slot(_slot_ready("req-0", 0, num_steps=1))
    worker.add_prefix_slot(_slot_ready("req-1", 1, num_steps=2))
    worker.add_prefix_slot(_slot_ready("req-2", 2, num_steps=2))

    results, releases = worker.step_once()

    assert model.batch_sizes == [1]
    assert [result.request_id for result in results] == ["req-0"]
    assert len(releases) == 1
    release = releases[0]
    assert isinstance(release, ReleaseFeatures)
    assert [item.request_id for item in release.released] == ["req-0"]
    assert [(move.request_id, move.src_slot_id, move.dst_slot_id) for move in release.moves] == [
        ("req-1", 1, 0),
        ("req-2", 2, 1),
    ]
    assert release.active_count == 2
    assert [worker._lanes[index].request_id for index in range(worker._active_count)] == [
        "req-1",
        "req-2",
    ]


def test_ae_worker_keeps_mixed_num_steps_from_sharing_wrong_denominator():
    model = FakeAEModel()
    worker = AEWorker(model=model, device="cpu", max_batch_size=2)
    worker.add_prefix(_ready("req-1", num_steps=1))
    worker.add_prefix(_ready("req-2", num_steps=2))

    results, releases = worker.step_once()

    assert model.batch_sizes == [1]
    assert [result.request_id for result in results] == ["req-1"]
    assert [release.request_id for release in releases] == ["req-1"]
    assert list(worker.active) == ["req-2"]
    assert worker.active["req-2"].lane_id == 0


def test_ae_process_releases_active_features_when_step_fails():
    process = AEProcess(
        model=FailingStepModel(),
        device="cpu",
        prefix_queue=SimpleQueue(),
        result_queue=SimpleQueue(),
        release_queue=SimpleQueue(),
        max_batch_size=2,
    )
    process.worker.add_prefix(_ready("req-1"))
    process.worker.add_prefix(_ready("req-2"))

    process.step_active_once()

    assert [item.request_id for item in process._result_queue.items] == ["req-1", "req-2"]
    assert all(isinstance(item, WorkerError) for item in process._result_queue.items)
    assert [item.request_id for item in process._release_queue.items] == ["req-1", "req-2"]
    assert process.worker.active == {}


def test_ae_process_defers_incompatible_prefix_shape_until_worker_is_idle():
    prefix_queue = SimpleQueue([_ready_with_prefix_len("req-1", 3), _ready_with_prefix_len("req-2", 4)])
    process = AEProcess(
        model=FakeAEModel(),
        device="cpu",
        prefix_queue=prefix_queue,
        result_queue=SimpleQueue(),
        release_queue=SimpleQueue(),
        max_batch_size=1,
        max_prefix_slots=2,
    )

    process.drain_prefix_ready(block=True)

    assert list(process.worker.active) == ["req-1"]
    assert process._prefix_backlog[0].request_id == "req-2"

    process.step_active_once()
    process.drain_prefix_ready(block=True)
    process.step_active_once()

    assert [item.request_id for item in process._result_queue.items] == ["req-1", "req-2"]
    assert [item.request_id for item in process._release_queue.items] == ["req-1", "req-2"]
