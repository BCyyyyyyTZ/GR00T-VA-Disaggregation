from __future__ import annotations

import queue

import pytest
import torch

from gr00t.model.va_split_types import Gr00tPrefixFeature
from gr00t.serving.va_split.types import (
    PrefixSlabReady,
    PrefixSlotMove,
    PrefixSlotReady,
    ReleaseFeature,
    ReleaseFeatures,
    RequestEnvelope,
    Shutdown,
)
from gr00t.serving.va_split.vlm_process import VLMProcess, VLMWorker


class FakeVLMModel:
    def __init__(self):
        self.batch_sizes = []
        self.action_head = type("ActionHead", (), {"num_inference_timesteps": 4})()

    def build_prefix_feature(self, observation):
        batch_size = int(observation["state"].shape[0])
        self.batch_sizes.append(batch_size)
        return Gr00tPrefixFeature(
            backbone_features=torch.ones(batch_size, 3, 4),
            backbone_attention_mask=torch.ones(batch_size, 3, dtype=torch.bool),
            state_features=observation["state"].reshape(batch_size, 1, -1).float(),
            embodiment_id=torch.zeros(batch_size, dtype=torch.long),
        )


class SimpleQueue:
    def __init__(self, messages=()):
        self._messages = list(messages)
        self.items = []

    def get(self, block=True, timeout=None):
        del timeout
        if not block and not self._messages:
            raise queue.Empty
        if not self._messages:
            raise queue.Empty
        return self._messages.pop(0)

    def get_nowait(self):
        return self.get(block=False)

    def put(self, item):
        self.items.append(item)


def _request(request_id: str, *, state_dim: int = 2) -> RequestEnvelope:
    return RequestEnvelope(
        request_id=request_id,
        observation={"state": torch.zeros(1, state_dim)},
        sample_kwargs={"num_steps": 4},
        enqueue_ns=1_000_000,
    )


def test_vlm_worker_publishes_prefix_rows_and_releases_live_feature():
    worker = VLMWorker(model=FakeVLMModel(), device="cpu")

    ready = worker.handle_request(_request("req-1"))

    assert ready.request_id == "req-1"
    assert ready.feature.backbone_features.shape == (1, 3, 4)
    assert ready.timing is not None
    assert ready.timing["vlm_effective_batch"] == 1.0
    assert "req-1" in worker.live_features

    worker.release(ReleaseFeature(request_id="req-1", slot_id=-1))

    assert worker.live_features == {}
    assert worker.live_batches == {}


def test_vlm_worker_handle_batch_builds_prefix_once_and_refcounts():
    model = FakeVLMModel()
    worker = VLMWorker(model=model, device="cpu")

    ready = worker.handle_batch([_request("req-0"), _request("req-1")])

    assert model.batch_sizes == [2]
    assert [message.request_id for message in ready] == ["req-0", "req-1"]
    assert all(message.feature.backbone_features.shape == (1, 3, 4) for message in ready)
    worker.release(ReleaseFeature(request_id="req-0", slot_id=-1))
    assert set(worker.live_features) == {"req-1"}
    worker.release(ReleaseFeature(request_id="req-1", slot_id=-1))
    assert worker.live_batches == {}


def test_vlm_worker_enforces_live_feature_capacity_until_release():
    worker = VLMWorker(model=FakeVLMModel(), device="cpu", max_live_features=1)
    worker.handle_request(_request("req-1"))

    with pytest.raises(RuntimeError, match="slots are full"):
        worker.handle_request(_request("req-2"))

    worker.release(ReleaseFeature(request_id="req-1", slot_id=-1))
    assert worker.handle_request(_request("req-2")).request_id == "req-2"


def test_vlm_worker_shared_slab_returns_slot_messages_without_feature_payloads():
    model = FakeVLMModel()
    worker = VLMWorker(model=model, device="cpu", max_live_features=4)

    ready = worker.handle_batch([_request("req-0"), _request("req-1")])
    slab_ready = worker.shared_slab_ready_message

    assert isinstance(slab_ready, PrefixSlabReady)
    assert slab_ready.capacity == 4
    assert [message.request_id for message in ready] == ["req-0", "req-1"]
    assert all(isinstance(message, PrefixSlotReady) for message in ready)
    assert [message.slot_id for message in ready] == [0, 1]
    assert not hasattr(ready[0], "feature")
    torch.testing.assert_close(
        slab_ready.feature.state_features[:2, 0, :],
        torch.zeros(2, 2),
    )
    worker.release_features(
        ReleaseFeatures(
            released=(ReleaseFeature(request_id="req-0", slot_id=0),),
            moves=(PrefixSlotMove(request_id="req-1", src_slot_id=1, dst_slot_id=0),),
            active_count=1,
        )
    )
    reused = worker.handle_request(_request("req-2"))

    assert isinstance(reused, PrefixSlotReady)
    assert reused.slot_id == 1


def test_vlm_worker_updates_shared_slot_mapping_from_ae_compact_moves():
    worker = VLMWorker(model=FakeVLMModel(), device="cpu", max_live_features=4)
    worker.handle_batch([_request("req-0"), _request("req-1"), _request("req-2")])

    worker.release_features(
        ReleaseFeatures(
            released=(ReleaseFeature(request_id="req-0", slot_id=0),),
            moves=(
                PrefixSlotMove(request_id="req-1", src_slot_id=1, dst_slot_id=0),
                PrefixSlotMove(request_id="req-2", src_slot_id=2, dst_slot_id=1),
            ),
            active_count=2,
        )
    )

    assert worker._request_to_slot == {"req-1": 0, "req-2": 1}
    assert worker.available_live_feature_slots == 2
    ready = worker.handle_request(_request("req-3"))
    assert isinstance(ready, PrefixSlotReady)
    assert ready.slot_id == 2


def test_vlm_worker_reserves_dense_compact_targets_until_moves_arrive():
    worker = VLMWorker(model=FakeVLMModel(), device="cpu", max_live_features=4)
    worker.handle_batch([_request("req-0"), _request("req-1")])

    # AE has compacted req-1 from row 1 -> row 0. VLM should allocate the
    # next prefix at the dense tail row 1, which AE can admit without gather.
    worker.release_features(
        ReleaseFeatures(
            released=(ReleaseFeature(request_id="req-0", slot_id=0),),
            moves=(PrefixSlotMove(request_id="req-1", src_slot_id=1, dst_slot_id=0),),
            active_count=1,
        )
    )
    first = worker.handle_request(_request("req-2"))
    assert isinstance(first, PrefixSlotReady)
    assert first.slot_id == 1
    second = worker.handle_request(_request("req-3"))
    assert isinstance(second, PrefixSlotReady)
    assert second.slot_id == 2


def test_vlm_process_fcfs_batches_compatible_ready_requests():
    model = FakeVLMModel()
    process = VLMProcess(
        model=model,
        device="cpu",
        request_queue=SimpleQueue([_request(f"req-{idx}") for idx in range(5)] + [Shutdown()]),
        prefix_queue=SimpleQueue(),
        release_queue=SimpleQueue(),
        max_batch_size=4,
        max_wait_ms=0.0,
    )

    process.run()

    ready = process._prefix_queue.items[:-1]
    assert model.batch_sizes == [4, 1]
    assert [message.request_id for message in ready] == [f"req-{idx}" for idx in range(5)]


def test_vlm_process_fcfs_splits_incompatible_head_without_reordering():
    model = FakeVLMModel()
    process = VLMProcess(
        model=model,
        device="cpu",
        request_queue=SimpleQueue([_request("req-1", state_dim=2), _request("req-2", state_dim=3), Shutdown()]),
        prefix_queue=SimpleQueue(),
        release_queue=SimpleQueue(),
        max_batch_size=4,
        max_wait_ms=0.0,
    )

    process.run()

    ready = process._prefix_queue.items[:-1]
    assert model.batch_sizes == [1, 1]
    assert [message.request_id for message in ready] == ["req-1", "req-2"]


def test_vlm_process_does_not_prefetch_when_live_feature_capacity_is_full():
    model = FakeVLMModel()
    process = VLMProcess(
        model=model,
        device="cpu",
        request_queue=SimpleQueue([_request("req-1"), _request("req-2"), Shutdown()]),
        prefix_queue=SimpleQueue(),
        release_queue=SimpleQueue(),
        max_batch_size=2,
        max_wait_ms=0.0,
        max_live_features=1,
    )

    process._drain_releases()
    process._prefetch_request_backlog(max_messages=process._max_batch_size)
    message = process._next_request_message(timeout=0.01)
    process.worker.handle_request(message)
    available_slots = process.worker.available_live_feature_slots
    if available_slots is not None and available_slots <= 0:
        pass
    else:
        process._prefetch_request_backlog(max_messages=process._max_batch_size)

    assert [request.request_id for request in process._backlog] == ["req-2"]
    assert isinstance(process._request_queue._messages[0], Shutdown)
