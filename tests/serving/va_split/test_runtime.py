from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import torch

from gr00t.model.va_split_types import Gr00tDenoiseState, Gr00tPrefixFeature
from gr00t.serving.va_split.runtime import LocalVASplitRuntime, ProcessVASplitRuntime
from gr00t.serving.va_split.types import ActionResult, Shutdown


class FakeSplitModel:
    def __init__(self):
        self.action_head = SimpleNamespace(num_inference_timesteps=2)
        self.prefix_batch_sizes = []
        self.ae_batch_sizes = []

    def build_prefix_feature(self, observation):
        batch_size = int(observation["state"].shape[0])
        self.prefix_batch_sizes.append(batch_size)
        return Gr00tPrefixFeature(
            backbone_features=torch.ones(batch_size, 3, 4),
            backbone_attention_mask=torch.ones(batch_size, 3, dtype=torch.bool),
            state_features=observation["state"].reshape(batch_size, 1, -1).float(),
            embodiment_id=torch.zeros(batch_size, dtype=torch.long),
        )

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
        self.ae_batch_sizes.append(int(denoise_batch.x_t.shape[0]))
        return torch.ones_like(denoise_batch.x_t)


def test_local_runtime_runs_vlm_then_ae_and_releases_prefix():
    model = FakeSplitModel()
    runtime = LocalVASplitRuntime(model=model, device="cpu", max_ae_batch_size=2)

    result = runtime.infer({"state": torch.zeros(1, 2)}, {"num_steps": 2})

    torch.testing.assert_close(result.actions, torch.ones(1, 2, 1))
    assert runtime.vlm_worker.live_features == {}


def test_local_runtime_infer_batch_builds_prefix_once_and_returns_row_order():
    model = FakeSplitModel()
    runtime = LocalVASplitRuntime(model=model, device="cpu", max_ae_batch_size=2)

    result = runtime.infer_batch({"state": torch.zeros(2, 2)}, {"num_steps": 1})

    assert model.prefix_batch_sizes == [2]
    torch.testing.assert_close(result.actions, torch.ones(2, 2, 1))
    assert result.timing["effective_batch"] == 2
    assert runtime.vlm_worker.live_features == {}


def test_local_runtime_shared_prefix_slab_runs_without_live_feature_payloads():
    model = FakeSplitModel()
    runtime = LocalVASplitRuntime(
        model=model,
        device="cpu",
        max_ae_batch_size=2,
        max_prefix_slots=4,
    )

    init_timing = runtime.init_prefix_slab({"state": torch.zeros(1, 2)}, {"num_steps": 1})
    result = runtime.infer_batch({"state": torch.zeros(2, 2)}, {"num_steps": 1})

    assert init_timing["vlm_slab_capacity"] == 4.0
    torch.testing.assert_close(result.actions, torch.ones(2, 2, 1))
    assert result.timing["prefix_shared_slab"] == 1.0
    assert result.timing["prefix_lane_ingest_ms"] == 0.0
    assert runtime.vlm_worker.live_features == {}


def test_local_runtime_warmup_runs_vlm_once_and_ae_batch_plan():
    model = FakeSplitModel()
    runtime = LocalVASplitRuntime(model=model, device="cpu", max_ae_batch_size=4)

    timing = runtime.warmup_ae({"state": torch.zeros(1, 2)}, {"num_steps": 2}, ((1, 1), (4, 2)))

    assert model.prefix_batch_sizes == [1]
    # Each plan entry runs COMPILE_WARMUP_STEP_COUNT (=2) lane-pool steps.
    assert model.ae_batch_sizes == [1, 1, 4, 4, 4, 4]
    assert timing["ae_warmup_steps"] == 6.0
    assert timing["ae_warmup_step_count"] == 2.0
    assert runtime.vlm_worker.live_features == {}
    assert runtime.vlm_worker.live_batches == {}

class _ResultQueue:
    def __init__(self, messages):
        self._messages = list(messages)

    def get(self):
        return self._messages.pop(0)


def test_process_runtime_collect_results_records_ae_result_transfer_latency():
    runtime = object.__new__(ProcessVASplitRuntime)
    runtime._result_queue = _ResultQueue(
        [
            ActionResult(
                request_id="req-1",
                actions=torch.zeros(1, 2, 1),
                timing={"_ae_result_enqueue_ns": float(time.monotonic_ns() - 5_000_000)},
            ),
            Shutdown(),
        ]
    )
    runtime._condition = threading.Condition()
    runtime._pending_results = {}
    runtime._pending_errors = {}
    runtime._shutdown_seen = False

    runtime._collect_results()

    timing = runtime._pending_results["req-1"].timing
    assert timing["ae_result_queue_wait_ms"] >= 0.0
    assert timing["va_split_queue_wait_ms"] == timing["ae_result_queue_wait_ms"]
    assert timing["ae_result_transfer_ms"] == timing["va_split_transfer_ms"]
    # Result was enqueued before get(); transfer is IPC only, not the 5ms pre-get gap.
    assert timing["ae_result_queue_wait_ms"] >= 4.0
    assert timing["ae_result_transfer_ms"] < 4.0
