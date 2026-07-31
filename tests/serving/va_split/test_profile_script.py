from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import profile_va_split


def test_profile_parse_args_supports_all_modes():
    args = profile_va_split.parse_args(
        [
            "--mode",
            "monolithic-batch",
            "--num-requests",
            "2",
            "--request-rate-hz",
            "1",
            "--no-require-mps-env",
        ]
    )

    assert args.mode == "monolithic-batch"
    assert args.num_requests == 2
    assert args.require_mps_env is False


def test_profile_parse_args_supports_pytorch_compile_mode():
    args = profile_va_split.parse_args(
        [
            "--mode",
            "split-no-mps",
            "--pytorch-compile-mode",
            "max-autotune",
            "--no-require-mps-env",
        ]
    )

    assert args.pytorch_compile_mode == "max-autotune"


def test_profile_poisson_arrival_times_are_monotonic_with_expected_mean_gap():
    offsets = profile_va_split.make_poisson_arrival_times(
        num_requests=2000,
        request_rate_hz=8.0,
        seed=0,
    )
    assert offsets.shape == (2000,)
    assert np.all(np.diff(offsets) > 0)
    mean_gap = float(np.mean(np.diff(np.concatenate([[0.0], offsets]))))
    # E[Exp(8)] = 0.125s; allow sampling noise.
    assert 0.10 < mean_gap < 0.16
    with pytest.raises(ValueError, match="positive"):
        profile_va_split.make_poisson_arrival_times(num_requests=1, request_rate_hz=0.0, seed=0)


def test_profile_parse_args_supports_arrival_seed():
    args = profile_va_split.parse_args(
        [
            "--mode",
            "split-no-mps",
            "--arrival-seed",
            "7",
            "--no-require-mps-env",
        ]
    )
    assert args.arrival_seed == 7


def test_profile_latency_summary_percentiles():
    summary = profile_va_split.summarize_latencies([1.0, 2.0, 3.0, 4.0])

    assert summary["latency_mean_ms"] == 2.5
    assert summary["latency_p50_ms"] == 2.5
    assert summary["latency_p95_ms"] == 3.85


def test_profile_compile_warmup_plan_deduplicates_clamped_shapes():
    assert profile_va_split.pytorch_compile_warmup_batch_plan(1) == ((1, 1),)
    assert profile_va_split.pytorch_compile_warmup_batch_plan(8) == tuple(
        (batch_size, 1) for batch_size in range(1, 9)
    )
    assert profile_va_split.pytorch_compile_warmup_batch_plan(24) == tuple(
        (batch_size, 1) for batch_size in range(1, 25)
    )
    # Sizes above the runtime cap collapse to the cap and are deduplicated.
    assert profile_va_split.pytorch_compile_warmup_batch_plan(4)[-1] == (4, 1)
    with pytest.raises(ValueError, match="positive"):
        profile_va_split.pytorch_compile_warmup_batch_plan(0)


def test_profile_compile_warmup_uses_inner_policy_for_monolithic_batch(monkeypatch):
    monkeypatch.setattr(
        profile_va_split,
        "COMPILE_WARMUP_BATCH_PLAN",
        ((1, 1), (2, 1)),
    )

    class FakeInnerPolicy:
        def __init__(self):
            self.batch_shapes = []

        def get_action(self, observation):
            self.batch_shapes.append(observation["state"].shape)
            return {}

    class FakeOuterPolicy:
        def __init__(self):
            self._policy = FakeInnerPolicy()
            self.calls = 0

        def get_action(self, observation):
            self.calls += 1
            return {}

    policy = FakeOuterPolicy()
    sample_obs = {
        "state": np.zeros((1, 3), dtype=np.float32),
        "video": np.zeros((1, 1, 4, 4, 3), dtype=np.uint8),
        "annotation.human.action.task_description": ["pick"],
    }
    args = SimpleNamespace(
        mode="monolithic-batch",
        batch_size=2,
        max_prefix_slots=None,
        max_vlm_batch_size=8,
        max_ae_batch_size=999,
    )

    profile_va_split.warmup_pytorch_compile_shapes(policy, sample_obs, args)

    assert policy.calls == 0
    assert policy._policy.batch_shapes == [(1, 3), (2, 3)]


def test_profile_compile_warmup_prefers_ae_only_hook(monkeypatch):
    monkeypatch.setattr(
        profile_va_split,
        "COMPILE_WARMUP_BATCH_PLAN",
        ((1, 1), (4, 2)),
    )

    class FakePolicy:
        def __init__(self):
            self.warmup_calls = []
            self.get_action_calls = 0

        def warmup_ae_compile_shapes(self, observation, batch_plan):
            self.warmup_calls.append((observation, batch_plan))

        def get_action(self, observation):
            self.get_action_calls += 1
            return {}

    policy = FakePolicy()
    sample_obs = {"state": np.zeros((1, 3), dtype=np.float32)}
    args = SimpleNamespace(
        mode="split-no-mps",
        batch_size=8,
        max_prefix_slots=None,
        max_vlm_batch_size=8,
        max_ae_batch_size=4,
    )

    profile_va_split.warmup_pytorch_compile_shapes(policy, sample_obs, args)

    assert len(policy.warmup_calls) == 1
    warmup_observation, batch_plan = policy.warmup_calls[0]
    assert warmup_observation is not sample_obs
    np.testing.assert_array_equal(warmup_observation["state"], sample_obs["state"])
    assert batch_plan == ((1, 1), (4, 2))
    assert policy.get_action_calls == 0


def test_profile_split_workload_initializes_prefix_slab_before_requests(monkeypatch):
    monkeypatch.setattr(profile_va_split, "reset_cuda_peak_memory_stats", lambda: None)

    class FakePolicy:
        def __init__(self):
            self.calls = []

        def warmup_va_split_prefix_slab(self, observation):
            self.calls.append(("slab", observation["state"].copy()))

        def get_action(self, observation):
            self.calls.append(("action", observation["state"].copy()))
            return {}

        def get_last_policy_timing(self):
            return {}

    policy = FakePolicy()
    sample_obs = {"state": np.zeros((1, 3), dtype=np.float32)}
    args = SimpleNamespace(
        mode="split-no-mps",
        pytorch_compile_mode=None,
        warmup_requests=1,
        max_inflight=1,
        request_rate_hz=0.0,
        num_requests=1,
        arrival_seed=0,
        timeout_s=10.0,
    )

    profile_va_split.run_workload(policy, sample_obs, args)

    assert [kind for kind, _obs in policy.calls] == ["slab", "action", "action"]
