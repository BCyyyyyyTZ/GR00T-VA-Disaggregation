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


def test_profile_latency_summary_percentiles():
    summary = profile_va_split.summarize_latencies([1.0, 2.0, 3.0, 4.0])

    assert summary["latency_mean_ms"] == 2.5
    assert summary["latency_p50_ms"] == 2.5
    assert summary["latency_p95_ms"] == 3.85


def test_profile_compile_warmup_plan_deduplicates_clamped_shapes():
    assert profile_va_split.pytorch_compile_warmup_batch_plan(1) == ((1, 2),)
    assert profile_va_split.pytorch_compile_warmup_batch_plan(8) == (
        (1, 2),
        (4, 1),
        (8, 2),
    )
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
    assert policy._policy.batch_shapes == [(1, 1, 3), (2, 1, 3)]
