from __future__ import annotations

import pytest

from gr00t.serving.batching import MonolithicBatchingPolicy
from scripts.inference_service import ArgsConfig, _maybe_wrap_policy_for_batching, _validate_args


class FakePolicy:
    def get_action(self, observations):
        return {}

    def get_modality_config(self):
        return {}


def test_inference_service_rejects_conflicting_scheduler_modes():
    args = ArgsConfig(va_split=True, monolithic_batch=True)

    with pytest.raises(ValueError, match="mutually exclusive"):
        _validate_args(args)


def test_inference_service_rejects_tensorrt_with_va_split():
    args = ArgsConfig(va_split=True, use_tensorrt=True)

    with pytest.raises(ValueError, match="PyTorch"):
        _validate_args(args)


def test_inference_service_wraps_monolithic_batch_policy():
    args = ArgsConfig(monolithic_batch=True, max_batch_size=2, max_wait_ms=1.0)
    wrapped = _maybe_wrap_policy_for_batching(FakePolicy(), args)

    assert isinstance(wrapped, MonolithicBatchingPolicy)
    wrapped.shutdown()


def test_inference_service_args_include_pytorch_compile_mode():
    args = ArgsConfig(pytorch_compile_mode="max-autotune")

    assert args.pytorch_compile_mode == "max-autotune"
