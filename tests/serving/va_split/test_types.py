from __future__ import annotations

import weakref
from types import SimpleNamespace

import torch

from gr00t.model.va_split_types import Gr00tDenoiseState, Gr00tPrefixFeature
from gr00t.policy.gr00t_policy import Gr00tPolicy, _compile_gr00t_policy_model
from gr00t.serving.va_split.timing import (
    queue_wait_and_transfer_ms,
    synchronize_cuda_if_needed,
    va_split_cuda_sync_enabled,
)
from gr00t.serving.va_split.types import ActionResult, PrefixReady, RequestEnvelope


def test_va_split_cuda_sync_env_gate(monkeypatch):
    monkeypatch.delenv("GR00T_VA_SPLIT_CUDA_SYNC", raising=False)
    assert va_split_cuda_sync_enabled() is True
    monkeypatch.setenv("GR00T_VA_SPLIT_CUDA_SYNC", "0")
    assert va_split_cuda_sync_enabled() is False
    called = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: called.append(device))
    synchronize_cuda_if_needed("cuda:0")
    assert called == []
    monkeypatch.setenv("GR00T_VA_SPLIT_CUDA_SYNC", "1")
    synchronize_cuda_if_needed("cuda:0")
    assert called == ["cuda:0"]
    synchronize_cuda_if_needed("cpu")
    assert called == ["cuda:0"]


def test_va_split_message_types_and_timing_helper():
    request = RequestEnvelope(
        request_id="req-1",
        observation={"state": torch.zeros(1, 2)},
        sample_kwargs={"num_steps": 4},
        enqueue_ns=1_000_000,
    )
    ready = PrefixReady(
        request_id=request.request_id,
        feature=Gr00tPrefixFeature(
            backbone_features=torch.zeros(1, 3, 4),
            backbone_attention_mask=None,
            state_features=torch.zeros(1, 1, 4),
            embodiment_id=torch.zeros(1, dtype=torch.long),
        ),
        num_steps=4,
        sample_kwargs={},
    )

    assert ready.request_id == "req-1"
    # Consumer starts after enqueue: wait = 1.5ms, transfer = 0.5ms.
    assert queue_wait_and_transfer_ms(1_000_000, 2_500_000, 3_000_000) == (1.5, 0.5)
    # Consumer already blocked on empty queue before enqueue: wait = 0,
    # transfer is only post-enqueue get time (not the blocked idle stretch).
    assert queue_wait_and_transfer_ms(2_000_000, 1_000_000, 2_400_000) == (0.0, 0.4)
    assert queue_wait_and_transfer_ms(None, 1, 2) == (0.0, 0.0)


def test_va_split_compile_inputs_are_weakrefable_for_dynamo_guards():
    prefix = Gr00tPrefixFeature(
        backbone_features=torch.zeros(1, 3, 4),
        backbone_attention_mask=None,
        state_features=torch.zeros(1, 1, 4),
        embodiment_id=torch.zeros(1, dtype=torch.long),
    )
    denoise = Gr00tDenoiseState(
        x_t=torch.zeros(1, 2, 1),
        step_idx=torch.zeros(1, dtype=torch.int32),
        num_steps=4,
        dt=torch.full((1,), 0.25),
    )

    assert weakref.ref(prefix)() is prefix
    assert weakref.ref(denoise)() is denoise


def test_policy_compile_helper_compiles_ae_only_and_leaves_vlm_uncompiled(monkeypatch):
    calls = []

    def fake_compile(fn, *, mode, dynamic):
        calls.append((fn.__name__, mode, dynamic))
        return f"compiled:{fn.__name__}"

    def build_prefix_feature():
        return None

    def denoise_one_batch():
        return None

    class FakeModel:
        pass

    model = FakeModel()
    model.build_prefix_feature = build_prefix_feature
    model.denoise_one_batch = denoise_one_batch
    monkeypatch.setattr(torch, "compile", fake_compile, raising=False)

    _compile_gr00t_policy_model(
        model,
        pytorch_compile_mode="reduce-overhead",
        compile_va_split_api=True,
    )

    assert calls == [("denoise_one_batch", "reduce-overhead", False)]
    assert model.build_prefix_feature is build_prefix_feature
    assert model.denoise_one_batch == "compiled:denoise_one_batch"
    assert model._use_compiled_denoise_path is True


def test_policy_compile_helper_compiles_monolithic_get_action_with_features(monkeypatch):
    calls = []

    def fake_compile(fn, *, mode, dynamic):
        calls.append((fn.__name__, mode, dynamic))
        return f"compiled:{fn.__name__}"

    def get_action_with_features():
        return None

    def denoise_one_batch():
        return None

    class FakeActionHead:
        pass

    class FakeModel:
        pass

    action_head = FakeActionHead()
    action_head.get_action_with_features = get_action_with_features
    action_head.denoise_one_batch = denoise_one_batch
    model = FakeModel()
    model.action_head = action_head
    monkeypatch.setattr(torch, "compile", fake_compile, raising=False)

    _compile_gr00t_policy_model(
        model,
        pytorch_compile_mode="default",
        compile_va_split_api=False,
    )

    assert calls == [("get_action_with_features", "default", False)]
    assert action_head.get_action_with_features == "compiled:get_action_with_features"
    assert action_head.denoise_one_batch is denoise_one_batch
    assert action_head._use_compiled_denoise_path is False


def test_policy_split_dispatches_single_rows_as_fcfs_requests():
    class FakeRuntime:
        def __init__(self):
            self.infer_calls = []
            self.infer_batch_calls = []

        def infer(self, observation, sample_kwargs):
            self.infer_calls.append((observation, sample_kwargs))
            return ActionResult(
                request_id="single",
                actions=torch.ones(1, 2, 1),
                timing={"vlm_effective_batch": 4.0},
            )

        def infer_batch(self, observation, sample_kwargs):
            self.infer_batch_calls.append((observation, sample_kwargs))
            return ActionResult(
                request_id="batch",
                actions=torch.ones(2, 2, 1),
                timing={"effective_batch": 2.0, "policy_effective_batch": 2.0},
            )

    runtime = FakeRuntime()
    policy = object.__new__(Gr00tPolicy)
    policy._va_split_runtime = runtime
    policy._denoising_steps = 4
    policy._last_policy_timing = SimpleNamespace()

    single = Gr00tPolicy._get_action_from_normalized_input_split(
        policy,
        {"state": torch.zeros(1, 3)},
    )
    single_timing = policy.get_last_policy_timing()
    batched = Gr00tPolicy._get_action_from_normalized_input_split(
        policy,
        {"state": torch.zeros(2, 3)},
    )

    torch.testing.assert_close(single, torch.ones(1, 2, 1))
    torch.testing.assert_close(batched, torch.ones(2, 2, 1))
    assert len(runtime.infer_calls) == 1
    assert runtime.infer_calls[0][1] == {"num_steps": 4}
    assert single_timing == {
        "vlm_effective_batch": 4.0,
        "effective_batch": 1.0,
        "policy_effective_batch": 1.0,
    }
    assert len(runtime.infer_batch_calls) == 1
    assert policy.get_last_policy_timing() == {
        "effective_batch": 2.0,
        "policy_effective_batch": 2.0,
    }
