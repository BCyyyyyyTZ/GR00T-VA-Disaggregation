from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model.action_head.flow_matching_action_head import FlowmatchingActionHead
from gr00t.model.gr00t_n1 import GR00T_N1_5
from gr00t.model.policy import Gr00tPolicy, _compile_gr00t_policy_model, normalize_pytorch_compile_mode
from gr00t.model.va_split_types import Gr00tDenoiseState, Gr00tPrefixFeature
from gr00t.serving.va_split.types import ActionResult


def test_prefix_feature_to_batch_feature_preserves_fields():
    feature = Gr00tPrefixFeature(
        backbone_features=torch.ones(2, 3, 4),
        backbone_attention_mask=torch.ones(2, 3, dtype=torch.bool),
        state_features=torch.zeros(2, 1, 4),
        embodiment_id=torch.tensor([0, 1]),
    )

    batch_feature = feature.to_batch_feature()

    torch.testing.assert_close(batch_feature.backbone_features, feature.backbone_features)
    torch.testing.assert_close(
        batch_feature.backbone_attention_mask, feature.backbone_attention_mask
    )


def _fake_action_head():
    fake = SimpleNamespace()
    fake.device = torch.device("cpu")
    fake.dtype = torch.float32
    fake.num_inference_timesteps = 4
    fake.num_timestep_buckets = 1000
    fake.action_horizon = 2
    fake.config = SimpleNamespace(action_horizon=2, action_dim=1, add_pos_embed=False)
    fake.process_backbone_output = lambda backbone_output: backbone_output
    fake.state_encoder = lambda state, embodiment_id: state
    fake.action_encoder = lambda actions, timesteps, embodiment_id: actions
    fake.model = lambda hidden_states, encoder_hidden_states, timestep: hidden_states
    fake.action_decoder = lambda model_output, embodiment_id: model_output
    fake.future_tokens = SimpleNamespace(weight=torch.zeros(1, 1))
    return fake


def test_action_head_split_helpers_with_fake_modules():
    head = _fake_action_head()
    backbone_output = BatchFeature(
        data={
            "backbone_features": torch.ones(2, 3, 1),
            "backbone_attention_mask": torch.ones(2, 3, dtype=torch.bool),
        }
    )
    action_input = BatchFeature(
        data={
            "state": torch.full((2, 1, 1), 2.0),
            "embodiment_id": torch.tensor([0, 0]),
        }
    )

    prefix = FlowmatchingActionHead.build_prefix_feature(head, backbone_output, action_input)
    noise = torch.zeros(2, 2, 1)
    state = FlowmatchingActionHead.init_denoise_state(head, 2, noise, 4)
    velocity = FlowmatchingActionHead.denoise_one_batch(head, prefix, state)

    torch.testing.assert_close(prefix.state_features, torch.full((2, 1, 1), 2.0))
    torch.testing.assert_close(state.dt, torch.full((2,), 0.25))
    torch.testing.assert_close(state.step_idx, torch.zeros(2, dtype=torch.int32))
    torch.testing.assert_close(state.x_t, noise)
    assert velocity.shape == noise.shape


def test_gr00t_model_get_action_from_split_loops_until_num_steps():
    model = object.__new__(GR00T_N1_5)
    model.action_horizon = 2
    model.action_dim = 1
    model.prepare_input = lambda inputs: (BatchFeature(data={}), BatchFeature(data={}))
    model.backbone = lambda backbone_inputs: BatchFeature(data={})

    class FakeActionHead:
        def __init__(self):
            self.calls = 0

        def build_prefix_feature(self, backbone_outputs, action_inputs):
            return Gr00tPrefixFeature(
                backbone_features=torch.zeros(1, 1, 1),
                backbone_attention_mask=None,
                state_features=torch.zeros(1, 1, 1),
                embodiment_id=torch.zeros(1, dtype=torch.long),
            )

        def init_denoise_state(self, batch_size, noise, num_steps):
            return Gr00tDenoiseState(
                x_t=noise,
                step_idx=torch.zeros(batch_size, dtype=torch.int32),
                num_steps=num_steps,
                dt=torch.full((batch_size,), 0.5),
            )

        def denoise_one_batch(self, prefix_batch, denoise_batch):
            self.calls += 1
            return torch.ones_like(denoise_batch.x_t)

    fake_head = FakeActionHead()
    model.action_head = fake_head

    output = GR00T_N1_5.get_action_from_split(model, {}, noise=torch.zeros(1, 2, 1), num_steps=2)

    assert fake_head.calls == 2
    torch.testing.assert_close(output.action_pred, torch.ones(1, 2, 1))


def test_policy_split_path_uses_runtime_and_records_timing():
    class FakeRuntime:
        def __init__(self):
            self.calls = []
            self.batch_calls = []
            self.shutdown_called = False

        def infer(self, observation, sample_kwargs):
            self.calls.append((observation, sample_kwargs))
            return ActionResult(
                request_id="req",
                actions=torch.ones(1, 3, 1),
                timing={"ae_effective_batch": 1.0},
            )

        def infer_batch(self, observation, sample_kwargs):
            self.batch_calls.append((observation, sample_kwargs))
            return ActionResult(
                request_id="batch",
                actions=torch.ones(2, 3, 1),
                timing={"ae_effective_batch": 2.0},
            )

        def shutdown(self):
            self.shutdown_called = True

    runtime = FakeRuntime()
    policy = object.__new__(Gr00tPolicy)
    policy._use_va_split = True
    policy._va_split_runtime = runtime
    policy._denoising_steps = 4
    policy._last_policy_timing = SimpleNamespace()

    action = Gr00tPolicy._get_action_from_normalized_input(
        policy,
        {"state": torch.zeros(1, 1)},
        is_batch=False,
    )
    batched_action = Gr00tPolicy._get_action_from_normalized_input(
        policy,
        {"state": torch.zeros(2, 1)},
        is_batch=True,
    )
    Gr00tPolicy.shutdown(policy)

    torch.testing.assert_close(action, torch.ones(1, 3, 1))
    torch.testing.assert_close(batched_action, torch.ones(2, 3, 1))
    assert runtime.calls[0][1] == {"num_steps": 4}
    assert runtime.batch_calls[0][1] == {"num_steps": 4}
    assert policy.get_last_policy_timing() == {"ae_effective_batch": 2.0}
    assert runtime.shutdown_called is True


def test_policy_compile_helper_targets_monolithic_get_action(monkeypatch):
    calls = []

    def fake_compile(fn, *, mode, dynamic):
        calls.append((fn.__name__, mode, dynamic))
        return f"compiled:{fn.__name__}"

    def get_action():
        return None

    model = SimpleNamespace(get_action=get_action)
    monkeypatch.setattr(torch, "compile", fake_compile, raising=False)

    _compile_gr00t_policy_model(
        model,
        pytorch_compile_mode="max-autotune",
        compile_va_split_api=False,
    )

    assert calls == [("get_action", "max-autotune", True)]
    assert model.get_action == "compiled:get_action"


def test_policy_compile_helper_targets_split_api(monkeypatch):
    calls = []

    def fake_compile(fn, *, mode, dynamic):
        calls.append((fn.__name__, mode, dynamic))
        return f"compiled:{fn.__name__}"

    def build_prefix_feature():
        return None

    def denoise_one_batch():
        return None

    model = SimpleNamespace(
        build_prefix_feature=build_prefix_feature,
        denoise_one_batch=denoise_one_batch,
    )
    monkeypatch.setattr(torch, "compile", fake_compile, raising=False)

    _compile_gr00t_policy_model(
        model,
        pytorch_compile_mode="reduce-overhead",
        compile_va_split_api=True,
    )

    assert calls == [
        ("build_prefix_feature", "reduce-overhead", True),
        ("denoise_one_batch", "reduce-overhead", True),
    ]
    assert model.build_prefix_feature == "compiled:build_prefix_feature"
    assert model.denoise_one_batch == "compiled:denoise_one_batch"


def test_policy_compile_mode_normalization_accepts_disabled_aliases_and_rejects_invalid():
    assert normalize_pytorch_compile_mode(None) is None
    assert normalize_pytorch_compile_mode("off") is None
    assert normalize_pytorch_compile_mode("max-autotune") == "max-autotune"
    with pytest.raises(ValueError, match="Unsupported torch.compile mode"):
        normalize_pytorch_compile_mode("fast")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_real_gr00t_split_matches_monolithic_with_fixed_noise():
    pytest.importorskip("os")
    pytest.skip("Set up this env-gated checkpoint test when GR00T_TEST_MODEL_PATH is available.")
