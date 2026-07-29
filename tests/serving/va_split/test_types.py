from __future__ import annotations

import weakref

import torch

from gr00t.model.va_split_types import Gr00tDenoiseState, Gr00tPrefixFeature
from gr00t.serving.va_split.timing import queue_wait_and_transfer_ms
from gr00t.serving.va_split.types import PrefixReady, RequestEnvelope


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
    assert queue_wait_and_transfer_ms(1_000_000, 2_500_000, 3_000_000) == (1.5, 0.5)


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
