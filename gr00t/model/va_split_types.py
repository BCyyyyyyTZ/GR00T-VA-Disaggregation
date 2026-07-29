from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.feature_extraction_utils import BatchFeature


@dataclass
class Gr00tPrefixFeature:
    """Reusable GR00T VLM/action-prefix data for split inference."""

    __slots__ = (
        "backbone_features",
        "backbone_attention_mask",
        "state_features",
        "embodiment_id",
        "__weakref__",
    )

    backbone_features: torch.Tensor
    backbone_attention_mask: torch.Tensor | None
    state_features: torch.Tensor
    embodiment_id: torch.Tensor

    def to_batch_feature(self) -> BatchFeature:
        return BatchFeature(
            data={
                "backbone_features": self.backbone_features,
                "backbone_attention_mask": self.backbone_attention_mask,
            }
        )


@dataclass
class Gr00tDenoiseState:
    __slots__ = ("x_t", "step_idx", "num_steps", "dt", "__weakref__")

    x_t: torch.Tensor
    step_idx: torch.Tensor
    num_steps: int
    dt: torch.Tensor
