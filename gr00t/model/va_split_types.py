from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.feature_extraction_utils import BatchFeature


@dataclass
class Gr00tPrefixFeature:
    """Reusable GR00T VLM/action-prefix data for split inference."""

    __slots__ = ("__dict__", "__weakref__")

    backbone_features: torch.Tensor
    backbone_attention_mask: torch.Tensor | None
    state_features: torch.Tensor
    embodiment_id: torch.Tensor
    image_mask: torch.Tensor | None = None

    def narrow_batch(self, batch_size: int) -> "Gr00tPrefixFeature":
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if int(self.backbone_features.shape[0]) < batch_size:
            raise ValueError(
                f"Cannot view batch_size {batch_size} from prefix batch "
                f"{int(self.backbone_features.shape[0])}"
            )
        return Gr00tPrefixFeature(
            backbone_features=self.backbone_features.narrow(0, 0, batch_size),
            backbone_attention_mask=(
                self.backbone_attention_mask.narrow(0, 0, batch_size)
                if self.backbone_attention_mask is not None
                else None
            ),
            state_features=self.state_features.narrow(0, 0, batch_size),
            embodiment_id=self.embodiment_id.narrow(0, 0, batch_size),
            image_mask=(
                self.image_mask.narrow(0, 0, batch_size) if self.image_mask is not None else None
            ),
        )

    def repeat_batch(self, batch_size: int) -> "Gr00tPrefixFeature":
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if int(self.backbone_features.shape[0]) != 1:
            raise ValueError(
                "repeat_batch expects a single prefix row, got "
                f"{int(self.backbone_features.shape[0])}"
            )
        return Gr00tPrefixFeature(
            backbone_features=_repeat_leading_row(self.backbone_features, batch_size),
            backbone_attention_mask=(
                _repeat_leading_row(self.backbone_attention_mask, batch_size)
                if self.backbone_attention_mask is not None
                else None
            ),
            state_features=_repeat_leading_row(self.state_features, batch_size),
            embodiment_id=_repeat_leading_row(self.embodiment_id, batch_size),
            image_mask=(
                _repeat_leading_row(self.image_mask, batch_size)
                if self.image_mask is not None
                else None
            ),
        )

    def to_batch_feature(self) -> BatchFeature:
        data = {
            "backbone_features": self.backbone_features,
            "backbone_attention_mask": self.backbone_attention_mask,
        }
        if self.image_mask is not None:
            data["image_mask"] = self.image_mask
        return BatchFeature(data=data)


@dataclass
class Gr00tDenoiseState:
    __slots__ = ("__dict__", "__weakref__")

    x_t: torch.Tensor
    step_idx: torch.Tensor
    num_steps: int
    dt: torch.Tensor


def _repeat_leading_row(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    return tensor.repeat(batch_size, *([1] * (tensor.ndim - 1)))
