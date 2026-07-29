from __future__ import annotations

import torch

from gr00t.model.va_split_types import Gr00tPrefixFeature


class PrefixFeatureLanePool:
    """Dense tensor slab pool for AE-side prefix feature batching."""

    def __init__(self, *, max_lanes: int):
        if max_lanes <= 0:
            raise ValueError("max_lanes must be positive")
        self.max_lanes = max_lanes
        self._backbone_features: torch.Tensor | None = None
        self._backbone_attention_mask: torch.Tensor | None = None
        self._has_backbone_attention_mask: bool | None = None
        self._image_mask: torch.Tensor | None = None
        self._has_image_mask: bool | None = None
        self._state_features: torch.Tensor | None = None
        self._embodiment_id: torch.Tensor | None = None

    def put_lane(self, lane_id: int, feature: Gr00tPrefixFeature) -> None:
        self._validate_lane_id(lane_id)
        _validate_single_row_tensor(feature.backbone_features, name="backbone_features")
        if feature.backbone_attention_mask is not None:
            _validate_single_row_tensor(
                feature.backbone_attention_mask, name="backbone_attention_mask"
            )
        if feature.image_mask is not None:
            _validate_single_row_tensor(feature.image_mask, name="image_mask")
        _validate_single_row_tensor(feature.state_features, name="state_features")
        _validate_single_row_tensor(feature.embodiment_id, name="embodiment_id")
        self._ensure_initialized(feature)

        assert self._backbone_features is not None
        assert self._state_features is not None
        assert self._embodiment_id is not None
        self._backbone_features.narrow(0, lane_id, 1).copy_(
            feature.backbone_features, non_blocking=True
        )
        if self._has_backbone_attention_mask:
            assert self._backbone_attention_mask is not None
            assert feature.backbone_attention_mask is not None
            self._backbone_attention_mask.narrow(0, lane_id, 1).copy_(
                feature.backbone_attention_mask, non_blocking=True
            )
        if self._has_image_mask:
            assert self._image_mask is not None
            assert feature.image_mask is not None
            self._image_mask.narrow(0, lane_id, 1).copy_(feature.image_mask, non_blocking=True)
        self._state_features.narrow(0, lane_id, 1).copy_(feature.state_features, non_blocking=True)
        self._embodiment_id.narrow(0, lane_id, 1).copy_(feature.embodiment_id, non_blocking=True)

    def reset(self) -> None:
        self._backbone_features = None
        self._backbone_attention_mask = None
        self._has_backbone_attention_mask = None
        self._image_mask = None
        self._has_image_mask = None
        self._state_features = None
        self._embodiment_id = None

    def is_compatible(self, feature: Gr00tPrefixFeature) -> bool:
        if self._backbone_features is None:
            return True
        try:
            _validate_tensor_compatible(
                self._backbone_features,
                feature.backbone_features,
                name="backbone_features",
            )
            has_mask = feature.backbone_attention_mask is not None
            if self._has_backbone_attention_mask != has_mask:
                return False
            if has_mask:
                assert self._backbone_attention_mask is not None
                assert feature.backbone_attention_mask is not None
                _validate_tensor_compatible(
                    self._backbone_attention_mask,
                    feature.backbone_attention_mask,
                    name="backbone_attention_mask",
                )
            has_image_mask = feature.image_mask is not None
            if self._has_image_mask != has_image_mask:
                return False
            if has_image_mask:
                assert self._image_mask is not None
                assert feature.image_mask is not None
                _validate_tensor_compatible(
                    self._image_mask,
                    feature.image_mask,
                    name="image_mask",
                )
            assert self._state_features is not None
            assert self._embodiment_id is not None
            _validate_tensor_compatible(
                self._state_features,
                feature.state_features,
                name="state_features",
            )
            _validate_tensor_compatible(
                self._embodiment_id,
                feature.embodiment_id,
                name="embodiment_id",
            )
        except ValueError:
            return False
        return True

    def move_lane(self, src_lane: int, dst_lane: int) -> None:
        self._validate_lane_id(src_lane)
        self._validate_lane_id(dst_lane)
        if src_lane == dst_lane:
            return
        if self._backbone_features is None or self._state_features is None or self._embodiment_id is None:
            raise RuntimeError("Cannot move lanes before pool initialization")
        self._backbone_features.narrow(0, dst_lane, 1).copy_(
            self._backbone_features.narrow(0, src_lane, 1), non_blocking=True
        )
        if self._backbone_attention_mask is not None:
            self._backbone_attention_mask.narrow(0, dst_lane, 1).copy_(
                self._backbone_attention_mask.narrow(0, src_lane, 1), non_blocking=True
            )
        if self._image_mask is not None:
            self._image_mask.narrow(0, dst_lane, 1).copy_(
                self._image_mask.narrow(0, src_lane, 1), non_blocking=True
            )
        self._state_features.narrow(0, dst_lane, 1).copy_(
            self._state_features.narrow(0, src_lane, 1), non_blocking=True
        )
        self._embodiment_id.narrow(0, dst_lane, 1).copy_(
            self._embodiment_id.narrow(0, src_lane, 1), non_blocking=True
        )

    def view_prefix_batch(self, batch_size: int) -> Gr00tPrefixFeature:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if batch_size > self.max_lanes:
            raise ValueError(f"batch_size {batch_size} exceeds max lanes {self.max_lanes}")
        if self._backbone_features is None or self._state_features is None or self._embodiment_id is None:
            raise RuntimeError("Cannot view prefix batch before pool initialization")
        return Gr00tPrefixFeature(
            backbone_features=self._backbone_features.narrow(0, 0, batch_size),
            backbone_attention_mask=(
                self._backbone_attention_mask.narrow(0, 0, batch_size)
                if self._backbone_attention_mask is not None
                else None
            ),
            state_features=self._state_features.narrow(0, 0, batch_size),
            embodiment_id=self._embodiment_id.narrow(0, 0, batch_size),
            image_mask=(
                self._image_mask.narrow(0, 0, batch_size)
                if self._image_mask is not None
                else None
            ),
        )

    def _ensure_initialized(self, feature: Gr00tPrefixFeature) -> None:
        self._backbone_features = _ensure_pool_tensor(
            self._backbone_features, feature.backbone_features, self.max_lanes, "backbone_features"
        )
        has_mask = feature.backbone_attention_mask is not None
        if self._has_backbone_attention_mask is None:
            self._has_backbone_attention_mask = has_mask
        elif self._has_backbone_attention_mask != has_mask:
            raise ValueError("Cannot mix prefix features with and without backbone_attention_mask")
        if has_mask:
            assert feature.backbone_attention_mask is not None
            self._backbone_attention_mask = _ensure_pool_tensor(
                self._backbone_attention_mask,
                feature.backbone_attention_mask,
                self.max_lanes,
                "backbone_attention_mask",
            )
        has_image_mask = feature.image_mask is not None
        if self._has_image_mask is None:
            self._has_image_mask = has_image_mask
        elif self._has_image_mask != has_image_mask:
            raise ValueError("Cannot mix prefix features with and without image_mask")
        if has_image_mask:
            assert feature.image_mask is not None
            self._image_mask = _ensure_pool_tensor(
                self._image_mask,
                feature.image_mask,
                self.max_lanes,
                "image_mask",
            )
        self._state_features = _ensure_pool_tensor(
            self._state_features, feature.state_features, self.max_lanes, "state_features"
        )
        self._embodiment_id = _ensure_pool_tensor(
            self._embodiment_id, feature.embodiment_id, self.max_lanes, "embodiment_id"
        )

    def _validate_lane_id(self, lane_id: int) -> None:
        if lane_id < 0 or lane_id >= self.max_lanes:
            raise ValueError(f"lane_id {lane_id} outside prefix lane pool capacity {self.max_lanes}")


def _ensure_pool_tensor(
    pool: torch.Tensor | None,
    tensor: torch.Tensor,
    max_lanes: int,
    name: str,
) -> torch.Tensor:
    _validate_single_row_tensor(tensor, name=name)
    if pool is None:
        return torch.empty((max_lanes, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
    _validate_tensor_compatible(pool, tensor, name=name)
    return pool


def _validate_single_row_tensor(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.ndim == 0 or int(tensor.shape[0]) != 1:
        raise ValueError(f"{name} must have a leading batch dimension of 1")


def _validate_tensor_compatible(pool: torch.Tensor, tensor: torch.Tensor, *, name: str) -> None:
    _validate_single_row_tensor(tensor, name=name)
    if tuple(pool.shape[1:]) != tuple(tensor.shape[1:]):
        raise ValueError(f"{name} shape changed from {tuple(pool.shape[1:])} to {tuple(tensor.shape[1:])}")
    if pool.dtype != tensor.dtype:
        raise ValueError(f"{name} dtype changed from {pool.dtype} to {tensor.dtype}")
    if pool.device != tensor.device:
        raise ValueError(f"{name} device changed from {pool.device} to {tensor.device}")
