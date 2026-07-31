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


class SharedPrefixFeatureSlab:
    """Stable-slot view over the VLM-owned prefix feature slab."""

    def __init__(self, feature: Gr00tPrefixFeature):
        capacity = int(feature.backbone_features.shape[0])
        if capacity <= 0:
            raise ValueError("shared prefix slab capacity must be positive")
        _validate_slab_tensor(feature.backbone_features, capacity, "backbone_features")
        _validate_slab_optional_tensor(
            feature.backbone_attention_mask, capacity, "backbone_attention_mask"
        )
        _validate_slab_optional_tensor(feature.image_mask, capacity, "image_mask")
        _validate_slab_tensor(feature.state_features, capacity, "state_features")
        _validate_slab_tensor(feature.embodiment_id, capacity, "embodiment_id")
        self.feature = feature
        self.capacity = capacity

    @classmethod
    def allocate(
        cls,
        feature: Gr00tPrefixFeature,
        *,
        capacity: int,
        copy_feature: bool = False,
    ) -> "SharedPrefixFeatureSlab":
        if capacity <= 0:
            raise ValueError("shared prefix slab capacity must be positive")
        batch_size = int(feature.backbone_features.shape[0])
        if batch_size <= 0 or batch_size > capacity:
            raise ValueError(
                f"prefix feature batch size {batch_size} exceeds shared slab capacity {capacity}"
            )
        slab = Gr00tPrefixFeature(
            backbone_features=_empty_slab_tensor(feature.backbone_features, capacity),
            backbone_attention_mask=_empty_slab_optional_tensor(
                feature.backbone_attention_mask, capacity
            ),
            state_features=_empty_slab_tensor(feature.state_features, capacity),
            embodiment_id=_empty_slab_tensor(feature.embodiment_id, capacity),
            image_mask=_empty_slab_optional_tensor(feature.image_mask, capacity),
        )
        result = cls(slab)
        if copy_feature:
            result.write_batch(0, feature)
        return result

    def write_batch(self, start_slot: int, feature: Gr00tPrefixFeature) -> None:
        batch_size = int(feature.backbone_features.shape[0])
        if batch_size <= 0:
            raise ValueError("prefix feature batch size must be positive")
        self._validate_range(start_slot, batch_size)
        self._validate_compatible(feature)
        self.feature.backbone_features.narrow(0, start_slot, batch_size).copy_(
            feature.backbone_features, non_blocking=True
        )
        if self.feature.backbone_attention_mask is not None:
            assert feature.backbone_attention_mask is not None
            self.feature.backbone_attention_mask.narrow(0, start_slot, batch_size).copy_(
                feature.backbone_attention_mask, non_blocking=True
            )
        if self.feature.image_mask is not None:
            assert feature.image_mask is not None
            self.feature.image_mask.narrow(0, start_slot, batch_size).copy_(
                feature.image_mask, non_blocking=True
            )
        self.feature.state_features.narrow(0, start_slot, batch_size).copy_(
            feature.state_features, non_blocking=True
        )
        self.feature.embodiment_id.narrow(0, start_slot, batch_size).copy_(
            feature.embodiment_id, non_blocking=True
        )

    def write_slot(self, slot_id: int, feature: Gr00tPrefixFeature) -> None:
        if int(feature.backbone_features.shape[0]) != 1:
            raise ValueError("shared prefix slot writes require a single-row feature")
        self.write_batch(slot_id, feature)

    def move_slot(self, src_slot: int, dst_slot: int) -> None:
        self._validate_range(src_slot, 1)
        self._validate_range(dst_slot, 1)
        if src_slot == dst_slot:
            return
        self.feature.backbone_features.narrow(0, dst_slot, 1).copy_(
            self.feature.backbone_features.narrow(0, src_slot, 1), non_blocking=True
        )
        if self.feature.backbone_attention_mask is not None:
            self.feature.backbone_attention_mask.narrow(0, dst_slot, 1).copy_(
                self.feature.backbone_attention_mask.narrow(0, src_slot, 1),
                non_blocking=True,
            )
        if self.feature.image_mask is not None:
            self.feature.image_mask.narrow(0, dst_slot, 1).copy_(
                self.feature.image_mask.narrow(0, src_slot, 1), non_blocking=True
            )
        self.feature.state_features.narrow(0, dst_slot, 1).copy_(
            self.feature.state_features.narrow(0, src_slot, 1), non_blocking=True
        )
        self.feature.embodiment_id.narrow(0, dst_slot, 1).copy_(
            self.feature.embodiment_id.narrow(0, src_slot, 1), non_blocking=True
        )

    def view_prefix_batch(self, start_slot: int, batch_size: int) -> Gr00tPrefixFeature:
        if batch_size <= 0:
            raise ValueError("shared prefix view batch size must be positive")
        self._validate_range(start_slot, batch_size)
        return Gr00tPrefixFeature(
            backbone_features=self.feature.backbone_features.narrow(0, start_slot, batch_size),
            backbone_attention_mask=(
                self.feature.backbone_attention_mask.narrow(0, start_slot, batch_size)
                if self.feature.backbone_attention_mask is not None
                else None
            ),
            state_features=self.feature.state_features.narrow(0, start_slot, batch_size),
            embodiment_id=self.feature.embodiment_id.narrow(0, start_slot, batch_size),
            image_mask=(
                self.feature.image_mask.narrow(0, start_slot, batch_size)
                if self.feature.image_mask is not None
                else None
            ),
        )

    def _validate_range(self, start_slot: int, batch_size: int) -> None:
        if start_slot < 0 or start_slot + batch_size > self.capacity:
            raise ValueError(
                f"shared prefix range [{start_slot}, {start_slot + batch_size}) "
                f"outside slab capacity {self.capacity}"
            )

    def _validate_compatible(self, feature: Gr00tPrefixFeature) -> None:
        _validate_feature_tensor_compatible(
            self.feature.backbone_features, feature.backbone_features, "backbone_features"
        )
        _validate_optional_feature_tensor_compatible(
            self.feature.backbone_attention_mask,
            feature.backbone_attention_mask,
            "backbone_attention_mask",
        )
        _validate_optional_feature_tensor_compatible(
            self.feature.image_mask, feature.image_mask, "image_mask"
        )
        _validate_feature_tensor_compatible(
            self.feature.state_features, feature.state_features, "state_features"
        )
        _validate_feature_tensor_compatible(
            self.feature.embodiment_id, feature.embodiment_id, "embodiment_id"
        )

    def validate_compatible(self, feature: Gr00tPrefixFeature) -> None:
        self._validate_compatible(feature)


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


def _empty_slab_tensor(tensor: torch.Tensor, capacity: int) -> torch.Tensor:
    if tensor.ndim == 0 or int(tensor.shape[0]) <= 0:
        raise ValueError("prefix feature tensors must have a positive leading dimension")
    return torch.empty((capacity, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)


def _empty_slab_optional_tensor(
    tensor: torch.Tensor | None, capacity: int
) -> torch.Tensor | None:
    return _empty_slab_tensor(tensor, capacity) if tensor is not None else None


def _validate_slab_tensor(tensor: torch.Tensor, capacity: int, name: str) -> None:
    if tensor.ndim == 0 or int(tensor.shape[0]) != capacity:
        raise ValueError(f"{name} must have leading dimension {capacity}")


def _validate_slab_optional_tensor(
    tensor: torch.Tensor | None, capacity: int, name: str
) -> None:
    if tensor is not None:
        _validate_slab_tensor(tensor, capacity, name)


def _validate_feature_tensor_compatible(
    slab_tensor: torch.Tensor, feature_tensor: torch.Tensor, name: str
) -> None:
    if feature_tensor.ndim == 0 or int(feature_tensor.shape[0]) <= 0:
        raise ValueError(f"{name} must have a positive leading dimension")
    if tuple(slab_tensor.shape[1:]) != tuple(feature_tensor.shape[1:]):
        raise ValueError(
            f"{name} shape changed from {tuple(slab_tensor.shape[1:])} "
            f"to {tuple(feature_tensor.shape[1:])}"
        )
    if slab_tensor.dtype != feature_tensor.dtype:
        raise ValueError(f"{name} dtype changed from {slab_tensor.dtype} to {feature_tensor.dtype}")
    if slab_tensor.device != feature_tensor.device:
        raise ValueError(f"{name} device changed from {slab_tensor.device} to {feature_tensor.device}")


def _validate_optional_feature_tensor_compatible(
    slab_tensor: torch.Tensor | None,
    feature_tensor: torch.Tensor | None,
    name: str,
) -> None:
    if (slab_tensor is None) != (feature_tensor is None):
        raise ValueError(f"Cannot mix prefix features with and without {name}")
    if slab_tensor is not None:
        assert feature_tensor is not None
        _validate_feature_tensor_compatible(slab_tensor, feature_tensor, name)
