from __future__ import annotations

import pytest
import torch

from gr00t.model.va_split_types import Gr00tPrefixFeature
from gr00t.serving.va_split.prefix_feature_pool import PrefixFeatureLanePool


def _feature(fill: float) -> Gr00tPrefixFeature:
    return Gr00tPrefixFeature(
        backbone_features=torch.full((1, 3, 4), fill),
        backbone_attention_mask=torch.ones(1, 3, dtype=torch.bool),
        state_features=torch.full((1, 2, 4), fill + 10),
        embodiment_id=torch.tensor([1], dtype=torch.long),
    )


def test_prefix_feature_pool_returns_dense_views():
    pool = PrefixFeatureLanePool(max_lanes=3)
    pool.put_lane(0, _feature(1.0))
    pool.put_lane(1, _feature(2.0))

    feature = pool.view_prefix_batch(2)

    assert feature.backbone_features.shape == (2, 3, 4)
    torch.testing.assert_close(feature.backbone_features[:, 0, 0], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(feature.state_features[:, 0, 0], torch.tensor([11.0, 12.0]))
    feature.backbone_features[0, 0, 0] = 7.0
    assert pool.view_prefix_batch(2).backbone_features[0, 0, 0].item() == 7.0


def test_prefix_feature_pool_moves_last_lane_into_hole():
    pool = PrefixFeatureLanePool(max_lanes=3)
    pool.put_lane(0, _feature(1.0))
    pool.put_lane(1, _feature(2.0))

    pool.move_lane(1, 0)

    feature = pool.view_prefix_batch(1)
    torch.testing.assert_close(feature.backbone_features[:, 0, 0], torch.tensor([2.0]))
    torch.testing.assert_close(feature.state_features[:, 0, 0], torch.tensor([12.0]))


def test_prefix_feature_pool_rejects_shape_dtype_device_changes():
    pool = PrefixFeatureLanePool(max_lanes=2)
    pool.put_lane(0, _feature(1.0))
    bad = Gr00tPrefixFeature(
        backbone_features=torch.ones(1, 4, 4),
        backbone_attention_mask=torch.ones(1, 4, dtype=torch.bool),
        state_features=torch.ones(1, 2, 4),
        embodiment_id=torch.tensor([1]),
    )

    with pytest.raises(ValueError, match="shape changed"):
        pool.put_lane(1, bad)


def test_prefix_feature_pool_rejects_non_single_row_feature():
    pool = PrefixFeatureLanePool(max_lanes=2)
    bad = Gr00tPrefixFeature(
        backbone_features=torch.ones(2, 3, 4),
        backbone_attention_mask=torch.ones(2, 3, dtype=torch.bool),
        state_features=torch.ones(2, 2, 4),
        embodiment_id=torch.tensor([1, 1]),
    )

    with pytest.raises(ValueError, match="leading batch dimension of 1"):
        pool.put_lane(0, bad)
