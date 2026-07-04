"""Obstacle segmentation: masking, target count, split and merge."""

import numpy as np

from lime_path_explainer.core.costmap import normalize_costmap
from lime_path_explainer.core.segmentation import (
    merge_until_n,
    slic_obstacle_segments,
    split_until_n,
)


def test_free_costmap_has_only_free_segment():
    cm = normalize_costmap(np.zeros((40, 40)))
    seg = slic_obstacle_segments(cm, n_target=8)
    assert np.unique(seg).tolist() == [0]


def test_single_blob_splits_to_target():
    cm = np.zeros((80, 80))
    cm[30:55, 30:55] = 100
    seg = slic_obstacle_segments(normalize_costmap(cm), n_target=8)
    # free space (0) + exactly 8 obstacle segments
    assert len(np.unique(seg)) == 9
    assert 0 in np.unique(seg)


def test_many_regions_merge_to_target():
    cm = np.zeros((100, 100))
    # 12 small blobs
    for i in range(3):
        for j in range(4):
            cm[10 + i * 30 : 20 + i * 30, 10 + j * 22 : 20 + j * 22] = 100
    seg = slic_obstacle_segments(normalize_costmap(cm), n_target=8)
    assert len(np.unique(seg)) == 9  # free + 8


def test_split_until_n_reaches_target():
    seg = np.zeros((40, 40), dtype=np.int32)
    seg[5:35, 5:35] = 1
    out = split_until_n(seg, 4)
    assert len([l for l in np.unique(out) if l != 0]) == 4


def test_merge_until_n_reaches_target():
    seg = np.zeros((40, 60), dtype=np.int32)
    for k in range(1, 7):
        seg[5:15, (k - 1) * 10 : k * 10] = k  # 6 segments
    out = merge_until_n(seg, 3)
    assert len([l for l in np.unique(out) if l != 0]) == 3
