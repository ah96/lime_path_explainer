"""Perturbation matrices and their application to a costmap."""

import numpy as np

from lime_path_explainer.core.perturbation import (
    apply_perturbation,
    full_2n_perturbations,
    one_off_perturbations,
)


def test_one_off_shape_and_structure():
    data = one_off_perturbations(5)
    assert data.shape == (5, 5)
    assert (data[0] == 1).all()  # row 0 is the unperturbed instance
    assert (data[:, 0] == 1).all()  # free space never turned off
    for i in range(1, 5):
        assert data[i, i] == 0
        assert data[i].sum() == 4  # exactly one segment off


def test_full_2n_count_and_free_space_pinned():
    data = full_2n_perturbations(4)  # 3 obstacles -> 2**3 rows
    assert data.shape == (8, 4)
    assert (data[:, 0] == 1).all()
    assert (data[0] == 1).all()  # first row all on
    # all obstacle combinations are unique
    assert len({tuple(r) for r in data}) == 8


def test_apply_perturbation_hides_segment():
    costmap = np.zeros((10, 10))
    segments = np.zeros((10, 10), dtype=int)
    segments[2:5, 2:5] = 1
    segments[6:9, 6:9] = 2
    costmap[segments > 0] = 99
    row = np.array([1, 0, 1])  # turn off segment 1
    out = apply_perturbation(costmap, segments, row)
    assert (out[segments == 1] == 0).all()  # segment 1 cleared
    assert (out[segments == 2] == 99).all()  # segment 2 untouched
