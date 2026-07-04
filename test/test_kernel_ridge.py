"""Kernel weights and the Ridge surrogate."""

import numpy as np

from lime_path_explainer.core.kernel import cosine_distances, exp_kernel
from lime_path_explainer.core.ridge_explainer import RidgeExplainer


def test_exp_kernel_peaks_at_zero_distance():
    assert exp_kernel(np.array([0.0]))[0] == 1.0
    assert exp_kernel(np.array([1.0]))[0] < 1.0


def test_cosine_distance_to_self_is_zero():
    data = np.array([[1, 1, 1], [1, 0, 1], [0, 1, 0]], dtype=float)
    d = cosine_distances(data)
    assert abs(d[0]) < 1e-9


def test_ridge_recovers_sign_and_order():
    # Target depends positively on segment 1, negatively on segment 2.
    # data columns: [free, seg1, seg2]
    rng = np.linspace(0, 1, 8)
    data = np.array(
        [[1, 1, 1], [1, 0, 1], [1, 1, 0], [1, 0, 0],
         [1, 1, 1], [1, 0, 1], [1, 1, 0], [1, 0, 0]], dtype=float)
    # deviation larger when seg1 present, smaller when seg2 present
    targets = 5.0 * data[:, 1] - 3.0 * data[:, 2] + 0.01 * rng
    expl = RidgeExplainer().explain(data, targets, segment_labels=np.array([0, 1, 2]))
    assert expl.coef[1] > 0
    assert expl.coef[2] < 0
    # seg1 has the larger magnitude -> first in importance order
    assert expl.order[0] == 1
