"""Deviation metric (the LIME target)."""

import numpy as np

from lime_path_explainer.core.trajectory import deviation, point_to_trajectory


def test_identical_plans_have_zero_deviation():
    plan = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    assert deviation(plan, plan) == 0.0


def test_empty_local_plan_is_zero():
    glob = np.array([[0.0, 0.0], [0.0, 1.0]])
    assert deviation(np.empty((0, 2)), glob) == 0.0


def test_offset_plan_known_value():
    glob = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    local = np.array([[0.5, 0.0], [0.5, 1.0]])  # each point 0.5 from global
    assert abs(deviation(local, glob) - 1.0) < 1e-9


def test_point_to_trajectory():
    traj = np.array([[0.0, 0.0], [0.0, 1.0]])
    assert abs(point_to_trajectory(np.array([0.3, 1.0]), traj) - 0.3) < 1e-9
