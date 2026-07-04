"""Deviation metric: how far a local plan strays from the global plan.

This scalar is LIME's regression target. Following the paper, the deviation is
the sum over local-plan points of the minimum Euclidean distance from that point
to the global plan. A perturbation that makes the planner bow further away from
the global path produces a larger deviation.

Reference: ``lime_rt_pub.py::classifier_fn`` and ``traj_dist.py``.
"""

from __future__ import annotations

import numpy as np


def point_to_trajectory(point: np.ndarray, trajectory: np.ndarray) -> float:
    """Minimum Euclidean distance from ``point`` (2,) to a polyline's vertices.

    The paper measures point-to-point distances to the global-plan vertices
    (not perpendicular segment distance), so we match that.
    """
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.size == 0:
        return 0.0
    diffs = trajectory - np.asarray(point, dtype=np.float64)
    return float(np.min(np.sqrt(np.sum(diffs**2, axis=1))))


def deviation(local_plan: np.ndarray, global_plan: np.ndarray) -> float:
    """Sum of per-point minimum distances from the local plan to the global plan.

    Returns 0.0 if the local plan is empty (the planner produced no path for a
    perturbation), matching the original behaviour.
    """
    local_plan = np.asarray(local_plan, dtype=np.float64)
    global_plan = np.asarray(global_plan, dtype=np.float64)
    if local_plan.size == 0 or global_plan.size == 0:
        return 0.0
    total = 0.0
    for p in local_plan:
        total += point_to_trajectory(p, global_plan)
    return total
