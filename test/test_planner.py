"""Planner determinism and obstacle-avoidance behaviour."""

import numpy as np

from lime_path_explainer.core import CostmapInfo, Pose2D
from lime_path_explainer.core.planner import ElasticBandPlanner
from lime_path_explainer.core.planner.base import PlanRequest


def _request(costmap):
    info = CostmapInfo(resolution=0.05, origin_x=-2.0, origin_y=-2.0, width=80, height=80)
    gy = np.linspace(0.0, 1.8, 30)
    plan = np.column_stack([np.zeros_like(gy), gy])
    return PlanRequest(
        costmap=costmap, costmap_info=info, global_plan=plan,
        start_pose=Pose2D(0.0, 0.0, np.pi / 2), footprint_radius=0.275)


def test_planner_is_deterministic():
    cm = np.zeros((80, 80), dtype=np.float64)
    cm[40:55, 35:45] = 99  # obstacle straight ahead
    planner = ElasticBandPlanner()
    a = planner.plan(_request(cm)).local_plan
    b = planner.plan(_request(cm)).local_plan
    assert np.array_equal(a, b)


def test_planner_bows_around_obstacle():
    # Free corridor -> nearly straight; obstacle on the path -> larger lateral offset.
    free = np.zeros((80, 80), dtype=np.float64)
    blocked = free.copy()
    blocked[40:55, 38:42] = 99  # centred on the straight plan (x=0 -> col 40)

    planner = ElasticBandPlanner()
    straight = planner.plan(_request(free)).local_plan
    bowed = planner.plan(_request(blocked)).local_plan

    max_offset_free = np.abs(straight[:, 0]).max()
    max_offset_blocked = np.abs(bowed[:, 0]).max()
    assert max_offset_blocked > max_offset_free + 0.05
