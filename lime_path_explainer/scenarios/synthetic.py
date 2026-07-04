"""Programmatic builders for doorway-style costmaps.

These reproduce the *kind* of local-navigation situation used in the RAAD 2022
lab experiment (a robot following a straight global plan through a doorway with
obstacles nearby) without needing any external data. They are used by the unit
tests and as a fallback when the paper's costmap figures are unavailable.

The convention matches :mod:`lime_path_explainer.core.costmap`:
``costmap[row, col]`` with increasing ``row`` = increasing world ``y`` (forward),
so a robot at the bottom following a forward (+y) plan moves toward larger rows.
"""

from __future__ import annotations

import numpy as np

from ..core.costmap import CostmapInfo
from ..core.geometry import Pose2D
from ..core.pipeline import ScenarioInstance

GRID = 160
RES = 0.025  # m/px (paper local costmap resolution)


def _empty_costmap() -> tuple[np.ndarray, CostmapInfo, Pose2D, np.ndarray]:
    cm = np.zeros((GRID, GRID), dtype=np.int16)
    # Robot at the horizontal centre, ~1/4 up from the bottom, facing +y.
    robot_col, robot_row = GRID // 2, GRID // 4
    info = CostmapInfo(
        resolution=RES,
        origin_x=-robot_col * RES,
        origin_y=-robot_row * RES,
        width=GRID,
        height=GRID,
    )
    start = Pose2D(x=0.0, y=0.0, theta=np.pi / 2)  # facing +y
    # Straight forward global plan from the robot to the top of the window.
    ys = np.linspace(0.0, (GRID - robot_row - 4) * RES, 40)
    plan = np.column_stack([np.zeros_like(ys), ys])
    return cm, info, start, plan


def build_doorway() -> ScenarioInstance:
    """C1-like: a clear doorway flanked by two walls."""
    cm, info, start, plan = _empty_costmap()
    # Two vertical wall blocks leaving a central gap (the doorway).
    cm[70:150, 40:70] = 100  # left wall
    cm[70:150, 90:120] = 100  # right wall
    return ScenarioInstance(
        costmap=cm, costmap_info=info, global_plan=plan, start_pose=start,
        name="doorway", description="Clear doorway between two walls (C1-like).",
    )


def build_blocked_doorway() -> ScenarioInstance:
    """C2-like: the doorway is partially blocked by a round obstacle."""
    inst = build_doorway()
    cm = inst.costmap.copy()
    rr, cc = np.ogrid[:GRID, :GRID]
    blob = (rr - 100) ** 2 + (cc - 80) ** 2 <= 12**2  # chair in the gap
    cm[blob] = 100
    return ScenarioInstance(
        costmap=cm, costmap_info=inst.costmap_info, global_plan=inst.global_plan,
        start_pose=inst.start_pose, name="blocked_doorway",
        description="Doorway blocked by a chair (C2-like).",
    )


def build_clutter() -> ScenarioInstance:
    """C3-like: clutter (a box and a round obstacle) forcing a detour."""
    cm, info, start, plan = _empty_costmap()
    cm[70:150, 30:55] = 100  # left wall
    cm[70:150, 105:130] = 100  # right wall
    cm[95:115, 72:80] = 100  # rectangular box near the gap
    rr, cc = np.ogrid[:GRID, :GRID]
    cm[(rr - 105) ** 2 + (cc - 92) ** 2 <= 9**2] = 100  # trash can
    return ScenarioInstance(
        costmap=cm, costmap_info=info, global_plan=plan, start_pose=start,
        name="clutter", description="Two doorways, one blocked, forcing a detour (C3-like).",
    )


BUILDERS = {
    "doorway": build_doorway,
    "blocked_doorway": build_blocked_doorway,
    "clutter": build_clutter,
}
