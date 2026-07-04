"""Load baked scenario bundles into :class:`ScenarioInstance` objects.

A scenario lives in ``data/scenarios/<name>/`` and is fully self-contained:

* ``costmap.npy``       -- ``int16`` occupancy grid (0 free, 100 lethal);
* ``costmap_info.json`` -- resolution / origin / size;
* ``global_plan.csv``   -- ``x,y`` world coordinates;
* ``start_pose.json``   -- robot ``x,y,theta``;
* ``meta.json``         -- footprint radius, velocity limits, description, source.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.costmap import CostmapInfo
from ..core.geometry import Pose2D, VelLimits
from ..core.pipeline import ScenarioInstance


def _default_data_root() -> Path:
    """Locate ``data/scenarios``.

    Resolution order: the ``LPE_DATA_ROOT`` env var, then the repo checkout
    (``<repo>/data/scenarios``, the supported headless path), then the installed
    package's share directory if running under an ament install.
    """
    env = os.environ.get("LPE_DATA_ROOT")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[2] / "data" / "scenarios"
    if repo.exists():
        return repo
    # ament install layout: share/<pkg>/data/scenarios
    try:
        from ament_index_python.packages import get_package_share_directory

        share = Path(get_package_share_directory("lime_path_explainer"))
        return share / "data" / "scenarios"
    except Exception:
        return repo


DATA_ROOT = _default_data_root()


@dataclass
class ScenarioBundle:
    """Raw on-disk scenario contents (before becoming a ScenarioInstance)."""

    name: str
    costmap: np.ndarray
    costmap_info: CostmapInfo
    global_plan: np.ndarray
    start_pose: Pose2D
    meta: dict

    def to_instance(self) -> ScenarioInstance:
        m = self.meta
        return ScenarioInstance(
            costmap=self.costmap,
            costmap_info=self.costmap_info,
            global_plan=self.global_plan,
            start_pose=self.start_pose,
            footprint_radius=float(m.get("footprint_radius", 0.275)),
            vel_limits=VelLimits(
                max_vel_x=float(m.get("max_vel_x", 0.5)),
                max_vel_theta=float(m.get("max_vel_theta", 0.6)),
                acc_lim_x=float(m.get("acc_lim_x", 0.2)),
            ),
            name=self.name,
            description=str(m.get("description", "")),
        )


def available_scenarios(data_root: Path | str | None = None) -> list[str]:
    root = Path(data_root) if data_root else DATA_ROOT
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "costmap.npy").exists())


def load_scenario(name: str, data_root: Path | str | None = None) -> ScenarioInstance:
    """Load a baked scenario by directory name as a :class:`ScenarioInstance`."""
    root = Path(data_root) if data_root else DATA_ROOT
    d = root / name
    if not (d / "costmap.npy").exists():
        raise FileNotFoundError(
            f"scenario '{name}' not found under {root} "
            f"(available: {available_scenarios(root)})"
        )
    costmap = np.load(d / "costmap.npy")
    info = CostmapInfo.from_dict(json.loads((d / "costmap_info.json").read_text()))
    plan = np.loadtxt(d / "global_plan.csv", delimiter=",", skiprows=1).reshape(-1, 2)
    pose_d = json.loads((d / "start_pose.json").read_text())
    pose = Pose2D(x=pose_d["x"], y=pose_d["y"], theta=pose_d.get("theta", 0.0))
    meta = json.loads((d / "meta.json").read_text())
    bundle = ScenarioBundle(name, costmap, info, plan, pose, meta)
    return bundle.to_instance()
