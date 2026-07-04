"""Bake the RAAD 2022 paper costmap figures into scenario bundles.

The paper publishes the three local costmaps (cases C1, C2, C3) as figures with
white obstacles on a grey free-space background. We convert each clean
``*_costmap.png`` into the project's occupancy-grid scenario format so the
explanation pipeline runs on the paper's *own* instances of interest.

The robot is assumed at the centre of the (rolling) local window facing forward
(+y), following a straight global plan through the doorway -- the exact robot
pose and global plan were not published, so this is a faithful reconstruction
(documented in each scenario's ``meta.json``).

Run via the ``lpe_build_scenarios`` console script, or
``python -m lime_path_explainer.scenarios.build_paper_scenarios``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .loader import DATA_ROOT

GRID = 160  # paper local costmap size
RES = 0.025  # m/px
WHITE_THRESH = 220  # pixel value above which a cell is an obstacle (white=255)

# Per-case human-readable descriptions (from the paper's figure captions).
DESCRIPTIONS = {
    "C1_paper": "C1: a free doorway connects two rooms; the robot adjusts away "
    "from the right wall and proceeds through the doorway.",
    "C2_paper": "C2: the doorway is blocked by a chair, so the robot cannot "
    "progress; it stops and rotates to try to go left.",
    "C3_paper": "C3: a table, box and wall form two doorways; the right one is "
    "blocked by a trash can, forcing a detour through the free doorway.",
}


def costmap_from_png(png_path: Path) -> np.ndarray:
    """Convert a paper costmap figure to a 160x160 {0,100} occupancy grid.

    Steps: read greyscale -> obstacle mask (white) -> flip vertically so forward
    (up in the figure) is +y -> block-max downsample to 160x160 (preserves thin
    walls) -> scale to {0, 100}.
    """
    img = np.array(Image.open(png_path).convert("L"))
    mask = img >= WHITE_THRESH
    mask = mask[::-1]  # image row 0 is the top; flip so +row = forward (+y)

    h, w = mask.shape
    fy, fx = h // GRID, w // GRID
    if fy >= 1 and fx >= 1:
        mask = mask[: fy * GRID, : fx * GRID]
        mask = mask.reshape(GRID, fy, GRID, fx).max(axis=(1, 3))
    else:  # source smaller than target -> nearest-neighbour resize
        ys = (np.arange(GRID) * h / GRID).astype(int)
        xs = (np.arange(GRID) * w / GRID).astype(int)
        mask = mask[np.ix_(ys, xs)]
    return (mask.astype(np.int16)) * 100


def build_one(name: str, scenario_dir: Path) -> None:
    costmap = costmap_from_png(scenario_dir / "source_costmap.png")

    # Robot at the centre of the rolling window, facing +y.
    robot_col, robot_row = GRID // 2, GRID // 2
    info = {
        "resolution": RES,
        "origin_x": -robot_col * RES,
        "origin_y": -robot_row * RES,
        "width": GRID,
        "height": GRID,
    }
    # Straight forward global plan from the robot to the top of the window.
    ys = np.linspace(0.0, (GRID - robot_row - 4) * RES, 40)
    plan = np.column_stack([np.zeros_like(ys), ys])

    np.save(scenario_dir / "costmap.npy", costmap)
    (scenario_dir / "costmap_info.json").write_text(json.dumps(info, indent=2))
    np.savetxt(
        scenario_dir / "global_plan.csv", plan, delimiter=",",
        header="x,y", comments="",
    )
    (scenario_dir / "start_pose.json").write_text(
        json.dumps({"x": 0.0, "y": 0.0, "theta": float(np.pi / 2)}, indent=2)
    )
    (scenario_dir / "meta.json").write_text(
        json.dumps(
            {
                "footprint_radius": 0.275,
                "max_vel_x": 0.5,
                "max_vel_theta": 0.6,
                "acc_lim_x": 0.2,
                "description": DESCRIPTIONS.get(name, ""),
                "source": "RAAD 2022 figure raad_" + name.lower().replace("_paper", "") + "_costmap.png",
                "note": "Robot pose and global plan are a reconstruction; only the "
                "costmap (instance of interest) is taken from the paper figure.",
            },
            indent=2,
        )
    )


def main(data_root: Path | str | None = None) -> int:
    root = Path(data_root) if data_root else DATA_ROOT
    built = []
    for scenario_dir in sorted(root.iterdir()):
        if (scenario_dir / "source_costmap.png").exists():
            build_one(scenario_dir.name, scenario_dir)
            built.append(scenario_dir.name)
    print(f"Baked {len(built)} scenario(s): {', '.join(built)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
