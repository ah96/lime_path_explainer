"""Matplotlib rendering of a single explanation (kept out of the pure core)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.costmap import world_to_pixel
from ..core.pipeline import ExplanationResult, ScenarioInstance


def save_explanation_figure(
    instance: ScenarioInstance,
    result: ExplanationResult,
    path: Path | str,
) -> None:
    """Save the coloured explanation with the global/local plans overlaid.

    Green segments increase the deviation from the global plan; red segments
    decrease it (paper convention). The global plan is blue, the local plan
    yellow, the robot a white dot -- mirroring the paper figures.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = instance.costmap_info
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(result.explanation_image, origin="lower", interpolation="nearest")

    def to_px(points):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        cols, rows = [], []
        for x, y in pts:
            c, r = world_to_pixel(x, y, info)
            cols.append(c)
            rows.append(r)
        return cols, rows

    gc, gr = to_px(instance.global_plan)
    ax.plot(gc, gr, "-", color="blue", linewidth=2, label="global plan")
    if result.original_local_plan.size:
        lc, lr = to_px(result.original_local_plan)
        ax.plot(lc, lr, "o", color="yellow", markersize=3, label="local plan")
    rc, rr = world_to_pixel(instance.start_pose.x, instance.start_pose.y, info)
    ax.plot([rc], [rr], "o", color="white", markersize=9, markeredgecolor="k", label="robot")

    ax.set_title(f"LIME explanation -- {instance.name}")
    ax.set_xlim(0, info.width)
    ax.set_ylim(0, info.height)
    ax.legend(loc="upper right", fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(Path(path), dpi=130)
    plt.close(fig)


def save_segments_figure(result: ExplanationResult, path: Path | str) -> None:
    """Save the obstacle segmentation as a labelled image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(result.segments, origin="lower", cmap="tab20", interpolation="nearest")
    ax.set_title("Obstacle segments (0 = free space)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(Path(path), dpi=130)
    plt.close(fig)
