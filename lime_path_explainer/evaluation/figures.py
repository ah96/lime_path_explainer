"""Render the RAAD 2022 evaluation figures (quality / robustness / runtime)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..core.pipeline import ScenarioInstance
from ..core.planner.base import PlannerBackend
from ..core.ridge_explainer import RidgeExplainer
from .dataset import build_perturbation_dataset
from .quality import quality_vs_perturbations
from .robustness import robustness_vs_perturbations
from .runtime import runtime_vs_perturbations


def default_counts(n_max: int) -> list[int]:
    """A reasonable sweep of perturbation counts up to ``n_max`` (e.g. 256)."""
    grid = [8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256]
    counts = sorted({c for c in grid if c <= n_max} | {n_max})
    return [c for c in counts if c >= 2]


def reproduce_figures(
    instance: ScenarioInstance,
    planner: PlannerBackend,
    out_dir: Path | str,
    explainer: RidgeExplainer | None = None,
    n_target_segments: int = 8,
) -> dict:
    """Compute and save the three evaluation figures for one scenario.

    Writes ``quality.png``, ``robustness.png``, ``runtime.png``, a combined
    ``evaluation.png``, and ``evaluation.csv`` into ``out_dir``. Returns the
    computed series.
    """
    import matplotlib

    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    explainer = explainer or RidgeExplainer()

    ds = build_perturbation_dataset(instance, planner, n_target_segments)
    counts = default_counts(ds.n_perturbations)

    qx, qy = quality_vs_perturbations(ds, counts, explainer)
    rx, ry = robustness_vs_perturbations(ds, counts, explainer)
    rt = runtime_vs_perturbations(instance, planner, counts, n_target_segments)

    # Individual + combined figures.
    def _plot(ax, x, y, title, ylabel, **kw):
        ax.plot(x, y, marker="o", **kw)
        ax.set_title(title)
        ax.set_xlabel("number of perturbations")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    _plot(axes[0], qx, qy, "(a) Objective quality", "var(|coef|) - mean(|coef|)")
    _plot(axes[1], rx, ry, "(b) Robustness", "% ordering preserved", color="tab:green")
    axes[2].plot(rt["counts"], rt["total_s"], marker="o", label="total")
    axes[2].plot(rt["counts"], rt["planner_s"], marker="s", label="planner")
    axes[2].plot(rt["counts"], rt["segmentation_s"], marker="^", label="segmentation")
    axes[2].set_title("(c) Runtime")
    axes[2].set_xlabel("number of perturbations")
    axes[2].set_ylabel("time (s)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    fig.suptitle(f"LIME path-explanation evaluation -- scenario '{instance.name}'")
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=130)

    for name, (x, y, ylabel, color) in {
        "quality": (qx, qy, "var(|coef|) - mean(|coef|)", "tab:blue"),
        "robustness": (rx, ry, "% ordering preserved", "tab:green"),
    }.items():
        f, a = plt.subplots(figsize=(5, 4))
        _plot(a, x, y, name.capitalize(), ylabel, color=color)
        f.tight_layout()
        f.savefig(out / f"{name}.png", dpi=130)
        plt.close(f)

    f, a = plt.subplots(figsize=(5, 4))
    a.plot(rt["counts"], rt["total_s"], marker="o", label="total")
    a.plot(rt["counts"], rt["planner_s"], marker="s", label="planner")
    a.plot(rt["counts"], rt["segmentation_s"], marker="^", label="segmentation")
    a.set_title("Runtime")
    a.set_xlabel("number of perturbations")
    a.set_ylabel("time (s)")
    a.grid(True, alpha=0.3)
    a.legend()
    f.tight_layout()
    f.savefig(out / "runtime.png", dpi=130)
    plt.close(f)
    plt.close(fig)

    # Raw numbers.
    with open(out / "evaluation.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["count", "quality", "robustness_pct", "planner_s", "total_s"])
        rt_by_count = {c: (p, t) for c, p, t in zip(rt["counts"], rt["planner_s"], rt["total_s"])}
        for c, q, r in zip(qx, qy, ry):
            p, t = rt_by_count.get(c, ("", ""))
            w.writerow([c, q, r, p, t])

    return {"counts": qx, "quality": qy, "robustness": ry, "runtime": rt}
