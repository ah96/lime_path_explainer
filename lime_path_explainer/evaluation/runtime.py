"""Explanation runtime breakdown.

The paper reports that total runtime grows (roughly linearly) with the number of
perturbations, dominated by the planner calls, while segmentation is a one-off
cost independent of the perturbation count. We measure the planner cost per
perturbation and report segmentation / planner / total time vs ``k``.
"""

from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np

from ..core.costmap import normalize_costmap
from ..core.perturbation import apply_perturbation, full_2n_perturbations
from ..core.pipeline import ScenarioInstance
from ..core.planner.base import PlannerBackend, PlanRequest
from ..core.segmentation import slic_obstacle_segments


def runtime_vs_perturbations(
    instance: ScenarioInstance,
    planner: PlannerBackend,
    counts: Iterable[int],
    n_target_segments: int = 8,
) -> dict:
    """Time segmentation once and the planner over increasing perturbation counts.

    Returns a dict with ``counts`` and ``segmentation_s``, ``planner_s``,
    ``total_s`` lists (one entry per count).
    """
    t0 = time.perf_counter()
    costmap = normalize_costmap(instance.costmap)
    segments = slic_obstacle_segments(costmap, n_target=n_target_segments)
    seg_time = time.perf_counter() - t0

    labels = np.unique(segments)
    data = full_2n_perturbations(len(labels))
    fudged = np.zeros_like(costmap)
    max_k = len(data)

    counts = [int(min(max(k, 1), max_k)) for k in counts]
    seg_list, plan_list, total_list, out_counts = [], [], [], []
    for k in counts:
        t1 = time.perf_counter()
        for i in range(k):
            perturbed = apply_perturbation(costmap, segments, data[i], fudged)
            planner.plan(
                PlanRequest(
                    costmap=perturbed,
                    costmap_info=instance.costmap_info,
                    global_plan=instance.global_plan,
                    start_pose=instance.start_pose,
                    footprint_radius=instance.footprint_radius,
                    vel_limits=instance.vel_limits,
                )
            )
        planner_time = time.perf_counter() - t1
        out_counts.append(k)
        seg_list.append(seg_time)
        plan_list.append(planner_time)
        total_list.append(seg_time + planner_time)
    return {
        "counts": out_counts,
        "segmentation_s": seg_list,
        "planner_s": plan_list,
        "total_s": total_list,
    }
