"""Build (and cache) the full perturbation dataset for a scenario.

The planner queries dominate the runtime, so we run the full ``2**n`` perturbation
set once and let the quality/robustness sweeps reuse subsets of it. Row 0 is
always the unperturbed instance (LIME's requirement), so any prefix of the rows
is itself a valid LIME dataset.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..core.costmap import normalize_costmap
from ..core.perturbation import apply_perturbation, full_2n_perturbations
from ..core.pipeline import ScenarioInstance
from ..core.planner.base import PlannerBackend, PlanRequest
from ..core.segmentation import slic_obstacle_segments
from ..core.trajectory import deviation


@dataclass
class PerturbationDataset:
    """Cached perturbations + targets for one scenario."""

    segments: np.ndarray
    labels: np.ndarray
    data: np.ndarray  # (2**n_obstacles, n_features) binary
    targets: np.ndarray  # (2**n_obstacles,) deviation per perturbation
    segmentation_s: float
    planner_s: float

    @property
    def n_features(self) -> int:
        return self.data.shape[1]

    @property
    def n_perturbations(self) -> int:
        return self.data.shape[0]

    def subset(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Representative ``k``-row subset (evenly spaced, always includes row 0).

        Prefix slicing would bias the sample toward perturbing only the last few
        obstacles, so we pick evenly spaced indices instead. Row 0 (the
        unperturbed instance) is always kept, as LIME requires.
        """
        k = int(min(max(k, 2), self.n_perturbations))
        idx = np.unique(
            np.concatenate([[0], np.linspace(0, self.n_perturbations - 1, k).round()])
        ).astype(int)
        return self.data[idx], self.targets[idx]


def build_perturbation_dataset(
    instance: ScenarioInstance,
    planner: PlannerBackend,
    n_target_segments: int = 8,
) -> PerturbationDataset:
    t0 = time.perf_counter()
    costmap = normalize_costmap(instance.costmap)
    segments = slic_obstacle_segments(costmap, n_target=n_target_segments)
    labels = np.unique(segments)
    seg_time = time.perf_counter() - t0

    data = full_2n_perturbations(len(labels))
    fudged = np.zeros_like(costmap)
    targets = np.empty(len(data), dtype=np.float64)

    t1 = time.perf_counter()
    for i, row in enumerate(data):
        perturbed = apply_perturbation(costmap, segments, row, fudged)
        req = PlanRequest(
            costmap=perturbed,
            costmap_info=instance.costmap_info,
            global_plan=instance.global_plan,
            start_pose=instance.start_pose,
            footprint_radius=instance.footprint_radius,
            vel_limits=instance.vel_limits,
        )
        result = planner.plan(req)
        targets[i] = deviation(result.local_plan, instance.global_plan)
    planner_time = time.perf_counter() - t1

    return PerturbationDataset(
        segments=segments,
        labels=labels,
        data=data,
        targets=targets,
        segmentation_s=seg_time,
        planner_s=planner_time,
    )
