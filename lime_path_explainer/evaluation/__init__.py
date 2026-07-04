"""Reproduction of the RAAD 2022 evaluation figures.

The paper evaluates explanations along three axes as the number of perturbations
varies:

* **quality**    -- ``var(|coef|) - mean(|coef|)`` (segment-importance separation);
* **robustness** -- fraction of the coefficient ordering preserved vs the full set;
* **runtime**    -- segmentation / planner / total time.

These modules compute those quantities and :mod:`figures` renders them.
"""

from .dataset import PerturbationDataset, build_perturbation_dataset
from .quality import objective_quality, quality_vs_perturbations
from .robustness import order_preserved, robustness_vs_perturbations
from .runtime import runtime_vs_perturbations

__all__ = [
    "PerturbationDataset",
    "build_perturbation_dataset",
    "objective_quality",
    "quality_vs_perturbations",
    "order_preserved",
    "robustness_vs_perturbations",
    "runtime_vs_perturbations",
]
