"""Objective explanation quality.

The paper defines objective explanation quality as the difference between the
variance and the mean of the absolute coefficient values. A larger value means a
bigger separation between important and unimportant segments, i.e. a clearer
explanation. Quality is expected to grow with the number of perturbations.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..core.ridge_explainer import RidgeExplainer
from .dataset import PerturbationDataset


def objective_quality(coef_values: Iterable[float]) -> float:
    """``var(|coef|) - mean(|coef|)`` over the explanation's coefficients."""
    a = np.abs(np.asarray(list(coef_values), dtype=np.float64))
    if a.size == 0:
        return 0.0
    return float(np.var(a) - np.mean(a))


def _fit_subset(ds: PerturbationDataset, k: int, explainer: RidgeExplainer):
    data, targets = ds.subset(k)
    expl = explainer.explain(
        data, targets, segment_labels=ds.labels, num_features=ds.n_features
    )
    # only obstacle segments carry importance; drop free space (label 0)
    return [w for label, w in expl.coef.items() if label != 0]


def quality_vs_perturbations(
    ds: PerturbationDataset,
    counts: Iterable[int],
    explainer: RidgeExplainer | None = None,
) -> tuple[list[int], list[float]]:
    """Quality for each requested perturbation count ``k`` (representative subset)."""
    explainer = explainer or RidgeExplainer()
    xs, ys = [], []
    for k in counts:
        k = int(min(max(k, 2), ds.n_perturbations))
        xs.append(k)
        ys.append(objective_quality(_fit_subset(ds, k, explainer)))
    return xs, ys
