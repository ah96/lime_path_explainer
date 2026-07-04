"""Explanation robustness.

The paper measures how well the *ordering* of segment importances is preserved
as the number of perturbations is reduced, relative to the ordering obtained
with the full perturbation set. We quantify "ordering preserved" as the fraction
of segment pairs whose relative importance order matches the reference (a
Kendall-tau agreement), reported as a percentage. Robustness is expected to
degrade as perturbations are removed.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..core.ridge_explainer import RidgeExplainer
from .dataset import PerturbationDataset


def _importances(ds: PerturbationDataset, k: int, explainer: RidgeExplainer) -> dict[int, float]:
    if k >= ds.n_perturbations:
        data, targets = ds.data, ds.targets
    else:
        data, targets = ds.subset(k)
    expl = explainer.explain(
        data, targets, segment_labels=ds.labels, num_features=ds.n_features
    )
    return {label: abs(w) for label, w in expl.coef.items() if label != 0}


def order_preserved(reference: dict[int, float], candidate: dict[int, float]) -> float:
    """Fraction (0..1) of segment pairs ordered the same way in both maps."""
    labels = sorted(set(reference) & set(candidate))
    if len(labels) < 2:
        return 1.0
    agree = total = 0
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            ref = np.sign(reference[a] - reference[b])
            cand = np.sign(candidate[a] - candidate[b])
            total += 1
            if ref == cand:
                agree += 1
    return agree / total if total else 1.0


def robustness_vs_perturbations(
    ds: PerturbationDataset,
    counts: Iterable[int],
    explainer: RidgeExplainer | None = None,
) -> tuple[list[int], list[float]]:
    """Percentage of the full-set ordering preserved for each count ``k``."""
    explainer = explainer or RidgeExplainer()
    reference = _importances(ds, ds.n_perturbations, explainer)
    xs, ys = [], []
    for k in counts:
        k = int(min(max(k, 2), ds.n_perturbations))
        xs.append(k)
        ys.append(100.0 * order_preserved(reference, _importances(ds, k, explainer)))
    return xs, ys
