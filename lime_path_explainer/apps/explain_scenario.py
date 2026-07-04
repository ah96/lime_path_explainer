"""``lpe_explain_scenario`` -- explain one scenario and write artefacts.

Example::

    lpe_explain_scenario --scenario C1_paper --mode one_off --out outputs/

Writes (under ``outputs/<scenario>/``): ``explanation.png`` (coloured segments +
plans), ``segments.png``, ``coefficients.csv``, ``local_plan.csv`` and
``timing.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ..core import LimePathExplainer
from ..core.planner import ElasticBandConfig, ElasticBandPlanner
from ..core.ridge_explainer import RidgeExplainer
from ..scenarios import available_scenarios, load_scenario
from ..scenarios.synthetic import BUILDERS
from ._render import save_explanation_figure, save_segments_figure


def _get_instance(name: str):
    if name in available_scenarios():
        return load_scenario(name)
    if name in BUILDERS:
        return BUILDERS[name]()
    raise SystemExit(
        f"unknown scenario '{name}'. Baked: {available_scenarios()}; "
        f"synthetic: {sorted(BUILDERS)}"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Explain a local-path decision with LIME.")
    p.add_argument("--scenario", default="C1_paper", help="baked or synthetic scenario name")
    p.add_argument("--mode", default="one_off", choices=["one_off", "full_2n"])
    p.add_argument("--out", default="outputs", help="output directory")
    p.add_argument("--segments", type=int, default=8, help="target obstacle segments")
    p.add_argument("--iterations", type=int, default=50, help="planner iterations")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    instance = _get_instance(args.scenario)

    planner = ElasticBandPlanner(ElasticBandConfig(iterations=args.iterations))
    explainer = LimePathExplainer(
        planner, mode=args.mode, explainer=RidgeExplainer(),
        n_target_segments=args.segments,
    )
    result = explainer.explain(instance)

    out = Path(args.out) / instance.name
    out.mkdir(parents=True, exist_ok=True)

    save_explanation_figure(instance, result, out / "explanation.png")
    save_segments_figure(result, out / "segments.png")

    with open(out / "coefficients.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["segment", "coefficient", "effect"])
        for label in result.explanation.order:
            coef = result.coefficients[label]
            effect = "increases deviation" if coef > 0 else "decreases deviation" if coef < 0 else "none"
            w.writerow([label, coef, effect])

    if result.original_local_plan.size:
        np.savetxt(out / "local_plan.csv", result.original_local_plan,
                   delimiter=",", header="x,y", comments="")

    (out / "timing.json").write_text(
        json.dumps(
            {
                "scenario": instance.name,
                "description": instance.description,
                "mode": args.mode,
                "n_features": result.n_features,
                "n_perturbations": result.n_perturbations,
                "original_deviation": result.original_deviation,
                "timings_s": result.timings,
            },
            indent=2,
        )
    )

    print(f"[{instance.name}] {args.mode}: {result.n_perturbations} perturbations, "
          f"deviation={result.original_deviation:.3f}, "
          f"total={result.timings['total_s']:.3f}s")
    print(f"  wrote artefacts to {out}/")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
