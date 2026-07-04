"""``lpe_reproduce_figures`` -- regenerate the paper's evaluation figures.

Example::

    lpe_reproduce_figures --scenario C1_paper --out outputs/figures/

Produces the quality / robustness / runtime plots vs the number of perturbations
(RAAD 2022, Fig. a/b/c) for the chosen scenario.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..core.planner import ElasticBandConfig, ElasticBandPlanner
from ..evaluation.figures import reproduce_figures
from ..scenarios import available_scenarios, load_scenario
from ..scenarios.synthetic import BUILDERS


def _get_instance(name: str):
    if name in available_scenarios():
        return load_scenario(name)
    if name in BUILDERS:
        return BUILDERS[name]()
    raise SystemExit(f"unknown scenario '{name}'")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reproduce the RAAD 2022 evaluation figures.")
    p.add_argument("--scenario", default="C1_paper")
    p.add_argument("--out", default="outputs/figures")
    p.add_argument("--segments", type=int, default=8)
    p.add_argument("--iterations", type=int, default=50)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    instance = _get_instance(args.scenario)
    planner = ElasticBandPlanner(ElasticBandConfig(iterations=args.iterations))
    out = Path(args.out) / instance.name
    print(f"[{instance.name}] computing evaluation (this runs the planner over "
          f"up to 2**{args.segments} perturbations)...")
    series = reproduce_figures(instance, planner, out, n_target_segments=args.segments)
    print(f"  quality  : {series['quality'][0]:.3f} -> {series['quality'][-1]:.3f} "
          f"(over {series['counts'][0]}..{series['counts'][-1]} perturbations)")
    print(f"  robustness: {series['robustness'][0]:.1f}% -> {series['robustness'][-1]:.1f}%")
    print(f"  wrote figures to {out}/")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
