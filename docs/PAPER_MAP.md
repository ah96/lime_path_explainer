# Paper → code map

How each part of *Explaining Local Path Plans Using LIME* (RAAD 2022) maps to this
repository.

| Paper element | Where in the code | Test |
|---|---|---|
| Instance of interest = local costmap (160×160 @ 0.025 m) | `core/costmap.py` (`CostmapInfo`, `normalize_costmap`, `world_to_pixel`) | `test_deviation.py`, indirectly all |
| SLIC obstacle segmentation (n_segments=10, compactness=100, …; ~8 obstacle segments) | `core/segmentation.py` (`slic_obstacle_segments`, `split_until_n`, `merge_until_n`) | `test_segmentation.py` |
| Perturbations = turn segments off / replace with free space; `2^n` and one-off | `core/perturbation.py` | `test_perturbation.py` |
| Black box = TEB local planner | `core/planner/elastic_band.py` (deterministic stand-in) + `ros/ros2_controller_planner.py` (real TEB) | `test_planner.py` |
| Target = deviation (Σ min point-to-point distance, local→global plan) | `core/trajectory.py` (`deviation`) | `test_deviation.py` |
| Similarity kernel = exp kernel over cosine distance, width 0.25 | `core/kernel.py` | `test_kernel_ridge.py` |
| Interpretable model = Ridge(α=1), feature selection 'auto' | `core/ridge_explainer.py` | `test_kernel_ridge.py` |
| Visual explanation: green = increases deviation, red = decreases, intensity ∝ \|coef\| | `core/coloring.py`, `apps/_render.py` | visual |
| **Fig. a — objective quality** = var(\|coef\|) − mean(\|coef\|) vs #perturbations | `evaluation/quality.py` | — |
| **Fig. b — robustness** = % coefficient ordering preserved vs #perturbations | `evaluation/robustness.py` | — |
| **Fig. c — runtime** = segmentation / planner / total vs #perturbations | `evaluation/runtime.py` | — |
| Cases C1 / C2 / C3 (lab doorway scenarios) | `data/scenarios/C{1,2,3}_paper/` (baked from the paper figures) | `test_pipeline_and_scenarios.py` |

## Qualitative reproduction notes

- **C1** (free doorway): the right wall is coloured green (increases deviation),
  the left wall red (decreases it) — matching the paper's C1 explanation.
- **C2** (doorway blocked by a chair): the chair in the gap is green (its presence
  forces the deviation).
- **C3** (clutter, detour): the round obstacle on the path is green and dominant —
  "if it were not there, the robot would follow the global plan."

These reproduce the paper's *qualitative* findings. Absolute deviation values
differ because the black-box planner is a deterministic TEB stand-in (see
[ALGORITHM.md](ALGORITHM.md)).
