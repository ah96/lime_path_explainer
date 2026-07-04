# Algorithm notes

## LIME for local path explanation

1. **Normalise** the local costmap to `{0 free, 99 lethal}` (`core/costmap.py`).
2. **Segment** obstacles with SLIC restricted to obstacle pixels, then split/merge
   to exactly `n_target` (default 8) segments; free space is segment 0
   (`core/segmentation.py`).
3. **Perturb**: a binary matrix over segments (free space always on). Turning a
   segment off replaces its cells with free space (`core/perturbation.py`).
4. **Query the black box**: for each perturbation, run the local planner and
   compute the **deviation** = Σ over local-plan points of the minimum Euclidean
   distance to the global plan (`core/trajectory.py`).
5. **Fit** a Ridge surrogate weighted by `sqrt(exp(-(cosine_dist²)/0.25²))`
   (`core/kernel.py`, `core/ridge_explainer.py`).
6. **Colour** each segment by the sign and magnitude of its coefficient
   (`core/coloring.py`).

## The deterministic black-box planner

The original work queried a forked TEB planner. TEB is a *timed elastic band*
optimiser trading off obstacle clearance, global-plan adherence and path
smoothness. We reproduce that with a small elastic-band relaxation
(`core/planner/elastic_band.py`):

- The band is initialised from the in-window global plan, resampled to a fixed
  node spacing.
- Each interior node is moved by three forces for a **fixed** number of
  iterations:
  - **smoothness** — contraction toward its neighbours;
  - **clearance** — activated only when the node is within
    `footprint_radius + clearance_margin` of an obstacle; it steers the node
    toward the higher-clearance side (probed perpendicular to the travel
    direction, ties broken left) plus directly away from the obstacle;
  - **via-point** — a pull back toward the original global-plan node.
- Endpoints are pinned (start = robot pose). Per-iteration displacement is
  clamped.

Because the clearance force only fires when an obstacle actually intrudes on the
footprint, the band **follows the global plan in open space** (deviation ≈ 0) and
**detours only around genuine obstructions**. Removing an obstruction therefore
*reduces* deviation — giving it a positive LIME coefficient (green), exactly the
paper's semantics.

### Why it is deterministic

Pure `numpy`/`scipy.ndimage`, no RNG, no threads, no wall-clock branching, fixed
iteration count ⇒ identical `PlanRequest` inputs give bit-identical `local_plan`
outputs. `test_planner.py::test_planner_is_deterministic` asserts this. LIME
requires a deterministic black box; a sampling-based planner (e.g. DWA) would
break it, which is why the paper (and we) use an elastic-band/TEB-style planner.

### Fidelity and the swap to real TEB

We target **qualitative** fidelity: the same *sign* of each obstacle's effect on
deviation, hence the same green/red colouring. Absolute deviation values and the
exact evaluation magnitudes depend on the planner. For numeric reproduction of
the TEB results, implement `ros/ros2_controller_planner.py::Ros2ControllerPlanner`
against a live Nav2/TEB controller and run the full simulation (`sim/`). The
`PlannerBackend` interface (`core/planner/base.py`) is the single seam to change.
