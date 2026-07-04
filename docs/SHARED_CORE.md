# Shared core with `visuo_textual_nav_explainer`

This package and its sibling **`visuo_textual_nav_explainer`** (the HRI 2023
reconstruction) share the same LIME engine and deterministic planner:

- `core/kernel.py`, `core/ridge_explainer.py` — weighted Ridge surrogate
- `core/trajectory.py` — deviation target
- `core/coloring.py` — coefficient → colour
- `core/costmap.py`, `core/geometry.py` — value/coordinate conventions
- `core/planner/` — `PlannerBackend` + `ElasticBandPlanner`

To keep the two repositories **independent siblings** (each is a self-contained
ROS2 package), the engine is *vendored* into each repo rather than published as a
third shared package. The copies are intended to stay byte-identical except for
the top-level package name.

If you change a shared core module here, mirror the change in the sibling repo's
`core/` (and vice-versa). A future option is to extract a third `lime_nav_core`
pip package and depend on it from both; that was deliberately deferred to honour
the "two standalone repos" layout.

The conceptual difference between the two packages is **what the interpretable
features are**:

| | `lime_path_explainer` (RAAD) | `visuo_textual_nav_explainer` (HRI) |
|---|---|---|
| Instance | local costmap image | semantic map |
| Features | SLIC obstacle superpixels | (object, affordance) pairs |
| Perturbation | turn a superpixel off | apply an affordance (hide / open) |
| Output | coloured costmap | coloured semantic map **+ textual explanation** (QSR) |

Everything downstream of "perturb → plan → deviation → Ridge → colour" is shared.
