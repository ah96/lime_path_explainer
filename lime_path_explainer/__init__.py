"""lime_path_explainer.

Reconstruction of the RAAD 2022 paper "Explaining Local Path Plans Using LIME"
(Amar Halilovic, Felix Lindner, Ulm University).

The package explains a robot's local-path-planning decisions by applying LIME
(Local Interpretable Model-agnostic Explanations) to the local costmap: it
segments the costmap into obstacles, perturbs them, queries a deterministic
local planner as a black box, measures how far the resulting local plan deviates
from the global plan, and fits a weighted Ridge surrogate whose coefficients
colour each obstacle green (reduces deviation) or red (increases deviation).

The :mod:`lime_path_explainer.core` subpackage is framework-agnostic (no ROS) and
runs headless. The optional :mod:`lime_path_explainer.ros` layer wraps it in an
rclpy node.
"""

__version__ = "0.1.0"
