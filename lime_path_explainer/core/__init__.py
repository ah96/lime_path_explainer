"""Framework-agnostic core of the LIME local-path explainer.

Nothing in this subpackage imports ROS; everything runs in a plain Python
environment with numpy/scipy/scikit-learn/scikit-image. This is the part that
reproduces the paper's results headless.
"""

from .geometry import Pose2D, VelLimits
from .costmap import CostmapInfo, normalize_costmap, world_to_pixel, pixel_to_world
from .ridge_explainer import RidgeExplainer, Explanation
from .pipeline import LimePathExplainer, ScenarioInstance, ExplanationResult

__all__ = [
    "Pose2D",
    "VelLimits",
    "CostmapInfo",
    "normalize_costmap",
    "world_to_pixel",
    "pixel_to_world",
    "RidgeExplainer",
    "Explanation",
    "LimePathExplainer",
    "ScenarioInstance",
    "ExplanationResult",
]
