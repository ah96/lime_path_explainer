"""End-to-end pipeline and scenario loading."""

import numpy as np
import pytest

from lime_path_explainer.core import CostmapInfo, LimePathExplainer, Pose2D, ScenarioInstance
from lime_path_explainer.core.planner import ElasticBandPlanner
from lime_path_explainer.scenarios import available_scenarios, load_scenario
from lime_path_explainer.scenarios.synthetic import BUILDERS


def _one_obstacle_instance():
    cm = np.zeros((60, 60), dtype=np.int16)
    cm[30:45, 25:35] = 100  # single obstacle on the path
    info = CostmapInfo(resolution=0.05, origin_x=-1.5, origin_y=-0.75, width=60, height=60)
    gy = np.linspace(0.0, 2.0, 30)
    plan = np.column_stack([np.zeros_like(gy), gy])
    return ScenarioInstance(
        costmap=cm, costmap_info=info, global_plan=plan,
        start_pose=Pose2D(0.0, 0.0, np.pi / 2), name="tiny")


def test_pipeline_runs_and_colours():
    result = LimePathExplainer(ElasticBandPlanner(), mode="one_off").explain(
        _one_obstacle_instance())
    assert result.n_features >= 2  # free space + at least one obstacle
    assert result.explanation_image.shape == (60, 60, 3)
    assert result.original_deviation >= 0.0
    # at least one obstacle segment received a non-zero coefficient
    nonzero = [w for label, w in result.coefficients.items() if label != 0 and abs(w) > 0]
    assert len(nonzero) >= 1


def test_pipeline_is_deterministic():
    inst = _one_obstacle_instance()
    a = LimePathExplainer(ElasticBandPlanner(), mode="one_off").explain(inst)
    b = LimePathExplainer(ElasticBandPlanner(), mode="one_off").explain(inst)
    assert a.coefficients.keys() == b.coefficients.keys()
    for k in a.coefficients:
        assert abs(a.coefficients[k] - b.coefficients[k]) < 1e-9


@pytest.mark.parametrize("name", ["doorway", "blocked_doorway", "clutter"])
def test_synthetic_builders(name):
    inst = BUILDERS[name]()
    assert inst.costmap.shape == (160, 160)
    assert (inst.costmap > 0).any()


def test_baked_scenarios_load():
    names = available_scenarios()
    # The repo ships the three RAAD paper scenarios.
    assert {"C1_paper", "C2_paper", "C3_paper"} <= set(names)
    inst = load_scenario("C1_paper")
    assert inst.costmap.shape == (160, 160)
    assert inst.global_plan.shape[1] == 2
