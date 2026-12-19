import subprocess
import sys

import numpy as np
import pytest
import torch

from common import ROOT, load_config
from contracts.interfaces import Displacement, GaitMetrics, GaitParams, ParamRanges, RolloutResult
from demo.run_demo import go_to
from model.forward_net import ForwardNet
from model.invert import BackpropInverter, invert_verified
from model.plan import PARK, Segment, SegmentPlanner, compose, rot, run_cycle, safe_cycle
from sim.rollout import SnakeSim

CFG = load_config()
R = ParamRanges.from_config(CFG)
SIDEWINDING = GaitParams(0, 0, np.pi / 6, np.pi / 18, np.pi / 6, np.pi, np.pi / 4)
OTHER = GaitParams(0.1, 0, 0.4, 0.3, 0.5, 4.0, 1.0)


@pytest.fixture
def planner():
    torch.manual_seed(0)
    net = ForwardNet([32, 32])
    net.set_normalization(R, np.random.default_rng(0).normal(0, 0.15, (100, 3)).astype(np.float32))
    return SegmentPlanner(BackpropInverter(net, R, steps=30, restarts=16), CFG)


def test_compose_matches_step_by_step():
    d = np.array([[0.1, 0.2, 0.3], [0.05, -0.1, 0.0]])
    end = compose(torch.as_tensor(d), torch.tensor([5, 3])).numpy()
    for row, n, e in zip(d, (5, 3), end, strict=True):
        seg = Segment(SIDEWINDING, n, Displacement(*row))
        assert np.allclose(seg.poses(np.zeros(2), 0.0)[-1, :2], e)
    assert np.allclose(end[1], [0.15, -0.3])  # sin giro es una suma


def test_proposals_are_feasible_and_bounded(planner):
    segs = planner.propose(np.array([1.0, 0.5]), 4)
    assert segs
    for s in segs:
        assert R.is_feasible(s.params.to_array()).all()
        assert 1 <= s.cycles <= CFG["demo"]["max_segment_cycles"]


def test_live_state_copy_is_exact():
    # en otro simulador y a mitad de una marcha, cambiar de marcha da exactamente lo mismo
    live, copy = SnakeSim(CFG), SnakeSim(CFG)
    live.reset()
    run_cycle(live, SIDEWINDING)
    copy.set_state(live.get_state())
    for s in (live, copy):
        run_cycle(s, OTHER)
    assert np.array_equal(live.data.qpos, copy.data.qpos)


def test_gait_change_has_no_reference_jump():
    sim = SnakeSim(CFG)
    sim.reset()
    run_cycle(sim, SIDEWINDING)
    before = sim.data.ctrl.copy()
    sim.step_gait(OTHER, CFG["sim"]["timestep"], ramp=OTHER.period)
    assert np.abs(sim.data.ctrl - before).max() < 0.02


def test_plan_matches_execution(planner):
    live, checker = SnakeSim(CFG), SnakeSim(CFG)
    live.reset()
    run_cycle(live, SIDEWINDING)
    goal = live.pose()[0] + [0.4, 0.2]
    plan = planner.plan_verified(checker, live.get_state(), goal)
    assert plan is not None
    for expected in plan.path[1:]:
        run_cycle(live, plan.segment.params)
        assert np.allclose(live.pose()[0], expected, atol=1e-9)
    assert np.isclose(np.linalg.norm(goal - live.pose()[0]), plan.error)


def test_no_feasible_plan_is_explicit(planner):
    live, checker = SnakeSim(CFG), SnakeSim(CFG)
    live.reset()
    # con un límite más chico que la serpiente nada cabe
    assert planner.plan_verified(checker, live.get_state(), np.array([0.5, 0]), limit=0.1) is None


def test_plan_ends_where_the_snake_can_stop(planner):
    live, checker = SnakeSim(CFG), SnakeSim(CFG)
    live.reset()
    plan = planner.plan_verified(checker, live.get_state(), np.array([0.3, 0.1]))
    for _ in range(plan.segment.cycles):
        run_cycle(live, plan.segment.params)
    assert safe_cycle(live, PARK, None)[1]
    assert np.abs(live.data.qpos[7:]).max() < 0.2  # casi recta (el servo no llega exacto)


def test_recovers_by_straightening_once():
    class NoPlan:
        def plan_verified(self, *a):
            return None

    live = SnakeSim(CFG)
    live.reset()
    r = go_to(live, live, NoPlan(), np.array([1.0, 0.0]), CFG, max_decisions=5)
    assert not r["reached"] and r["parks"] == 1 and r["decisions"] == 0


def test_invert_never_returns_a_collision(planner):
    class Colliding:
        def rollout(self, params):
            return RolloutResult(Displacement(0.1, 0, 0), GaitMetrics(0, 0, 0, 1.0))

    assert invert_verified(planner.inv, Colliding(), Displacement(0.1, 0, 0), 4) is None


def test_rot():
    assert np.allclose(rot(np.pi / 2) @ [1, 0], [0, 1])


def test_model_demo_does_not_import_mujoco():
    code = "import sys, demo.run_model; sys.exit('mujoco' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
