import numpy as np

from common import load_config
from contracts.interfaces import N_PARAMS, PI_3, Displacement, GaitParams, ParamRanges
from sim.gait import joint_targets

CFG = load_config()
R = ParamRanges.from_config(CFG)


def test_roundtrip():
    p = GaitParams(0.1, 0.0, 0.5, 0.2, 0.5, np.pi, np.pi / 4)
    assert GaitParams.from_array(p.to_array()) == GaitParams(*map(float, p.to_array()))
    d = Displacement(0.1, -0.2, 0.3)
    assert np.allclose(Displacement.from_array(d.to_array()).to_array(), d.to_array())


def test_sample_is_feasible():
    x = R.sample(np.random.default_rng(0), 1000)
    assert x.shape == (1000, N_PARAMS)
    assert R.is_feasible(x).all()


def test_project_makes_feasible():
    x = np.random.default_rng(1).normal(0, 3, (500, N_PARAMS)).astype(np.float32)
    assert R.is_feasible(R.project(x)).all()


def test_lissajous_full_form():
    p = GaitParams(0, 0, 0.5, 0.5, 0.0, np.pi, np.pi / 2).to_full()
    assert p.omega_o == p.omega_e and p.lam_o == p.lam_e and np.isinf(p.lam_o)


def test_joint_bounds():
    x = R.sample(np.random.default_rng(2), 200)
    for row in x:
        for t in np.linspace(0, 4, 9):
            assert np.all(np.abs(joint_targets(GaitParams.from_array(row), t, 15)) <= PI_3 + 1e-6)
