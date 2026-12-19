import numpy as np
import torch

from common import load_config
from contracts.interfaces import Displacement, ParamRanges
from model.forward_net import ForwardNet
from model.invert import BackpropInverter

CFG = load_config()
R = ParamRanges.from_config(CFG)


def test_forward_shapes():
    net = ForwardNet([32, 32])
    x = R.sample(np.random.default_rng(0), 10)
    assert net.predict(x).shape == (10, 3)


def test_inversion_stays_feasible(tmp_path):
    net = ForwardNet([32, 32])
    net.set_normalization(R, np.random.default_rng(0).normal(size=(100, 3)).astype(np.float32))
    inv = BackpropInverter(net, R, steps=20, restarts=8)
    params, pred = inv.invert(Displacement(0.1, 0.2, 0.0))
    assert R.is_feasible(params.to_array()).all()
    assert torch.isfinite(torch.as_tensor(pred.to_array())).all()
