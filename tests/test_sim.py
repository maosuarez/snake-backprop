import numpy as np

from common import ROOT, load_config
from contracts.interfaces import GaitParams
from sim.rollout import SnakeSim

CFG = load_config()
SIDEWINDING = GaitParams(0, 0, np.pi / 6, np.pi / 18, np.pi / 6, np.pi, np.pi / 4)


def test_sidewinding_moves():
    # con fricción isotrópica, el sidewinding del paper debe desplazar la serpiente
    r = SnakeSim(CFG).rollout(SIDEWINDING)
    assert np.hypot(r.disp.dx, r.disp.dy) > 0.05
    assert r.metrics.self_collision == 0.0


def test_no_motion_without_amplitude():
    r = SnakeSim(CFG).rollout(GaitParams(0, 0, 0, 0, 0.5, np.pi, 0))
    assert np.hypot(r.disp.dx, r.disp.dy) < 0.01


def test_deterministic():
    s = SnakeSim(CFG)
    a, b = s.rollout(SIDEWINDING).disp, s.rollout(SIDEWINDING).disp
    assert np.allclose(a.to_array(), b.to_array())


def test_unstable_rollout_is_invalid(monkeypatch, tmp_path):
    # MuJoCo reinicia el estado si hay NaN/valores enormes: no debe pasar por muestra buena
    monkeypatch.chdir(tmp_path)  # ahí escribe MUJOCO_LOG.TXT
    s = SnakeSim(CFG)
    step = s.step_gait

    def broken(*a, **k):
        s.data.qvel[0] = 1e12
        return step(*a, **k)

    monkeypatch.setattr(s, "step_gait", broken)
    r = s.rollout(SIDEWINDING)
    assert not r.valid and np.isnan(r.disp.to_array()).all()
    monkeypatch.undo()
    assert s.rollout(SIDEWINDING).valid  # el siguiente rollout vuelve a ser válido


def test_collision_is_checked_every_step():
    # marcha que se cierra en anillo: la revisión cada 20 pasos la dejaba pasar
    import json

    x = json.loads((ROOT / "tests" / "ring_gait.json").read_text())
    r = SnakeSim(CFG).rollout(GaitParams.from_array(x))
    assert r.metrics.self_collision == 1.0
    assert r.quality.min_dist < CFG["sim"]["module_length"]


def test_quality_of_a_good_gait():
    q = SnakeSim(CFG).rollout(SIDEWINDING).quality
    fc = CFG["filter"]
    assert q.self_contact == 0 and q.air < fc["max_air"] and q.track_rms < fc["max_track_rms"]
    assert q.head_len > fc["min_head_len"] and q.turn_gap < fc["max_turn_gap"]
