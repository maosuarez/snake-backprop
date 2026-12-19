import numpy as np
import pytest

from common import load_config
from contracts.interfaces import GaitParams
from demo.run_route import ARENAS, ArenaSim, parse_route
from sim.rollout import SnakeSim

CFG = load_config()
ARENA = load_config(ARENAS / "sala.yaml")
SIDEWINDING = GaitParams(0, 0, np.pi / 6, np.pi / 18, np.pi / 6, np.pi, np.pi / 4)


def test_parse_route():
    places = ARENA["places"]
    assert parse_route("Ve a la mesa y luego a la puerta", places) == ["mesa", "puerta"]
    assert parse_route("mesa puerta base", places) == ["mesa", "puerta", "base"]
    for bad in ("ve a la cocina", "ve a la mesa y a la cocina", "ve"):
        with pytest.raises(ValueError):
            parse_route(bad, places)


def test_start_and_places_inside_arena():
    sim = ArenaSim(CFG, ARENA)
    start = ARENA["places"][ARENA["start"]]["pos"]
    sim.place_at(start)
    assert np.allclose(sim.pose()[0], start)
    assert np.abs(sim.centers()[:, :2]).max() < 2.0
    for p in ARENA["places"].values():
        assert np.abs(p["pos"]).max() <= 1.2


def test_arena_does_not_change_the_snake():
    # lejos de los bordes, la misma marcha debe dar lo mismo que en el piso libre
    a, b = ArenaSim(CFG, ARENA).rollout(SIDEWINDING), SnakeSim(CFG).rollout(SIDEWINDING)
    assert np.allclose(a.disp.to_array(), b.disp.to_array(), atol=1e-6)
