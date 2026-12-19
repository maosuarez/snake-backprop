"""Visor 3D nativo de MuJoCo con una marcha en bucle (necesita pantalla; en WSL, WSLg).

Uso:  uv run python -m viz.viewer --sample 100
      uv run python -m viz.viewer --params 0 0 0.52 0.17 0.52 3.14 0.785 --speed 0.5
Ratón: izquierdo gira, derecho desplaza, rueda acerca. Espacio: pausa.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import mujoco.viewer
import numpy as np

from common import ROOT, load_config
from contracts.interfaces import PARAM_NAMES, Displacement, GaitParams
from sim.gait import joint_targets
from sim.rollout import SnakeSim


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sample", type=int, default=0, help="índice en data/dataset.npz")
    g.add_argument("--params", type=float, nargs=7, metavar=PARAM_NAMES)
    ap.add_argument("--speed", type=float, default=1.0, help="1 = tiempo real, 0.5 = mitad")
    ap.add_argument("--seconds", type=float, default=np.inf, help="cierra solo tras este tiempo")
    a = ap.parse_args()

    if a.params:
        x = np.array(a.params)
    else:
        z = np.load(ROOT / "data" / "dataset.npz")
        x = z["X"][a.sample]
        print("por ciclo:", Displacement.from_array(z["Y"][a.sample]))
    p = GaitParams.from_array(x)
    print(p)

    cfg = load_config()
    sim = SnakeSim(cfg)
    sim.reset()
    m, d = sim.model, sim.data
    ramp = cfg["sim"]["warmup_cycles"] * p.period
    paused = False

    def on_key(key: int) -> None:
        nonlocal paused
        if key == 32:
            paused = not paused

    t0 = time.time()
    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.5, -35, 90
        while v.is_running() and time.time() - t0 < a.seconds:
            tic = time.time()
            if not paused:
                for _ in range(4):  # 4 pasos por cuadro = 50 Hz en tiempo real
                    d.ctrl[:] = joint_targets(p, d.time, sim.n_joints, ramp)
                    mujoco.mj_step(m, d)
            v.sync()
            time.sleep(max(0.0, 4 * m.opt.timestep / a.speed - (time.time() - tic)))
    # En WSLg el driver gráfico se cae al terminar Python, ya con el visor cerrado: salimos directo.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
