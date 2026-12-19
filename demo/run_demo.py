"""Demo: "ve a (x, y)". En cada decisión la red invierte el paso pedido y MuJoCo lo ejecuta.

La serpiente arranca en el origen mirando a +x. En cada paso:
  1. objetivo relativo en el marco de la serpiente, recortado a lo que alcanza un ciclo
  2. inversión por backprop -> k candidatos; MuJoCo elige el mejor -> parámetros de la ecuación (1)
  3. 2 ciclos en MuJoCo (el primero con rampa para cambiar de marcha suave)
Graba demo/videos/demo.mp4 (si hay OpenGL) y siempre demo/videos/trayectoria.png.

Uso:  uv run python -m demo.run_demo --x 1.0 --y 0.8 [--no-video]
En Linux sin pantalla (WSL, servidor):  MUJOCO_GL=egl uv run python -m demo.run_demo ...
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, load_config
from contracts.interfaces import Displacement
from model.invert import BackpropInverter, invert_verified
from sim.rollout import SnakeSim, to_frame

OUT = ROOT / "demo" / "videos"
MAX_STEP = 0.25  # m por ciclo que le pedimos a la red como máximo (zona bien cubierta por datos)


def go_to(
    sim: SnakeSim,
    checker: SnakeSim,
    inv: BackpropInverter,
    goal: np.ndarray,
    cfg: dict,
    *,
    max_decisions: int,
    record: bool = False,
    frames: list | None = None,
    traj: list | None = None,
) -> dict:
    """Lleva la serpiente hasta `goal` (xy del mundo) recalculando la marcha en cada decisión.

    `checker` es un simulador aparte para verificar candidatos sin tocar la demo.
    Devuelve llegó, error final (m), tiempo simulado (s), energía (J) y número de decisiones.
    """
    dc = cfg["demo"]
    t0, energy, n = sim.data.time, 0.0, 0
    for n in range(max_decisions + 1):
        com, th = sim.pose()
        rel = to_frame(goal - com, th)
        dist = float(np.linalg.norm(rel))
        if dist < dc["tolerance"]:
            print(f"¡Llegó! distancia final {dist:.3f} m")
            break
        if n == max_decisions:
            print(f"Se acabaron los ciclos; distancia final {dist:.2f} m")
            break
        # cada decisión dura 2 ciclos: pedimos la mitad por ciclo, recortado a MAX_STEP
        step = rel / 2 * min(1.0, MAX_STEP / (dist / 2))
        params, pred, _ = invert_verified(
            inv,
            checker,
            Displacement(float(step[0]), float(step[1]), 0.0),
            cfg["invert"]["verify_k"],
        )
        T = params.period
        kw = dict(record=record, fps=dc["fps"], frames=frames, traj=traj)
        energy += sim.step_gait(params, T, ramp=T / 2, **kw)[0]
        energy += sim.step_gait(params, T, **kw)[0]
        if sim.unstable():
            raise RuntimeError("MuJoCo se volvió inestable: el recorrido no es válido")
        print(
            f"paso {n}: dist {dist:.2f} m | pedido {step.round(2)} "
            f"| red {pred.to_array().round(2)} | avanzó {np.linalg.norm(sim.pose()[0] - com):.2f} m"
        )
    return {
        "reached": dist < dc["tolerance"],
        "error": dist,
        "time": float(sim.data.time - t0),
        "energy": energy,
        "decisions": n,
    }


def can_render(sim: SnakeSim, camera: str = "top") -> bool:
    """False si no hay OpenGL (entonces seguimos sin video)."""
    try:
        sim.render(camera)
        return True
    except Exception as e:
        print(f"(sin video: {e})")
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=float, default=1.0)
    ap.add_argument("--y", type=float, default=0.8)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    dc = cfg["demo"]
    OUT.mkdir(parents=True, exist_ok=True)

    sim = SnakeSim(cfg)
    inv = BackpropInverter.from_config(cfg)
    sim.reset()
    goal = np.array([a.x, a.y])
    record = not a.no_video and can_render(sim)
    frames: list = []
    traj: list = [sim.pose()[0]]
    go_to(
        sim,
        SnakeSim(cfg),
        inv,
        goal,
        cfg,
        max_decisions=dc["max_cycles"],
        record=record,
        frames=frames,
        traj=traj,
    )

    traj = np.array(traj)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(traj[:, 0], traj[:, 1], label="centro de masa")
    ax.scatter(*goal, c="tab:red", marker="*", s=200, label="objetivo")
    ax.scatter(0, 0, c="k", s=30, label="inicio")
    ax.set_aspect("equal"), ax.grid(alpha=0.3), ax.legend()
    ax.set_title(f"Ve a ({a.x}, {a.y})")
    fig.savefig(OUT / "trayectoria.png", dpi=110)
    print(f"Trayectoria -> {OUT / 'trayectoria.png'}")

    if record and frames:
        import imageio.v2 as imageio

        imageio.mimsave(OUT / "demo.mp4", frames, fps=dc["fps"], macro_block_size=4)
        print(f"Video -> {OUT / 'demo.mp4'} ({len(frames)} cuadros)")


if __name__ == "__main__":
    main()
