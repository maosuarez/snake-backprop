"""Demo: "ve a (x, y)" recalculando por tramos.

La serpiente arranca en el origen mirando a +x. Por cada tramo (por defecto, 25 cm):
  1. la red, por backprop, propone marchas y número de ciclos que llegan al punto
  2. MuJoCo simula cada propuesta completa desde una copia del estado actual y elige
  3. se ejecuta el tramo y se recalcula desde donde quedó de verdad la serpiente; si a mitad del
     tramo se desvía del plan más de `replan_deviation`, recalcula ahí mismo
Graba demo/videos/demo.mp4 (si hay OpenGL) y siempre demo/videos/trayectoria.png.

Uso:  uv run python -m demo.run_demo --x 1.0 --y 0.8 [--segment 1] [--noise 0.05] [--no-video]
En Linux sin pantalla (WSL, servidor):  MUJOCO_GL=egl uv run python -m demo.run_demo ...
"""

from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, load_config
from contracts.interfaces import PARAM_NAMES
from demo.places import segment_goal
from model.invert import BackpropInverter
from model.plan import PARK, SegmentPlanner, run_cycle
from sim.rollout import SnakeSim

OUT = ROOT / "demo" / "videos"


def go_to(
    sim: SnakeSim,
    checker: SnakeSim,
    planner: SegmentPlanner,
    goal: np.ndarray,
    cfg: dict,
    *,
    max_decisions: int,
    segment: float = 0.0,
    limit: float | None = None,
    record: bool = False,
    frames: list | None = None,
    traj: list | None = None,
) -> dict:
    """Lleva la serpiente hasta `goal` (xy del mundo) planeando tramos de `segment` m (0 = todo).

    `checker` es un simulador aparte (misma arena) donde se verifican los planes completos.
    Devuelve llegó, error final (m), tiempo simulado (s), energía (J), número de planes, tramos
    y cuántas veces tuvo que enderezarse por no tener candidato factible.
    """
    dc = cfg["demo"]
    t0, energy, segments = sim.data.time, 0.0, []
    parks, parked = 0, False
    kw = dict(record=record, fps=dc["fps"], frames=frames, traj=traj)
    while True:
        com = sim.pose()[0]
        dist = float(np.linalg.norm(goal - com))
        if dist < dc["tolerance"]:
            print(f"¡Llegó! distancia final {dist:.3f} m")
            break
        if len(segments) == max_decisions:
            print(f"Se acabaron los planes; distancia final {dist:.2f} m")
            break
        clock = time.perf_counter()
        target = segment_goal(com, goal, segment)
        plan = planner.plan_verified(checker, sim.get_state(), target, limit)
        clock = time.perf_counter() - clock
        if plan is None:
            if parked:  # ni recta encuentra salida
                print(f"Sin candidato factible: se queda a {dist:.2f} m")
                break
            print("Sin candidato factible en esta postura: se endereza y vuelve a planear")
            energy += run_cycle(sim, PARK, **kw)[0]
            if sim.unstable():
                raise RuntimeError("MuJoCo se volvió inestable: el recorrido no es válido")
            parks, parked = parks + 1, True
            continue
        parked = False
        s = plan.segment
        print(
            f"plan {len(segments) + 1}: faltan {dist:.2f} m | {s.cycles} ciclos seguidos "
            f"({s.cycles * s.params.period:.1f} s) | pensó {clock:.1f} s | "
            f"error previsto {plan.error:.3f} m"
        )
        done, deviation = 0, 0.0
        for expected in plan.path[1:]:
            energy += run_cycle(sim, s.params, **kw)[0]
            if sim.unstable():
                raise RuntimeError("MuJoCo se volvió inestable: el recorrido no es válido")
            done += 1
            deviation = float(np.linalg.norm(sim.pose()[0] - expected))
            if deviation > dc["replan_deviation"]:
                print(f"  desvío de {deviation:.2f} m en el ciclo {done}: replanea")
                break
        segments.append(
            {
                "params": dict(zip(PARAM_NAMES, map(float, s.params.to_array()), strict=True)),
                "cycles_planned": s.cycles,
                "cycles_done": done,
                "deviation": deviation,
                "think_s": clock,
            }
        )
    return {
        "reached": dist < dc["tolerance"],
        "error": dist,
        "time": float(sim.data.time - t0),
        "energy": energy,
        "decisions": len(segments),
        "parks": parks,
        "segments": segments,
    }


def add_plan_args(ap: argparse.ArgumentParser, cfg: dict) -> None:
    ap.add_argument(
        "--segment",
        type=float,
        default=cfg["demo"]["segment_length"],
        help="metros que cubre cada plan; 0 = de una vez hasta el lugar",
    )


def add_noise(sim: SnakeSim, noise: float, seed: int = 0) -> None:
    """Cambia la fricción ±noise solo en la simulación que se ejecuta: el planeador no lo sabe."""
    rng = np.random.default_rng(seed)
    sim.model.geom_friction[:, 0] *= rng.uniform(1 - noise, 1 + noise, sim.model.ngeom)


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
    ap.add_argument("--noise", type=float, default=0.0, help="±fricción que el plan no conoce")
    cfg = load_config()
    add_plan_args(ap, cfg)
    a = ap.parse_args()
    dc = cfg["demo"]
    OUT.mkdir(parents=True, exist_ok=True)

    sim = SnakeSim(cfg)
    planner = SegmentPlanner(BackpropInverter.from_config(cfg), cfg)
    sim.reset()
    add_noise(sim, a.noise)
    goal = np.array([a.x, a.y])
    record = not a.no_video and can_render(sim)
    frames: list = []
    traj: list = [sim.pose()[0]]
    go_to(
        sim,
        SnakeSim(cfg),
        planner,
        goal,
        cfg,
        max_decisions=dc["max_cycles"],
        segment=a.segment,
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
