"""Recorrido SIN MuJoCo: solo lo que la red cree que va a pasar.

En cada tramo la red elige por backprop una marcha y cuántos ciclos usarla; el siguiente tramo
arranca donde ella misma predice que terminó. No hay física ni verificación, así que no sirve para
saber si la serpiente llegaría de verdad: para eso está `demo.run_route`.

Uso:  uv run python -m demo.run_model "ve a la mesa y luego a la silla" [--segment 0.5]
Salida en demo/videos/: modelo.mp4, modelo.png y modelo.json (las decisiones).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, load_config
from contracts.interfaces import PARAM_NAMES
from demo.places import ARENAS, parse_route, segment_goal
from model.invert import CKPT, BackpropInverter
from model.plan import Segment, SegmentPlanner, rot
from sim.gait import is_odd, joint_targets

OUT = ROOT / "demo" / "videos"
SYMBOLS = ["O_o", "O_e", "A_o", "A_e", "1/λ", "ω", "δ"]
INK, MUTED, ACCENT = "#1f2328", "#6b7280", "#d9480f"


def imagine(planner: SegmentPlanner, route: list[str], arena: dict, cfg: dict, length: float):
    """Encadena las predicciones de la red. Devuelve una lista de decisiones."""
    places, tol = arena["places"], cfg["demo"]["tolerance"]
    xy, th, out = np.array(places[arena["start"]]["pos"], dtype=float), 0.0, []
    for name in route:
        goal = np.array(places[name]["pos"], dtype=float)
        for _ in range(arena["max_decisions"]):
            if np.linalg.norm(goal - xy) < tol:
                break
            target = segment_goal(xy, goal, length)
            seg = planner.propose(rot(-th) @ (target - xy), 1)[0]
            poses = seg.poses(xy, th)
            out.append({"place": name, "segment": seg, "poses": poses, "target": target})
            xy, th = poses[-1, :2], float(poses[-1, 2])
    return out


def body(seg: Segment, t: float, xy: np.ndarray, th: float, L: float, n: int) -> np.ndarray:
    """Silueta vista desde arriba: solo la onda horizontal de la ecuación (1), sin contactos."""
    q = np.where(is_odd(n), joint_targets(seg.params, t, n), 0.0)
    a = np.pi + np.concatenate([[0.0], np.cumsum(q)])  # de la cabeza hacia la cola
    p = np.vstack([[0.0, 0.0], np.cumsum(L * np.c_[np.cos(a), np.sin(a)], axis=0)])
    h = len(p) // 2
    v = p[:h].mean(0) - p[h:].mean(0)
    return xy + (p - p.mean(0)) @ rot(th - np.arctan2(v[1], v[0])).T


class View:
    def __init__(self, arena: dict, route: list[str], steps: list[dict]):
        self.steps, lim = steps, arena["limit"]
        self.fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
        ax = self.fig.add_axes([0.045, 0.08, 0.5, 0.8])
        ax.add_patch(plt.Rectangle((-lim, -lim), 2 * lim, 2 * lim, fill=False, ec=MUTED, lw=2))
        for name, p in arena["places"].items():
            ax.add_patch(plt.Circle(p["pos"], 0.15, color=p["color"], alpha=0.75, lw=0))
            ax.annotate(
                name, p["pos"], (0, -27), textcoords="offset points", ha="center", color=INK
            )
        lims = (-lim - 0.1, lim + 0.1)
        ax.set(xlim=lims, ylim=lims, aspect="equal", xlabel="x (m)", ylabel="y (m)")
        ax.grid(alpha=0.2), ax.spines[:].set_visible(False)
        (self.past,) = ax.plot([], [], color=INK, lw=1.8, label="trayectoria imaginada")
        (self.future,) = ax.plot([], [], "--", color=ACCENT, lw=1.5, label="plan del tramo")
        (self.dots,) = ax.plot([], [], "o", color=ACCENT, ms=5, label="fin de cada ciclo")
        (self.snake,) = ax.plot(
            [], [], color="#2f9e44", lw=7, alpha=0.65, solid_capstyle="round",
            label="silueta (ecuación de marcha)",
        )  # fmt: skip
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=4, frameon=False, fontsize=8)
        text = self.fig.text
        text(0.045, 0.955, "Lo que la red cree que va a pasar", size=17, weight="bold", color=INK)
        text(
            0.955, 0.955, "SIN FÍSICA · sin MuJoCo · sin verificar", size=12, weight="bold",
            color="white", ha="right", bbox=dict(boxstyle="round,pad=0.45", fc=ACCENT, ec="none"),
        )  # fmt: skip
        text(0.59, 0.86, " → ".join(route), size=13, color=MUTED)
        self.head = text(0.59, 0.80, "", size=15, weight="bold", color=INK)
        self.info = text(0.59, 0.775, "", size=11, color=INK, va="top", linespacing=1.6)
        self.table = text(
            0.59, 0.58, "", size=11, color=INK, va="top", family="monospace", linespacing=1.5
        )
        self.log = text(
            0.59, 0.31, "", size=9.5, color=MUTED, va="top", family="monospace", linespacing=1.5
        )

    def update(self, i: int, cycle: float, trail: np.ndarray, shape: np.ndarray) -> None:
        s = self.steps[i]
        seg, poses = s["segment"], s["poses"]
        self.past.set_data(trail[:, 0], trail[:, 1])
        self.future.set_data(poses[:, 0], poses[:, 1])
        self.dots.set_data(poses[1:, 0], poses[1:, 1])
        self.snake.set_data(shape[:, 0], shape[:, 1])
        now = min(seg.cycles, int(cycle) + 1)
        self.head.set_text(f"Decisión {i + 1} de {len(self.steps)}: hacia {s['place']}")
        self.info.set_text(
            f"Una marcha para {seg.cycles} ciclos seguidos (va en el {now})\n"
            f"Por ciclo cree que avanza {seg.pred.dx:+.2f} m, se va de lado {seg.pred.dy:+.2f} m\n"
            f"y gira {np.degrees(seg.pred.dtheta):+.1f}°"
        )
        x, units = seg.params.to_array(), ["rad"] * 4 + ["rad/mód", "rad/s", "rad"]
        rows = [f"{n:<4}{v:+7.2f} {u}" for n, v, u in zip(SYMBOLS, x, units, strict=True)]
        self.table.set_text("Parámetros que eligió\n" + "\n".join(rows))
        done = [
            f"{j + 1:>2}. {d['place']:<8}{d['segment'].cycles:>3} ciclos"
            for j, d in enumerate(self.steps[: i + 1])
        ]
        self.log.set_text("Decisiones tomadas\n" + "\n".join(done[-9:]))

    def image(self) -> np.ndarray:
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def animate(view: View, cfg: dict, speed: float, path: Path) -> int:
    import imageio.v2 as imageio

    L, n, fps = cfg["sim"]["module_length"], cfg["sim"]["n_modules"] - 1, 20
    trail, count = [], 0
    with imageio.get_writer(path, fps=fps, macro_block_size=4) as w:
        for i, s in enumerate(view.steps):
            seg, T = s["segment"], s["segment"].params.period
            for t in np.arange(0, seg.cycles * T, speed / fps):
                k = min(int(t / T), seg.cycles - 1)
                a, b = s["poses"][k], s["poses"][k + 1]
                x, y, th = a + (b - a) * (t / T - k)  # dentro del ciclo solo se interpola
                trail.append([x, y])
                shape = body(seg, t, np.array([x, y]), th, L, n)
                view.update(i, t / T, np.array(trail), shape)
                w.append_data(view.image())
                count += 1
        for _ in range(fps):
            w.append_data(view.image())
    return count + fps


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("route", nargs="+", help="lugares en orden, como lista o como frase")
    ap.add_argument("--arena", default="sala")
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument(
        "--segment",
        type=float,
        default=cfg["demo"]["segment_length"],
        help="metros que cubre cada decisión; 0 = de una vez hasta el lugar",
    )
    ap.add_argument("--speed", type=float, default=2.0, help="velocidad del video")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    arena = load_config(ARENAS / f"{a.arena}.yaml")
    try:
        route = parse_route(" ".join(a.route), arena["places"])
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if not a.ckpt.exists():
        raise SystemExit(f"Falta {a.ckpt}: corre `uv run python -m model.train`")
    OUT.mkdir(parents=True, exist_ok=True)

    planner = SegmentPlanner(BackpropInverter.from_config(cfg, a.ckpt), cfg)
    steps = imagine(planner, route, arena, cfg, a.segment)
    if not steps:
        raise SystemExit("La serpiente ya está en ese lugar: no hay nada que decidir")
    print("Lo que la red cree (sin física):")
    for i, s in enumerate(steps, 1):
        seg, end = s["segment"], s["poses"][-1]
        params = dict(zip(PARAM_NAMES, seg.params.to_array().round(3).tolist(), strict=True))
        print(
            f"decisión {i}: {s['place']:8} {seg.cycles:2d} ciclos | por ciclo "
            f"{seg.pred.to_array().round(3)} | cree que termina en ({end[0]:.2f}, {end[1]:.2f})\n"
            f"    params {params}"
        )
    data = {
        "source": "red, sin física ni verificación",
        "route": route,
        "decisions": [
            {
                "place": s["place"],
                "cycles": s["segment"].cycles,
                "params": dict(
                    zip(PARAM_NAMES, s["segment"].params.to_array().tolist(), strict=True)
                ),
                "pred_per_cycle": s["segment"].pred.to_array().tolist(),
                "poses": s["poses"].tolist(),
            }
            for s in steps
        ],
    }
    (OUT / "modelo.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))

    view = View(arena, route, steps)
    if not a.no_video:
        print(f"Video de {animate(view, cfg, a.speed, OUT / 'modelo.mp4')} cuadros")
    last = steps[-1]
    seg, end = last["segment"], last["poses"][-1]
    shape = body(
        seg, 0.0, end[:2], end[2], cfg["sim"]["module_length"], cfg["sim"]["n_modules"] - 1
    )
    trail = np.vstack([s["poses"][:, :2] for s in steps])
    view.update(len(steps) - 1, seg.cycles, trail, shape)
    view.fig.savefig(OUT / "modelo.png")
    print(f"Resultados -> {OUT}/modelo.*")


if __name__ == "__main__":
    main()
