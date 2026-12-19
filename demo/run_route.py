"""Recorrido por lugares con nombre dentro de una arena, con puntaje.

Uso:  uv run python -m demo.run_route "ve a la mesa y luego a la puerta" [--no-video]
      uv run python -m demo.run_route mesa puerta base --ckpt otra/ruta/forward.pt
En WSL/servidor:  MUJOCO_GL=egl uv run python -m demo.run_route ...
Salida en demo/videos/: recorrido.mp4 (si hay OpenGL), recorrido.png y recorrido.json (puntaje).

La red no sabe de obstáculos: las rutas entre lugares tienen que estar despejadas.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from common import ROOT, load_config
from demo.run_demo import OUT, can_render, go_to
from model.invert import CKPT, BackpropInverter
from sim.rollout import SnakeSim

ARENAS = ROOT / "sim" / "arenas"
FILLER = set(
    "ve ir anda camina vuelve regresa pasa a al hasta hacia por el la los las y e luego despues "
    "entonces primero finalmente ultimo de".split()
)


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def parse_route(text: str, places: dict) -> list[str]:
    """'ve a la mesa y luego a la puerta' -> ['mesa', 'puerta']. Falla si no conoce un lugar."""
    known = {normalize(p): p for p in places}
    words = [w for w in re.findall(r"\w+", normalize(text)) if w in known or w not in FILLER]
    unknown = [w for w in words if w not in known]
    if unknown or not words:
        raise ValueError(
            f"No conozco {unknown or 'ningún lugar ahí'}. Lugares: {', '.join(places)}"
        )
    return [known[w] for w in words]


class ArenaSim(SnakeSim):
    """SnakeSim dentro de una arena; dibuja los lugares encima de la imagen."""

    def __init__(self, cfg: dict, arena: dict):
        super().__init__(cfg, ARENAS / arena["xml"])
        self.arena = arena
        # luz más suave solo para el video: no toca la física
        self.model.vis.headlight.diffuse[:] = 0.4
        self.model.vis.headlight.specular[:] = 0
        self.model.light_diffuse[:] = 0.5
        self.model.light_specular[:] = 0

    def place_at(self, xy: np.ndarray) -> None:
        """Pose recta con el centro de masa en xy."""
        self.reset()
        self.data.qpos[:2] += np.asarray(xy) - self.pose()[0]
        mujoco.mj_forward(self.model, self.data)

    def render(self, camera: str = "top") -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=540, width=960)
        self._renderer.update_scene(self.data, camera=self.arena["camera"])
        scn = self._renderer.scene
        for name, p in self.arena["places"].items():
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.array([0.15, 0.002, 0]),
                np.array([*p["pos"], 0.002]),
                np.eye(3).flatten(),
                np.array([*p["color"], 1], dtype=np.float32),
            )
            g.label = name
            scn.ngeom += 1
        return self._renderer.render().copy()


def plot(arena: dict, route: list[str], traj: np.ndarray, score: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.add_patch(plt.Rectangle((-2, -2), 4, 4, fill=False, ec="#595966", lw=3))
    ax.plot(traj[:, 0], traj[:, 1], color="#191919", lw=1.5, label="centro de masa")
    for name, p in arena["places"].items():
        ax.add_patch(plt.Circle(p["pos"], 0.15, color=p["color"], alpha=0.8))
        ax.annotate(name, p["pos"], (0, 18), textcoords="offset points", ha="center")
    ax.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.set_title(f"{' → '.join(route)}: llegó a {score['reached']} de {len(route)}")
    ax.grid(alpha=0.3), ax.legend(loc="lower right")
    fig.savefig(path, dpi=110), plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("route", nargs="+", help="lugares en orden, como lista o como frase")
    ap.add_argument("--arena", default="sala")
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    cfg, arena = load_config(), load_config(ARENAS / f"{a.arena}.yaml")
    places = arena["places"]
    try:
        route = parse_route(" ".join(a.route), places)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if not a.ckpt.exists():
        raise SystemExit(f"Falta {a.ckpt}: corre `uv run python -m model.train`")
    OUT.mkdir(parents=True, exist_ok=True)

    sim = ArenaSim(cfg, arena)
    inv = BackpropInverter.from_config(cfg, a.ckpt)
    checker = SnakeSim(cfg)
    sim.place_at(places[arena["start"]]["pos"])
    record = not a.no_video and can_render(sim)
    frames: list = []
    traj: list = [sim.pose()[0]]
    legs = []
    for name in route:
        print(f"--- {name}")
        res = go_to(
            sim,
            checker,
            inv,
            np.array(places[name]["pos"]),
            cfg,
            max_decisions=arena["max_decisions"],
            record=record,
            frames=frames,
            traj=traj,
        )
        legs.append({"place": name, **res})

    score = {
        "route": route,
        "reached": sum(x["reached"] for x in legs),
        "time": sum(x["time"] for x in legs),
        "energy": sum(x["energy"] for x in legs),
        "legs": legs,
    }
    print(f"\n{'lugar':10}{'llegó':>7}{'error m':>9}{'tiempo s':>10}{'energía J':>11}{'pasos':>7}")
    for x in legs:
        print(
            f"{x['place']:10}{'sí' if x['reached'] else 'no':>7}{x['error']:9.2f}"
            f"{x['time']:10.1f}{x['energy']:11.1f}{x['decisions']:7d}"
        )
    print(
        f"Llegó a {score['reached']} de {len(route)} en {score['time']:.1f} s simulados "
        f"y {score['energy']:.1f} J"
    )
    (OUT / "recorrido.json").write_text(json.dumps(score, indent=2, ensure_ascii=False))
    plot(arena, route, np.array(traj), score, OUT / "recorrido.png")
    if frames:
        import imageio.v2 as imageio

        imageio.mimsave(OUT / "recorrido.mp4", frames, fps=cfg["demo"]["fps"], macro_block_size=4)
    print(f"Resultados -> {OUT}/recorrido.*")


if __name__ == "__main__":
    main()
