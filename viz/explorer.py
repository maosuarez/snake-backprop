"""Explorador del dataset: cada punto es una marcha; al hacer clic, MuJoCo la simula y la muestra.

Uso:  uv run python -m viz.explorer [--port 8765]   y abre http://localhost:8765
Usa SnakeSim.rollout, el mismo protocolo con el que se generaron los datos. Solo lee el dataset.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # render sin ventana

import imageio.v2 as imageio
import mujoco
import numpy as np

from common import ROOT, load_config
from contracts.interfaces import DISP_NAMES, METRIC_NAMES, PARAM_NAMES, GaitParams, ParamRanges
from sim.rollout import SnakeSim

HTML = Path(__file__).with_name("explorer.html")
DATASET = ROOT / "data" / "dataset.npz"
W, H = 640, 400
FPS = 30


class PoseRecorder(SnakeSim):
    """Guarda la pose en cada cuadro en vez de la imagen; se dibuja después con cámara fija."""

    def render(self, camera: str = "top") -> np.ndarray:
        return self.data.qpos.copy()


class Studio:
    """Simula una marcha y hace el video. Se usa siempre desde un mismo hilo (por OpenGL)."""

    def __init__(self, cfg: dict):
        self.ranges = ParamRanges.from_config(cfg)
        self.sim = PoseRecorder(cfg)
        self.warmup = cfg["sim"]["warmup_cycles"]
        # luz más suave solo para el video: no toca la física
        self.sim.model.vis.headlight.diffuse[:] = 0.4
        self.sim.model.vis.headlight.specular[:] = 0
        self.sim.model.light_diffuse[:] = 0.5
        self.sim.model.light_specular[:] = 0
        self.view = mujoco.MjData(self.sim.model)
        self.renderer = mujoco.Renderer(self.sim.model, height=H, width=W)
        self.frame_dt = max(1, round(1 / (FPS * cfg["sim"]["timestep"]))) * cfg["sim"]["timestep"]

    def _centers(self, q: np.ndarray) -> np.ndarray:
        self.view.qpos[:] = q
        mujoco.mj_forward(self.sim.model, self.view)
        return self.view.geom_xpos[self.sim.geom_ids].copy()

    def run(self, x: np.ndarray, camera: str) -> dict:
        p = GaitParams.from_array(self.ranges.project(x))
        r = self.sim.rollout(p, record=True)
        out = {
            "valid": r.valid,
            "disp": dict(zip(DISP_NAMES, map(float, r.disp.to_array()), strict=True)),
            "metrics": {k: float(getattr(r.metrics, k)) for k in METRIC_NAMES},
            "period": p.period,
            "warmup": self.warmup * p.period,
        }
        if not r.valid:
            out["disp"] = None  # NaN no es JSON válido
            return out
        out["video"] = self._video(r.frames, camera, out["warmup"])
        return out

    def _video(self, poses: list[np.ndarray], camera: str, warmup: float) -> str:
        pts = np.array([self._centers(q) for q in poses])  # (cuadros, módulos, 3)
        com = pts.mean(axis=1)
        lo, hi = pts.reshape(-1, 3).min(0), pts.reshape(-1, 3).max(0)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [*(lo[:2] + hi[:2]) / 2, 0.03]
        cam.azimuth, cam.elevation = 90, -89.9 if camera == "top" else -40
        fov = np.radians(self.sim.model.vis.global_.fovy)
        span = max(hi[1] - lo[1], (hi[0] - lo[0]) * H / W, 0.7)
        cam.distance = 1.1 * span / (2 * np.tan(fov / 2))
        start = round(warmup / self.frame_dt)  # cuadro donde empieza la medición
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            with imageio.get_writer(path, fps=1 / self.frame_dt, macro_block_size=8) as w:
                for k, q in enumerate(poses):
                    self._centers(q)
                    self.renderer.update_scene(self.view, camera=cam)
                    # rastro del centro de masa: gris = calentamiento, naranja = medido
                    for j in range(0, k + 1, 3):
                        rgba = [0.45, 0.45, 0.45, 1] if j < start else [0.96, 0.45, 0.19, 1]
                        self._dot([com[j, 0], com[j, 1], 0.004], rgba)
                    w.append_data(self.renderer.render())
            return base64.b64encode(path.read_bytes()).decode()

    def _dot(self, pos: list[float], rgba: list[float]) -> None:
        scn = self.renderer.scene
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.01, 0, 0]),
            np.array(pos, dtype=float),
            np.eye(3).flatten(),
            np.array(rgba, dtype=np.float32),
        )
        scn.geoms[scn.ngeom].emission = 1  # que se vea aunque haya sombra
        scn.ngeom += 1


def dataset_json(cfg: dict) -> bytes:
    z = np.load(DATASET)
    r = ParamRanges.from_config(cfg)
    return json.dumps(
        {
            "params": PARAM_NAMES,
            "X": z["X"].tolist(),
            "Y": z["Y"].tolist(),
            "M": z["M"].tolist(),
            "SD": z["Q"][:, -2:].tolist(),  # variación al repetir con ruido: xy (m), giro (rad)
            "low": r.low.tolist(),
            "high": r.high.tolist(),
        }
    ).encode()


def make_handler(data: bytes, studio, pool: ThreadPoolExecutor):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            if u.path == "/":
                self._send(HTML.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/data.json":
                self._send(data, "application/json")
            elif u.path == "/sim":
                q = parse_qs(u.query)
                try:
                    x = np.array([float(v) for v in q["p"][0].split(",")])
                    if x.shape != (len(PARAM_NAMES),) or not np.isfinite(x).all():
                        raise ValueError("se esperan 7 números")
                except (KeyError, ValueError) as e:
                    self._send(json.dumps({"error": str(e)}).encode(), "application/json", 400)
                    return
                try:
                    res = pool.submit(studio.result().run, x, q.get("cam", ["side"])[0]).result()
                    self._send(json.dumps(res).encode(), "application/json")
                except Exception as e:  # que el error se vea en la página, no solo en consola
                    self._send(json.dumps({"error": repr(e)}).encode(), "application/json", 500)
            else:
                self._send(b"no existe", "text/plain", 404)

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if not DATASET.exists():
        raise SystemExit("Falta data/dataset.npz: corre `uv run python -m data.generate`")
    cfg = load_config()
    pool = ThreadPoolExecutor(1)
    studio = pool.submit(Studio, cfg)  # el contexto OpenGL vive en el hilo del pool
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(dataset_json(cfg), studio, pool))
    print(f"Explorador en http://localhost:{a.port}  (Ctrl+C para salir)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
