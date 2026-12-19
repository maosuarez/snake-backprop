"""Genera el dataset: muestrea parámetros, simula en MuJoCo y guarda (params, desplazamiento).

Uso:  uv run python -m data.generate [--n 20000] [--workers 6] [--seed 0]
Salida: data/raw/batch_S_XXX.npz y data/dataset.npz con
  X: (N,7) params R^7   Y: (N,3) dx, dy, dθ por ciclo   M: (N,4) speed, heading, cot, self_collision
  Q: (N,8) QUALITY_NAMES + sd_xy, sd_dtheta (variación al repetir con ruido; NaN si no se repitió)
data/raw guarda todo; dataset.npz solo lo que pasa el filtro de config.yaml (filter).
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from common import ROOT, load_config
from contracts.interfaces import (
    DISP_NAMES,
    METRIC_NAMES,
    PARAM_NAMES,
    QUALITY_NAMES,
    GaitParams,
    ParamRanges,
)

RAW_DIR = ROOT / "data" / "raw"
DATASET = ROOT / "data" / "dataset.npz"

Q_NAMES = (*QUALITY_NAMES, "sd_xy", "sd_dtheta")

_sim = None  # un simulador por proceso
_cfg: dict = {}


def _init_worker(cfg: dict) -> None:
    global _sim, _cfg
    from sim.rollout import SnakeSim

    _sim, _cfg = SnakeSim(cfg), cfg


def reject_reasons(Y: np.ndarray, M: np.ndarray, Q: np.ndarray, fc: dict) -> dict[str, np.ndarray]:
    """Motivo -> máscara de muestras a descartar. Un NaN en sd_* no cuenta como motivo."""
    q = dict(zip(Q_NAMES, Q.T, strict=True))
    return {
        "inestable": ~np.isfinite(Y).all(axis=1),
        "auto-colisión": M[:, METRIC_NAMES.index("self_collision")] > 0.5,
        "contacto propio": q["self_contact"] > fc["max_self_contact"],
        "rumbo mal definido": (q["head_len"] < fc["min_head_len"])
        | (q["turn_gap"] > fc["max_turn_gap"]),
        "servo no sigue": q["track_rms"] > fc["max_track_rms"],
        "en el aire": q["air"] > fc["max_air"],
        "no repetible": (q["sd_xy"] > fc["max_sd_xy"]) | (q["sd_dtheta"] > fc["max_sd_dtheta"]),
    }


def _simulate(x: np.ndarray) -> np.ndarray:
    p, fc = GaitParams.from_array(x), _cfg["filter"]
    r = _sim.rollout(p)
    Y = r.disp.to_array()
    M = np.array([getattr(r.metrics, n) for n in METRIC_NAMES])
    Q = np.array([*(getattr(r.quality, n) for n in QUALITY_NAMES), np.nan, np.nan])
    # repetir con ruido es lo caro: solo si todavía no hay motivo para descartarla
    if not any(f[0] for f in reject_reasons(Y[None], M[None], Q[None], fc).values()):
        reps = [
            _sim.rollout(p, seed=s, noise=_cfg["eval"]["noise"]).disp.to_array()
            for s in range(fc["repeats"])
        ]
        sd = np.std([Y, *reps], axis=0, ddof=1, dtype=float)
        sd = np.where(np.isfinite(sd), sd, np.inf)  # una repetición inestable = no repetible
        Q[-2:] = np.hypot(sd[0], sd[1]), sd[2]
    return np.concatenate([Y, M, Q])


def generate(n: int, workers: int, batch: int, seed: int, cfg: dict) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ranges = ParamRanges.from_config(cfg)
    X = ranges.sample(rng, n, cfg["data"]["max_offset_frac"])
    out = np.zeros((n, len(DISP_NAMES) + len(METRIC_NAMES) + len(Q_NAMES)), dtype=np.float32)
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg,)) as ex:
        for i, y in enumerate(
            tqdm(ex.map(_simulate, X, chunksize=16), total=n, desc="rollouts", mininterval=2)
        ):
            out[i] = y
    Y, M, Q = np.split(out, [len(DISP_NAMES), len(DISP_NAMES) + len(METRIC_NAMES)], axis=1)
    for b, start in enumerate(range(0, n, batch)):
        sl = slice(start, start + batch)
        np.savez(RAW_DIR / f"batch_{seed}_{b:03d}.npz", X=X[sl], Y=Y[sl], M=M[sl], Q=Q[sl])
    # el dataset final junta todos los lotes de data/raw (así puedes sumar semillas)
    Xs, Ys, Ms, Qs = [], [], [], []
    for f in sorted(RAW_DIR.glob("batch_*.npz")):
        z = np.load(f)
        if "Q" not in z:
            raise SystemExit(
                f"{f} es de una versión sin control de calidad: muévelo a otra carpeta"
            )
        Xs.append(z["X"]), Ys.append(z["Y"]), Ms.append(z["M"]), Qs.append(z["Q"])
    X, Y, M, Q = (np.concatenate(v) for v in (Xs, Ys, Ms, Qs))
    reasons = reject_reasons(Y, M, Q, cfg["filter"])
    ok = ~np.any(list(reasons.values()), axis=0)
    np.savez(
        DATASET,
        X=X[ok],
        Y=Y[ok],
        M=M[ok],
        Q=Q[ok],
        param_names=np.array(PARAM_NAMES),
        disp_names=np.array(DISP_NAMES),
        metric_names=np.array(METRIC_NAMES),
        quality_names=np.array(Q_NAMES),
    )
    print(f"{n} marchas en {time.time() - t0:.0f} s. Motivos de descarte (se solapan):")
    for name, f in reasons.items():
        print(f"  {name:20}{int(f.sum()):6d}")
    print(f"Dataset: {int(ok.sum())} de {len(ok)} muestras -> {DATASET}")
    return DATASET


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg["data"]["n_samples"])
    ap.add_argument("--workers", type=int, default=cfg["data"]["workers"])
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    a = ap.parse_args()
    generate(a.n, a.workers, cfg["data"]["batch"], a.seed, cfg)


if __name__ == "__main__":
    main()
