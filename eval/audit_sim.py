"""Auditoría dinámica: repite los rollouts de data/raw/v1 midiendo en CADA paso de física.

Uso:  uv run python -m eval.audit_sim [--n 6000] [--workers 6] [--repeats 3]
Salida: eval/plots/audit/metrics.npz (una fila por rollout).
Solo lee data/raw/v1 (el primer dataset).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
from tqdm import tqdm

from common import ROOT, load_config
from contracts.interfaces import GaitParams
from sim.gait import joint_targets
from sim.rollout import SnakeSim, to_frame

OUT = ROOT / "eval" / "plots" / "audit"
FMAX = 1.5  # N·m, forcerange de snake.xml
_sim = None
_repeats = 0


def load_raw() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zs = [np.load(f) for f in sorted((ROOT / "data" / "raw" / "v1").glob("batch_*.npz"))]
    return tuple(np.concatenate([z[k] for z in zs]) for k in "XYM")


def audit(sim: SnakeSim, x: np.ndarray, keep: bool = False) -> dict:
    """Mismo protocolo que SnakeSim.rollout. Con keep=True devuelve también las series."""
    m, d = sim.model, sim.data
    p = GaitParams.from_array(x)
    nj, T = sim.n_joints, p.period
    sim.reset()
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    iu, ju = np.triu_indices(nj + 1, k=2)
    n_warm = int(round(sim.warmup_cycles * T / m.opt.timestep))
    n_meas = int(round(sim.measure_cycles * T / m.opt.timestep))
    n, half = n_warm + n_meas, n_meas // 2
    ref, q, qd, tau = (np.empty((n, nj)) for _ in range(4))
    com, phi = np.empty((n, 3)), np.empty((n, nj + 1))
    dmin, head, hlen, ztop = (np.empty(n) for _ in range(4))
    nfloor, selfc, pen = np.zeros(n), np.zeros(n, bool), np.zeros(n)
    qpos, poses = [], {}
    for k in range(n):
        if k in (n_warm, n_warm + half):
            poses[k] = sim.pose()
        warm = k < n_warm
        d.ctrl[:] = joint_targets(p, d.time, nj, sim.warmup_cycles * T if warm else 0.0)
        ref[k], q[k], qd[k] = d.ctrl, d.qpos[7:], d.qvel[6:]
        if keep:
            qpos.append(d.qpos.copy())
        mujoco.mj_step(m, d)
        tau[k] = d.actuator_force
        c = sim.centers()
        com[k], ztop[k] = c.mean(0), c[:, 2].max()
        dmin[k] = np.sqrt(((c[iu] - c[ju]) ** 2).sum(1).min())
        h = len(c) // 2
        v = c[:h, :2].mean(0) - c[h:, :2].mean(0)
        head[k], hlen[k] = np.arctan2(v[1], v[0]), np.hypot(*v)
        R = d.geom_xmat[sim.geom_ids]
        phi[k] = np.arctan2(R[:, 7], R[:, 8])  # alabeo de cada módulo respecto a la vertical
        if d.ncon:
            g = d.contact.geom
            on = (g == floor).any(1)
            nfloor[k] = len(np.unique(g[on])) - 1 if on.any() else 0
            selfc[k] = (~on).any()
            pen[k] = -min(0.0, d.contact.dist.min())
    valid = not sim.unstable()
    (c0, th0), (c1, th1), (c2, th2) = poses[n_warm], poses[n_warm + half], sim.pose()
    w = slice(n_warm, n)
    d1, d2 = to_frame(c1 - c0, th0), to_frame(c2 - c1, th1)
    wrap = (th2 - th0 + np.pi) % (2 * np.pi) - np.pi
    unwrapped = np.unwrap(head[w])
    err = np.abs(q[w] - ref[w])
    roll = np.unwrap(phi[w], axis=0)
    vcom = np.linalg.norm(np.diff(com[w], axis=0), axis=1) / m.opt.timestep
    s20 = np.arange(n_warm, n)[::20]
    out = {
        "valid": valid,
        "dx": to_frame(c2 - c0, th0)[0] / 2,
        "dy": to_frame(c2 - c0, th0)[1] / 2,
        "dth": wrap / 2,
        "dth_unwrapped": (unwrapped[-1] - unwrapped[0]) / 2,
        "c1x": d1[0], "c1y": d1[1], "c2x": d2[0], "c2y": d2[1],
        "dmin": dmin[w].min(), "dmin20": dmin[s20].min(), "dmin_warm": dmin[:n_warm].min(),
        "self_contact": selfc[w].mean(), "self_contact_warm": selfc[:n_warm].mean(),
        "err_rms": np.sqrt((err**2).mean()), "err_max": err.max(),
        "qd_max": np.abs(qd[w]).max(), "qd_p99": np.percentile(np.abs(qd[w]), 99),
        "q_max": np.abs(q[w]).max(), "ref_max": np.abs(ref).max(),
        "sat": (np.abs(tau[w]) >= FMAX - 1e-3).mean(),
        "air": (nfloor[w] == 0).mean(), "nfloor": nfloor[w].mean(),
        "ztop": ztop[w].max(), "zcom": com[w, 2].max(), "vcom": vcom.max(),
        "pen": pen[w].max(),
        "roll_net": np.median(roll[-1] - roll[0]) / 2,
        "roll_range": np.median(np.ptp(roll, axis=0)),
        "head_len": min(hlen[n_warm], hlen[-1]),
        "power": (np.abs(tau[w] * qd[w])).sum(1).mean(),
    }  # fmt: skip
    if keep:
        out["series"] = dict(ref=ref, q=q, qd=qd, com=com, dmin=dmin, nfloor=nfloor, n_warm=n_warm)
        out["series"]["qpos"] = np.array(qpos)
    return out


def _init(cfg: dict, repeats: int) -> None:
    global _sim, _repeats
    _sim, _repeats = SnakeSim(cfg), repeats


def _work(x: np.ndarray) -> tuple[dict, np.ndarray]:
    r = audit(_sim, x)
    p = GaitParams.from_array(x)
    reps = [_sim.rollout(p, seed=s, noise=0.05).disp.to_array() for s in range(_repeats)]
    return r, np.array(reps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=3, help="repeticiones con ruido 5 %% por marcha")
    a = ap.parse_args()
    X, Y, M = load_raw()
    X, Y, M = X[: a.n], Y[: a.n], M[: a.n]
    with ProcessPoolExecutor(
        a.workers, initializer=_init, initargs=(load_config(), a.repeats)
    ) as ex:
        res = list(tqdm(ex.map(_work, X, chunksize=8), total=len(X), mininterval=5))
    out = {k: np.array([r[k] for r, _ in res]) for k in res[0][0]}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "metrics.npz", X=X, Y=Y, M=M, reps=np.array([r for _, r in res]), **out)
    e = np.abs(np.stack([out["dx"], out["dy"], out["dth"]], 1) - Y)[out["valid"]]
    print(f"{len(X)} rollouts. Diferencia máxima con data/raw: {e.max(0)}")


if __name__ == "__main__":
    main()
