"""Valida el ciclo completo: objetivo -> red invertida -> MuJoCo -> error real.

Los params salen de `invert_verified`: la red propone `verify_k` candidatos y MuJoCo elige.
Para cada objetivo corre `trials` repeticiones con ruido (fricción ±5 %, pose inicial) y calcula
los índices de repetibilidad de Melo & Paez (inspirados en ISO 9283):
    RTx = (x̄ + 3σx) / x̄      x = avance en la dirección pedida      repetible si RTx <= 1.3
    RDd = d̄ + 3σd             d = desvío lateral a esa dirección       repetible si RDd <= 1.3·d̄
Además grafica la paridad de la red (predicho vs simulado) en el set de validación.

Uso:  uv run python -m eval.validate
Salida: eval/plots/validation.csv, eval/plots/validation.png, eval/plots/parity.png
"""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, load_config
from contracts.interfaces import DISP_NAMES, Displacement
from model.forward_net import ForwardNet
from model.invert import CKPT, BackpropInverter, invert_verified
from sim.rollout import SnakeSim

PLOTS = ROOT / "eval" / "plots"

# objetivos por ciclo (dx, dy, dθ): adelante, lateral, diagonal, atrás y giros
FIXED_TARGETS = [
    (0.10, 0.00, 0.0),
    (0.00, 0.25, 0.0),
    (0.00, -0.25, 0.0),
    (0.15, 0.15, 0.0),
    (-0.10, 0.00, 0.0),
    (0.00, 0.15, 0.3),
    (0.00, -0.15, -0.3),
    (0.10, -0.20, 0.0),
]


def repeatability(disps: np.ndarray, target: np.ndarray) -> dict:
    """disps: (trials, 3). Proyecta sobre la dirección objetivo y calcula RTx, RDd."""
    u = target[:2] / (np.linalg.norm(target[:2]) + 1e-9)
    x = disps[:, :2] @ u
    d = np.abs(disps[:, 0] * -u[1] + disps[:, 1] * u[0])
    xm, xs, dm, ds = x.mean(), x.std(), d.mean(), d.std()
    rtx = (xm + 3 * xs) / xm if xm > 1e-6 else np.inf
    rdd = dm + 3 * ds
    return {
        "x_mean": xm,
        "x_std": xs,
        "d_mean": dm,
        "d_std": ds,
        "RTx": rtx,
        "RDd": rdd,
        "repetible": bool(rtx <= 1.3 and rdd <= 1.3 * dm + 0.01),
    }  # +1 cm de tolerancia


def parity_plot(cfg: dict) -> None:
    z = np.load(ROOT / "data" / "dataset.npz")
    X, Y = z["X"], z["Y"]
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.permutation(len(X))[: int(len(X) * cfg["train"]["val_frac"])]  # mismo split que train
    pred = ForwardNet.load(CKPT).predict(X[idx])
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for k, n in enumerate(DISP_NAMES):
        y, p = Y[idx, k], pred[:, k]
        r2 = 1 - ((p - y) ** 2).mean() / y.var()
        ax[k].scatter(y, p, s=4, alpha=0.4)
        lim = [min(y.min(), p.min()), max(y.max(), p.max())]
        ax[k].plot(lim, lim, "k--", lw=0.8)
        ax[k].set_title(f"{n}: R² = {r2:.2f}"), ax[k].set_xlabel("MuJoCo"), ax[k].set_ylabel("red")
    fig.suptitle("Modelo directo en validación (por ciclo)")
    fig.tight_layout()
    fig.savefig(PLOTS / "parity.png", dpi=110)


def main() -> None:
    cfg = load_config()
    ec = cfg["eval"]
    PLOTS.mkdir(parents=True, exist_ok=True)
    parity_plot(cfg)
    inv = BackpropInverter.from_config(cfg)
    sim = SnakeSim(cfg)
    rows = []
    for i, tgt in enumerate(FIXED_TARGETS[: ec["n_targets"]]):
        target = Displacement(*tgt)
        params, pred, _ = invert_verified(inv, sim, target, cfg["invert"]["verify_k"])
        disps = np.array(
            [
                sim.rollout(params, seed=s, noise=ec["noise"]).disp.to_array()
                for s in range(ec["trials"])
            ]
        )
        real = disps.mean(0)
        rep = repeatability(disps, target.to_array())
        err = float(np.linalg.norm(real[:2] - target.to_array()[:2]))
        rows.append(
            {
                "target": tgt,
                "pred": pred.to_array().round(3).tolist(),
                "real": real.round(3).tolist(),
                "err_xy_m": round(err, 3),
                "params": params.to_array().round(3).tolist(),
                **{
                    k: (round(float(v), 3) if not isinstance(v, bool) else v)
                    for k, v in rep.items()
                },
            }
        )
        print(
            f"[{i}] objetivo {tgt} -> red {pred.to_array().round(3)} -> MuJoCo {real.round(3)} "
            f"| error {err:.3f} m/ciclo | RTx {rep['RTx']:.2f} RDd {rep['RDd']:.3f} "
            f"{'repetible' if rep['repetible'] else 'no repetible'}"
        )

    with open(PLOTS / "validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(6, 6))
    for r in rows:
        t, p = r["target"], r["real"]
        ax.annotate("", xy=t[:2], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="gray"))
        ax.annotate("", xy=p[:2], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="tab:red"))
    ax.plot([], [], c="gray", label="objetivo"), ax.plot([], [], c="tab:red", label="MuJoCo")
    ax.set_aspect("equal"), ax.grid(alpha=0.3), ax.legend()
    ax.set_xlabel("dx por ciclo (m, adelante)"), ax.set_ylabel("dy por ciclo (m, izquierda)")
    ax.set_title("Objetivo vs desplazamiento real con params invertidos")
    lim = 0.35
    ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim)
    fig.tight_layout()
    fig.savefig(PLOTS / "validation.png", dpi=110)
    errs = [r["err_xy_m"] for r in rows]
    print(
        f"Error medio {np.mean(errs):.3f} m/ciclo. Repetibles: "
        f"{sum(r['repetible'] for r in rows)}/{len(rows)}. Gráficas en {PLOTS}"
    )


if __name__ == "__main__":
    main()
