"""Exporta la red entrenada y sus resultados a web/data.js para la página explicativa.

Uso:  uv run python -m web.export     (después de reentrenar o de correr eval.validate)
Necesita data/raw y data/dataset.npz. La página se abre directo: web/index.html.
"""

from __future__ import annotations

import ast
import base64
import csv
import json

import numpy as np

from common import ROOT, load_config
from contracts.interfaces import PARAM_NAMES
from data.generate import DATASET, RAW_DIR, reject_reasons
from model.forward_net import ForwardNet
from model.invert import CKPT

OUT = ROOT / "web" / "data.js"
PLOTS = ROOT / "eval" / "plots"
N_PARITY = 500  # puntos de validación que se dibujan


def cascade(fc: dict) -> dict:
    """Cuántas marchas quita cada motivo, contando cada una solo en el primero que incumple."""
    z = [np.load(f) for f in sorted(RAW_DIR.glob("batch_*.npz"))]
    Y, M, Q = (np.concatenate([a[k] for a in z]) for k in "YMQ")
    left, out = np.ones(len(Y), bool), {}
    for name, bad in reject_reasons(Y, M, Q, fc).items():
        out[name] = int((bad & left).sum())
        left &= ~bad
    return {"total": len(Y), "kept": int(left.sum()), "reasons": out}


def main() -> None:
    cfg = load_config()
    net = ForwardNet.load(CKPT)
    weights = [p.detach().numpy().astype("<f4").ravel() for p in net.mlp.parameters()]

    d = np.load(DATASET)
    X, Y = d["X"], d["Y"]
    rng = np.random.default_rng(cfg["seed"])
    val = rng.permutation(len(X))[: int(len(X) * cfg["train"]["val_frac"])]  # split de train
    pred = net.predict(X[val])
    r2 = 1 - ((pred - Y[val]) ** 2).mean(0) / Y[val].var(0)

    with open(PLOTS / "loss.csv") as f:
        loss = [
            [int(r["epoch"]), round(float(r["train_loss"]), 5), round(float(r["val_loss"]), 5)]
            for r in csv.DictReader(f)
        ]
    with open(PLOTS / "validation.csv") as f:
        targets = [
            {
                "target": ast.literal_eval(r["target"]),
                "real": np.round(ast.literal_eval(r["real"]), 3).tolist(),
                "params": np.round(ast.literal_eval(r["params"]), 3).tolist(),
                "strict": r["repetible"] == "True",
                "cm": r["repetible_1cm"] == "True",
            }
            for r in csv.DictReader(f)
        ]

    data = {
        "names": PARAM_NAMES,
        "sizes": [len(PARAM_NAMES) + 2, *net.hidden, 3],
        "low": net.p_low.tolist(),
        "high": net.p_high.tolist(),
        "yMean": net.y_mean.tolist(),
        "yStd": net.y_std.tolist(),
        "invert": cfg["invert"],
        "module": cfg["sim"]["module_length"],
        "loss": loss,
        "split": [len(X) - len(val), len(val)],
        "r2": np.round(r2, 2).tolist(),
        "parity": np.stack([Y[val], pred], 1)[:N_PARITY].round(3).tolist(),
        "cascade": cascade(cfg["filter"]),
        "targets": targets,
        "weights": base64.b64encode(np.concatenate(weights).tobytes()).decode(),
    }
    OUT.write_text(
        "// Generado por web/export.py; no editar a mano.\nconst DATA = "
        + json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        + ";\n",
        encoding="utf-8",
    )
    print(f"{OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
