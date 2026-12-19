"""Entrena el modelo directo con el dataset de MuJoCo y guarda checkpoint + curvas de loss.

Uso:  uv run python -m model.train [--epochs 300]
Salida: model/checkpoints/forward.pt, eval/plots/loss.png, eval/plots/loss.csv
"""

from __future__ import annotations

import argparse
import csv
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import ROOT, load_config
from contracts.interfaces import DISP_NAMES, ParamRanges
from model.forward_net import ForwardNet

CKPT = ROOT / "model" / "checkpoints" / "forward.pt"
PLOTS = ROOT / "eval" / "plots"


def main() -> None:
    cfg = load_config()
    tc = cfg["train"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=tc["epochs"])
    a = ap.parse_args()

    torch.manual_seed(cfg["seed"])
    z = np.load(ROOT / "data" / "dataset.npz")
    X, Y = z["X"].astype(np.float32), z["Y"].astype(np.float32)
    ranges = ParamRanges.from_config(cfg)

    # división train / validación
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.permutation(len(X))
    n_val = int(len(X) * tc["val_frac"])
    va, tr = idx[:n_val], idx[n_val:]

    net = ForwardNet(tc["hidden"])
    net.set_normalization(ranges, Y[tr])
    Xt, Yt = torch.as_tensor(X[tr]), torch.as_tensor(Y[tr])
    Xv, Yv = torch.as_tensor(X[va]), torch.as_tensor(Y[va])

    opt = torch.optim.AdamW(net.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps_per_epoch = (len(tr) + tc["batch_size"] - 1) // tc["batch_size"]
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=tc["lr"], total_steps=a.epochs * steps_per_epoch
    )
    # loss en unidades estandarizadas para que dx, dy y dθ pesen parecido
    std = net.y_std

    def loss_fn(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.smooth_l1_loss(pred / std, y / std, beta=0.5)

    hist = []
    best_val, best_state = float("inf"), None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(Xt), tc["batch_size"]):
            b = perm[i : i + tc["batch_size"]]
            loss = loss_fn(net(Xt[b]), Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            pv = net(Xv)
            vl = loss_fn(pv, Yv).item()
            mae = (pv - Yv).abs().mean(0).numpy()
            r2 = (1 - ((pv - Yv) ** 2).mean(0) / Yv.var(0)).numpy()
        hist.append((ep, tot / len(Xt), vl, *mae))
        if vl < best_val:  # early stopping: nos quedamos con la mejor época en validación
            best_val, best_ep = vl, ep
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        if ep % 25 == 0 or ep == 1:
            print(
                f"época {ep:4d}  train {tot / len(Xt):.4f}  val {vl:.4f}  "
                f"MAE dx {mae[0]:.3f} m  dy {mae[1]:.3f} m  dθ {mae[2]:.3f} rad  "
                f"R² {r2.round(2)}"
            )

    net.load_state_dict(best_state)
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    net.save(CKPT)
    print(f"Mejor época: {best_ep} (val {best_val:.4f})")
    PLOTS.mkdir(parents=True, exist_ok=True)
    with open(PLOTS / "loss.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", *[f"val_mae_{n}" for n in DISP_NAMES]])
        w.writerows(hist)

    h = np.array(hist)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h[:, 0], h[:, 1], label="train")
    ax[0].plot(h[:, 0], h[:, 2], label="validación")
    (
        ax[0].set_yscale("log"),
        ax[0].set_xlabel("época"),
        ax[0].set_title("Loss (Huber, estandarizada)"),
    )
    ax[0].axvline(best_ep, ls="--", c="gray", lw=0.8)
    ax[0].legend()
    for k, n in enumerate(DISP_NAMES):
        ax[1].plot(h[:, 0], h[:, 3 + k], label=n)
    ax[1].set_yscale("log"), ax[1].set_xlabel("época"), ax[1].set_title("MAE en validación")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "loss.png", dpi=120)
    print(f"Listo en {time.time() - t0:.0f} s -> {CKPT}  |  curvas en {PLOTS / 'loss.png'}")


if __name__ == "__main__":
    main()
