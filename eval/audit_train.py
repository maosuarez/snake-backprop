"""¿Sirve el filtro? Entrena en memoria con 3 conjuntos y compara en la misma validación.

todos = train actual; filtrado = train que pasa el filtro; control = igual de pequeño, al azar.
Uso:  uv run python -m eval.audit_train    (antes: eval.audit_report). No guarda checkpoints.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context

import numpy as np
import torch

from common import load_config
from contracts.interfaces import ParamRanges
from eval.audit_report import bad_mask, load
from model.forward_net import ForwardNet


def fit(args: tuple[str, int]) -> tuple[str, dict]:
    name, seed = args
    torch.set_num_threads(1)
    cfg = load_config()
    tc, z = cfg["train"], load()
    ds, bad = bad_mask(z)
    X, Y, keep = (v[ds].astype(t) for v, t in ((z["X"], "f4"), (z["Y"], "f4"), (~bad, bool)))
    idx = np.random.default_rng(cfg["seed"]).permutation(len(X))  # misma división que model.train
    n_val = int(len(X) * tc["val_frac"])
    va, tr = idx[:n_val], idx[n_val:]
    n_keep = int(keep[tr].sum())
    if name == "filtrado":
        tr = tr[keep[tr]]
    elif name == "control":
        tr = np.random.default_rng(100 + seed).choice(tr, n_keep, replace=False)
    torch.manual_seed(seed)
    net = ForwardNet(tc["hidden"])
    net.set_normalization(ParamRanges.from_config(cfg), Y[tr])
    Xt, Yt, B = torch.as_tensor(X[tr]), torch.as_tensor(Y[tr]), tc["batch_size"]
    opt = torch.optim.AdamW(net.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps = tc["epochs"] * ((len(tr) + B - 1) // B)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=steps)
    for _ in range(tc["epochs"]):  # sin early stopping: la validación no influye
        for b in torch.randperm(len(Xt)).split(B):
            loss = torch.nn.functional.smooth_l1_loss(
                net(Xt[b]) / net.y_std, Yt[b] / net.y_std, beta=0.5
            )
            opt.zero_grad(), loss.backward(), opt.step(), sched.step()
    out = {"n": len(tr)}
    for lb, v in (("val limpia", va[keep[va]]), ("val completa", va)):
        e = net.predict(X[v]) - Y[v]
        r2 = 1 - (e**2).mean(0) / Y[v].var(0)
        out[lb] = [np.hypot(e[:, 0], e[:, 1]).mean(), np.abs(e[:, 2]).mean(), *r2]
    return name, out


def main() -> None:
    names = ("todos", "filtrado", "control")
    with ProcessPoolExecutor(5, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(fit, product(names, range(3))))
    print("media de 3 semillas (± desv.): error xy en cm, |error dθ| en grados, R² dx dy dθ")
    for lb in ("val limpia", "val completa"):
        for n in names:
            A = np.array([r[lb] for m, r in res if m == n]) * [100, 180 / np.pi, 1, 1, 1]
            k = [r["n"] for m, r in res if m == n][0]
            print(f"{lb:13}{n:9} n={k}  {A.mean(0).round(2)}  ± {A.std(0, ddof=1).round(2)}")


if __name__ == "__main__":
    main()
