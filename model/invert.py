"""Inversión por backprop: congelamos la red y hacemos descenso de gradiente sobre los parámetros.

    min_x  ||f(x)[:2] - target[:2]||² + w·(f(x)[2] - target[2])²   s.a.  x factible

Con `invert_verified`, MuJoCo elige entre los k mejores candidatos de la red.
Se lanzan varios inicios aleatorios en paralelo (la función tiene muchos mínimos locales) y
después de cada paso se proyecta al espacio factible del paper (rangos + |O| + |A| <= π/3).

Uso:  uv run python -m model.invert --dx 0.0 --dy 0.25 --dtheta 0
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from common import ROOT, load_config
from contracts.interfaces import PARAM_NAMES, PI_3, Displacement, GaitParams, ParamRanges
from model.forward_net import ForwardNet

CKPT = ROOT / "model" / "checkpoints" / "forward.pt"
DELTA = PARAM_NAMES.index("delta")


class BackpropInverter:
    """Implementa contracts.Inverter."""

    def __init__(
        self,
        net: ForwardNet,
        ranges: ParamRanges,
        steps: int = 300,
        lr: float = 0.03,
        restarts: int = 64,
        weight_dtheta: float = 0.1,
        seed: int = 0,
    ):
        self.net = net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.ranges = ranges
        self.steps, self.lr, self.restarts, self.w = steps, lr, restarts, weight_dtheta
        self.rng = np.random.default_rng(seed)
        self.low = torch.as_tensor(ranges.low)
        self.high = torch.as_tensor(ranges.high)

    @classmethod
    def from_config(cls, cfg: dict, ckpt=CKPT) -> BackpropInverter:
        ic = cfg["invert"]
        return cls(
            ForwardNet.load(ckpt),
            ParamRanges.from_config(cfg),
            ic["steps"],
            ic["lr"],
            ic["restarts"],
            ic["weight_dtheta"],
            cfg["seed"],
        )

    def _project(self, x: torch.Tensor) -> None:
        """Proyección in-place al espacio factible."""
        x[:, DELTA] = torch.remainder(x[:, DELTA] + np.pi, 2 * np.pi) - np.pi
        x.copy_(torch.maximum(torch.minimum(x, self.high), self.low))
        for o, a in ((0, 2), (1, 3)):
            room = (PI_3 - x[:, a]).clamp(min=0.0)
            x[:, o] = torch.maximum(torch.minimum(x[:, o], room), -room)

    def invert(self, target: Displacement) -> tuple[GaitParams, Displacement]:
        cands = self.candidates(target, 1)
        return cands[0]

    def candidates(self, target: Displacement, k: int) -> list[tuple[GaitParams, Displacement]]:
        """Los k mejores inicios (distintos) según la red, del mejor al peor."""
        t = torch.as_tensor(target.to_array())
        w = torch.tensor([1.0, 1.0, self.w])
        x = torch.as_tensor(self.ranges.sample(self.rng, self.restarts)).requires_grad_(True)
        # el paso se escala por el ancho de cada rango (así todos se mueven parecido)
        scale = self.high - self.low
        opt = torch.optim.Adam([x], lr=self.lr)
        for _ in range(self.steps):
            loss_each = ((self.net(x) - t) ** 2 * w).sum(-1)
            opt.zero_grad()
            loss_each.sum().backward()
            x.grad *= scale
            opt.step()
            with torch.no_grad():
                self._project(x)
        with torch.no_grad():
            pred = self.net(x)
            order = torch.argsort(((pred - t) ** 2 * w).sum(-1))[:k].tolist()
        return [
            (GaitParams.from_array(x[i].detach().numpy()), Displacement.from_array(pred[i].numpy()))
            for i in order
        ]


def invert_verified(
    inv: BackpropInverter, sim, target: Displacement, k: int
) -> tuple[GaitParams, Displacement, Displacement]:
    """La red propone k candidatos y MuJoCo elige el que de verdad más se acerca.

    La inversión tiende a explotar los errores de la red (encuentra params donde la red se
    equivoca a su favor). Verificar unos pocos candidatos en simulación lo corrige barato.
    Devuelve (params, predicción de la red, desplazamiento real en MuJoCo).
    """
    t = target.to_array()
    w = np.array([1.0, 1.0, inv.w])
    best = None
    for params, pred in inv.candidates(target, max(1, k)):
        r = sim.rollout(params)
        real = r.disp
        err = float((((real.to_array() - t) ** 2) * w).sum()) if r.valid else np.inf
        if best is None or err < best[0]:
            best = (err, params, pred, real)
    return best[1], best[2], best[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=0.0, help="m por ciclo hacia adelante")
    ap.add_argument("--dy", type=float, default=0.25, help="m por ciclo a la izquierda")
    ap.add_argument("--dtheta", type=float, default=0.0, help="rad por ciclo")
    ap.add_argument("--check", action="store_true", help="verificar candidatos en MuJoCo")
    a = ap.parse_args()
    cfg = load_config()
    inv = BackpropInverter.from_config(cfg)
    target = Displacement(a.dx, a.dy, a.dtheta)
    print("objetivo :", target)
    if a.check:
        from sim.rollout import SnakeSim

        sim = SnakeSim(cfg)
        params, pred, _ = invert_verified(inv, sim, target, cfg["invert"]["verify_k"])
        r = sim.rollout(params)
        print("params   :", params, "\npredicho :", pred)
        print("MuJoCo   :", r.disp, "\nmétricas :", r.metrics)
    else:
        params, pred = inv.invert(target)
        print("params   :", params, "\npredicho :", pred)


if __name__ == "__main__":
    main()
