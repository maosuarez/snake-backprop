"""Planeación por tramos: una marcha y N ciclos que llevan a la serpiente hasta un punto.

La red predice el desplazamiento de UN ciclo en el marco del cuerpo al inicio de ese ciclo. Si la
marcha gira, los ciclos no se suman: se componen en SE(2). La inversión hace backprop a través de
esa composición. Este módulo no importa MuJoCo; `plan_verified` recibe el simulador ya hecho.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from contracts.interfaces import Displacement, GaitParams
from model.invert import BackpropInverter

TURN_WEIGHT = 1e-3  # m²/rad²: entre soluciones iguales, la que gira menos
PARK = GaitParams(0.0, 0.0, 0.0, 0.0, 0.0, np.pi, 0.0)  # parada: se endereza en un ciclo (2 s)
MIN_DIFF = 0.15  # distancia mínima (params normalizados) entre candidatos a verificar


def rot(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def compose(d: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Posición final (B, 2) tras n (B,) ciclos iguales de desplazamiento d (B, 3)."""
    k = torch.arange(int(n.max()))
    on = (k < n[:, None]).to(d.dtype)
    a = d[:, 2:3] * k
    c, s = (torch.cos(a) * on).sum(-1), (torch.sin(a) * on).sum(-1)
    return torch.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], -1)


@dataclass(frozen=True)
class Segment:
    params: GaitParams
    cycles: int
    pred: Displacement  # por ciclo, según la red

    def poses(self, xy: np.ndarray, theta: float) -> np.ndarray:
        """(cycles + 1, 3): x, y, rumbo en el mundo al final de cada ciclo, según la red."""
        out = [np.array([*xy, theta])]
        for _ in range(self.cycles):
            x, y, th = out[-1]
            dx, dy = rot(th) @ [self.pred.dx, self.pred.dy]
            out.append(np.array([x + dx, y + dy, th + self.pred.dtheta]))
        return np.array(out)


@dataclass(frozen=True)
class VerifiedPlan:
    segment: Segment  # cycles = ciclos que se ejecutan (el primero es la transición)
    path: np.ndarray  # (cycles + 1, 2) centro de masa en MuJoCo al final de cada ciclo
    error: float  # m, distancia al punto pedido al terminar
    energy: float  # J


class SegmentPlanner:
    def __init__(self, inv: BackpropInverter, cfg: dict):
        self.inv, dc = inv, cfg["demo"]
        self.min_step, self.max_step = dc["step_range"]
        self.max_cycles = dc["max_segment_cycles"]
        self.rounds, self.energy_w = dc["refine_rounds"], dc["energy_weight"]
        self.good = dc["tolerance"] / 3  # con este error ya no vale la pena refinar
        self.k = max(1, cfg["invert"]["verify_k"])

    def propose(self, rel: np.ndarray, k: int, near: Segment | None = None) -> list[Segment]:
        """Los k mejores tramos distintos, según la red, para llegar a `rel` (marco del cuerpo).

        Con `near`, la mitad de los inicios parten de ese tramo (para corregirlo).
        """
        inv, dist = self.inv, float(np.linalg.norm(rel))
        lo = min(self.max_cycles, max(1, int(np.ceil(dist / self.max_step))))
        hi = min(self.max_cycles, max(lo, int(np.ceil(dist / self.min_step))))
        x0 = inv.ranges.sample(inv.rng, inv.restarts)
        n = lo + np.arange(inv.restarts) % (hi - lo + 1)
        if near is not None:
            h = inv.restarts // 2
            noise = inv.rng.normal(0, 0.01, (h, x0.shape[1])) * (inv.ranges.high - inv.ranges.low)
            x0[:h] = inv.ranges.project(near.params.to_array() + noise)
            n[:h] = near.cycles
        n, t = torch.as_tensor(n), torch.as_tensor(rel, dtype=torch.float32)

        def loss(d: torch.Tensor) -> torch.Tensor:
            over = (d[:, :2].norm(dim=-1) - self.max_step).clamp(min=0)  # fuera de los datos
            turn = TURN_WEIGHT * (n * d[:, 2]) ** 2
            return ((compose(d, n) - t) ** 2).sum(-1) + (n * over) ** 2 + turn

        x, pred, val = inv.descend(torch.as_tensor(x0), loss)
        unit = ((x - inv.low) / (inv.high - inv.low)).numpy()
        picked: list[int] = []
        for i in torch.argsort(val).tolist():
            far = all(n[i] != n[j] or np.linalg.norm(unit[i] - unit[j]) > MIN_DIFF for j in picked)
            if far:
                picked.append(i)
            if len(picked) == k:
                break
        return [
            Segment(
                GaitParams.from_array(x[i].numpy()),
                int(n[i]),
                Displacement.from_array(pred[i].numpy()),
            )
            for i in picked
        ]

    def _verify(self, seg: Segment, sim, state, goal, limit) -> VerifiedPlan | None:
        """Simula el tramo desde el estado vivo y elige en qué ciclo conviene parar.

        Solo se puede parar donde la serpiente alcanza a enderezarse sin chocar: así el siguiente
        plan no arranca en una postura sin salida.
        """
        sim.set_state(state)
        path, energy, stops = [sim.pose()[0]], 0.0, []
        for c in range(1, min(self.max_cycles, seg.cycles + 2) + 1):
            work, ok = safe_cycle(sim, seg.params, limit)
            if not ok:
                break  # de aquí en adelante no sirve; lo anterior sí era válido
            energy += work
            path.append(sim.pose()[0])
            err = float(np.linalg.norm(goal - path[-1]))
            stops.append((err + self.energy_w * energy, c, err, energy, sim.get_state()))
        for _, c, err, energy, end in sorted(stops, key=lambda s: s[0]):
            sim.set_state(end)
            if safe_cycle(sim, PARK, limit)[1]:
                done = Segment(seg.params, c, seg.pred)
                return VerifiedPlan(done, np.array(path[: c + 1]), err, energy)
        return None

    def plan_verified(
        self, sim, state: tuple, goal: np.ndarray, limit: float | None = None
    ) -> VerifiedPlan | None:
        """La red propone tramos y MuJoCo los simula completos desde `state`.

        Si el mejor no llega bien (transición, errores de la red), se le corrige la puntería con
        el error medido y se vuelve a proponer. None si ningún candidato es factible.
        """
        sim.set_state(state)
        xy, th = sim.pose()
        aim, near, best = rot(-th) @ (goal - xy), None, None
        for _ in range(self.rounds):
            plans = [
                p
                for s in self.propose(aim, self.k, near)
                if (p := self._verify(s, sim, state, goal, limit)) is not None
            ]
            for p in plans:
                if best is None or self._score(p) < self._score(best):
                    best = p
            if best is None:
                continue  # otros inicios aleatorios
            if best.error <= self.good:
                break
            near = best.segment
            believed = near.poses(np.zeros(2), 0.0)[-1, :2]
            aim = believed + rot(-th) @ (goal - best.path[-1])
        return best

    def _score(self, p: VerifiedPlan) -> float:
        return p.error + self.energy_w * p.energy


def run_cycle(sim, params: GaitParams, **kw) -> tuple[float, float]:
    """Un ciclo de la marcha; el primero tras un cambio mezcla desde la referencia anterior.

    La verificación y la ejecución usan esta misma función: mismo horizonte y misma transición.
    """
    return sim.step_gait(params, params.period, ramp=params.period, **kw)


def safe_cycle(sim, params: GaitParams, limit: float | None) -> tuple[float, bool]:
    """Un ciclo; devuelve (energía, sin choques propios, inestabilidad ni salida de la arena)."""
    log: dict = {}
    work, dmin = run_cycle(sim, params, log=log)
    inside = limit is None or np.abs(log["centers"][..., :2]).max() <= limit
    return work, bool(inside and dmin >= sim.L and not sim.unstable())
