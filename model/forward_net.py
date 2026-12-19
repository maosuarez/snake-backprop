"""Modelo directo: parámetros de marcha (R^7) -> desplazamiento por ciclo (R^3).

La red trabaja con entradas en [0, 1] (normalizadas con ParamRanges) y salidas estandarizadas.
Esa normalización viaja dentro del checkpoint para no depender de nada externo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from contracts.interfaces import N_DISP, N_PARAMS, PARAM_NAMES, ParamRanges

DELTA = PARAM_NAMES.index("delta")


class ForwardNet(nn.Module):
    def __init__(self, hidden: list[int] = (128, 128, 128)):
        super().__init__()
        layers, d = [], N_PARAMS + 2  # + sin(δ), cos(δ): δ es un ángulo
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, N_DISP))
        self.mlp = nn.Sequential(*layers)
        # normalización (se llenan al entrenar y se guardan en el checkpoint)
        self.register_buffer("p_low", torch.zeros(N_PARAMS))
        self.register_buffer("p_high", torch.ones(N_PARAMS))
        self.register_buffer("y_mean", torch.zeros(N_DISP))
        self.register_buffer("y_std", torch.ones(N_DISP))
        self.hidden = list(hidden)

    # u: params normalizados en [0, 1]  ->  desplazamiento en unidades reales
    def forward_unit(self, u: torch.Tensor) -> torch.Tensor:
        delta = self.p_low[DELTA] + u[..., DELTA] * (self.p_high[DELTA] - self.p_low[DELTA])
        feats = torch.cat(
            [2.0 * u - 1.0, torch.sin(delta)[..., None], torch.cos(delta)[..., None]], -1
        )
        return self.mlp(feats) * self.y_std + self.y_mean

    # x: params reales -> desplazamiento real
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_unit((x - self.p_low) / (self.p_high - self.p_low))

    def set_normalization(self, ranges: ParamRanges, y: np.ndarray) -> None:
        self.p_low.copy_(torch.as_tensor(ranges.low))
        self.p_high.copy_(torch.as_tensor(ranges.high))
        self.y_mean.copy_(torch.as_tensor(y.mean(0)))
        self.y_std.copy_(torch.as_tensor(y.std(0) + 1e-6))

    @torch.no_grad()
    def predict(self, params: np.ndarray) -> np.ndarray:
        """Implementa contracts.ForwardModel: (N, 7) reales -> (N, 3)."""
        x = torch.as_tensor(np.atleast_2d(params), dtype=torch.float32)
        return self(x).numpy()

    def save(self, path: str | Path) -> None:
        torch.save({"state_dict": self.state_dict(), "hidden": self.hidden}, path)

    @classmethod
    def load(cls, path: str | Path) -> ForwardNet:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = cls(ck["hidden"])
        net.load_state_dict(ck["state_dict"])
        net.eval()
        return net
