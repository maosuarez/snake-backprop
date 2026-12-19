"""Ecuación (1) de Melo & Paez: control sinusoidal por paridad de articulación.

    θ(n,t) = O_o + A_o·sin(n/λ_o + ω_o·t)        n impar  -> eje yaw (horizontal)
    θ(n,t) = O_e + A_e·sin(n/λ_e + ω_e·t + δ)    n par    -> eje pitch (vertical)

n = 1..N-1 (articulación entre el módulo n-1 y el n; n = 0 es la cabeza).
r(t) es una rampa 0→1 para arrancar desde la pose recta sin tirones.
"""

from __future__ import annotations

import numpy as np

from contracts.interfaces import PI_3, GaitParams, GaitParams9


def joint_index(n_joints: int) -> np.ndarray:
    """Número n de cada articulación (1..N-1)."""
    return np.arange(1, n_joints + 1)


def is_odd(n_joints: int) -> np.ndarray:
    """True si la articulación es impar (yaw)."""
    return joint_index(n_joints) % 2 == 1


def _inv(lam: float) -> float:
    return 0.0 if np.isinf(lam) else 1.0 / lam


def joint_targets(
    p: GaitParams | GaitParams9, t: float, n_joints: int, ramp: float = 0.0
) -> np.ndarray:
    """Ángulos objetivo (rad) de cada articulación en el instante t."""
    if isinstance(p, GaitParams):
        p = p.to_full()
    n = joint_index(n_joints)
    r = min(1.0, t / ramp) if ramp > 0 else 1.0
    odd = p.off_o + r * p.amp_o * np.sin(n * _inv(p.lam_o) + p.omega_o * t)
    even = p.off_e + r * p.amp_e * np.sin(n * _inv(p.lam_e) + p.omega_e * t + p.delta)
    # el offset también entra con la rampa para no dar un salto en t = 0
    q = np.where(n % 2 == 1, odd, even)
    if ramp > 0 and t < ramp:
        q = q - (1 - r) * np.where(n % 2 == 1, p.off_o, p.off_e)
    return np.clip(q, -PI_3, PI_3)  # cota de seguridad del paper
