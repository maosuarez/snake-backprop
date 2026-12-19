"""Contratos del proyecto: tipos y firmas que todas las piezas respetan.

Ecuación (1) de Melo & Paez, n = número de articulación (1..N-1):
    θ(n,t) = O_o + A_o·sin(n/λ_o + ω_o·t)        n impar
    θ(n,t) = O_e + A_e·sin(n/λ_e + ω_e·t + δ)    n par
P = R^9. Con el criterio de Lissajous (ω_o = ω_e, λ_o = λ_e) queda R^7 = GaitParams,
que es el vector que usa la red. GaitParams9 es la forma completa que usa la marcha.

Flujo: GaitParams -> Simulator.rollout -> RolloutResult(disp por ciclo + métricas)
       ForwardModel: R^7 -> R^3 (dx, dy, dθ por ciclo)     Inverter: Displacement -> GaitParams
Si cambias algo aquí, cambia también tests/test_contracts.py.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass
from typing import Protocol

import numpy as np

PI_3 = np.pi / 3  # cota de seguridad |θ| <= π/3 del paper

# Orden canónico del vector R^7. El dataset, la red y config.yaml lo usan.
PARAM_NAMES: tuple[str, ...] = ("off_o", "off_e", "amp_o", "amp_e", "inv_lam", "omega", "delta")
DISP_NAMES: tuple[str, ...] = ("dx", "dy", "dtheta")  # salida de la red, por ciclo
METRIC_NAMES: tuple[str, ...] = ("speed", "heading", "cot", "self_collision")
QUALITY_NAMES: tuple[str, ...] = (
    "min_dist", "self_contact", "air", "track_rms", "head_len", "turn_gap"
)  # fmt: skip
N_PARAMS = len(PARAM_NAMES)  # 7
N_DISP = len(DISP_NAMES)  # 3


@dataclass(frozen=True)
class GaitParams9:
    """Forma completa R^9 de la ecuación (1)."""

    off_o: float
    off_e: float
    amp_o: float
    amp_e: float
    lam_o: float  # λ en "módulos/rad"; usa np.inf para onda plana
    lam_e: float
    omega_o: float
    omega_e: float
    delta: float


@dataclass(frozen=True)
class GaitParams:
    """Vector R^7 de la red (Lissajous). Usamos 1/λ para que λ = ∞ sea 0."""

    off_o: float  # rad
    off_e: float  # rad
    amp_o: float  # rad
    amp_e: float  # rad
    inv_lam: float  # rad/módulo (= 1/λ)
    omega: float  # rad/s
    delta: float  # rad

    def to_array(self) -> np.ndarray:
        return np.asarray(astuple(self), dtype=np.float32)

    @classmethod
    def from_array(cls, x: np.ndarray) -> GaitParams:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        assert x.shape[0] == N_PARAMS, f"se esperaban {N_PARAMS} valores, llegaron {x.shape[0]}"
        return cls(*map(float, x))

    def to_full(self) -> GaitParams9:
        lam = np.inf if self.inv_lam == 0 else 1.0 / self.inv_lam
        return GaitParams9(
            self.off_o,
            self.off_e,
            self.amp_o,
            self.amp_e,
            lam,
            lam,
            self.omega,
            self.omega,
            self.delta,
        )

    @property
    def period(self) -> float:
        return 2 * np.pi / abs(self.omega)


@dataclass(frozen=True)
class Displacement:
    """Desplazamiento POR CICLO en el marco de la serpiente al inicio de la medición.

    x = rumbo de la serpiente (cola -> cabeza), y = a su izquierda.
    """

    dx: float  # m/ciclo
    dy: float  # m/ciclo
    dtheta: float  # rad/ciclo

    def to_array(self) -> np.ndarray:
        return np.asarray(astuple(self), dtype=np.float32)

    @classmethod
    def from_array(cls, x: np.ndarray) -> Displacement:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        assert x.shape[0] == N_DISP
        return cls(*map(float, x))


@dataclass(frozen=True)
class GaitMetrics:
    """Métricas de Paez & Melo (2014), versión simulada."""

    speed: float  # m/s, rapidez traslacional del centro de masa
    heading: float  # rad, orientación del vector velocidad en el marco de la serpiente
    cot: float  # costo de transporte = trabajo mecánico / (m·g·distancia)
    self_collision: float  # 1.0 si dos módulos no vecinos quedaron a menos de L en algún paso


@dataclass(frozen=True)
class GaitQuality:
    """Señales de que la etiqueta no es fiable. Los umbrales están en config.yaml (filter)."""

    min_dist: float  # m, menor distancia entre módulos no vecinos (incluye el calentamiento)
    self_contact: float  # fracción del tiempo medido tocándose a sí misma
    air: float  # fracción del tiempo medido sin tocar el suelo
    track_rms: float  # rad, error RMS entre ángulo real y ordenado
    head_len: float  # m, largo del vector cola->cabeza; si es casi 0 el rumbo no está definido
    turn_gap: float  # rad/ciclo, diferencia entre el giro continuo y el reportado en [-π, π]


@dataclass
class RolloutResult:
    disp: Displacement
    metrics: GaitMetrics
    com_xy: np.ndarray | None = None  # (T, 2) trayectoria del centro de masa
    frames: list[np.ndarray] | None = None  # imágenes RGB si se pidió video
    quality: GaitQuality | None = None
    valid: bool = True  # False si MuJoCo se volvió inestable (entonces disp es NaN)


@dataclass(frozen=True)
class ParamRanges:
    """Rangos [min, max] por parámetro + regla de factibilidad |O| + |A| <= π/3."""

    low: np.ndarray  # (7,)
    high: np.ndarray  # (7,)

    @classmethod
    def from_config(cls, cfg: dict) -> ParamRanges:
        p = cfg["params"]
        low = np.array([p[n][0] for n in PARAM_NAMES], dtype=np.float32)
        high = np.array([p[n][1] for n in PARAM_NAMES], dtype=np.float32)
        return cls(low, high)

    def sample(self, rng: np.random.Generator, n: int, offset_frac: float = 0.5) -> np.ndarray:
        """Muestreo uniforme dentro del espacio factible: (n, 7)."""
        x = rng.uniform(self.low, self.high, size=(n, N_PARAMS)).astype(np.float32)
        # offsets: solo una fracción gira; el resto va recto (O = 0)
        room_o, room_e = PI_3 - x[:, 2], PI_3 - x[:, 3]
        x[:, 0] = rng.uniform(-1, 1, n) * room_o
        x[:, 1] = rng.uniform(-1, 1, n) * room_e * 0.3  # offset vertical pequeño
        mask = rng.random(n) > offset_frac
        x[mask, 0] = 0.0
        x[mask, 1] = 0.0
        return self.project(x)

    def project(self, x: np.ndarray) -> np.ndarray:
        """Lleva cualquier vector al espacio factible (rangos + |O| + |A| <= π/3)."""
        x = np.clip(np.asarray(x, dtype=np.float32), self.low, self.high)
        for o, a in ((0, 2), (1, 3)):
            room = np.maximum(PI_3 - x[..., a], 0.0)
            x[..., o] = np.clip(x[..., o], -room, room)
        return x

    def is_feasible(self, x: np.ndarray, tol: float = 1e-5) -> np.ndarray:
        x = np.atleast_2d(x)
        ok = np.all((x >= self.low - tol) & (x <= self.high + tol), axis=1)
        ok &= np.abs(x[:, 0]) + np.abs(x[:, 2]) <= PI_3 + tol
        ok &= np.abs(x[:, 1]) + np.abs(x[:, 3]) <= PI_3 + tol
        return ok


# ---- Firmas de cada pieza ----------------------------------------------------


class Simulator(Protocol):
    """sim/rollout.py"""

    def rollout(
        self,
        params: GaitParams,
        *,
        seed: int | None = None,
        noise: float = 0.0,
        record: bool = False,
    ) -> RolloutResult: ...


class ForwardModel(Protocol):
    """model/forward_net.py: params reales (N, 7) -> desplazamiento por ciclo (N, 3)."""

    def predict(self, params: np.ndarray) -> np.ndarray: ...


class Inverter(Protocol):
    """model/invert.py: desplazamiento deseado por ciclo -> mejores parámetros factibles."""

    def invert(self, target: Displacement) -> tuple[GaitParams, Displacement]:
        """Devuelve (parámetros, desplazamiento que la red predice para ellos)."""
        ...
