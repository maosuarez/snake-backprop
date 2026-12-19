"""Simulación: GaitParams -> MuJoCo -> desplazamiento por ciclo + métricas.

Protocolo de un rollout (igual en datos, validación y demo):
  1. pose recta, `warmup_cycles` ciclos con rampa (no se miden)
  2. `measure_cycles` ciclos medidos; todo se reporta POR CICLO en el marco de la serpiente
     al inicio de la medición. Medir en múltiplos exactos del periodo evita el ruido de
     "dónde quedó la onda".
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from contracts.interfaces import (
    Displacement,
    GaitMetrics,
    GaitParams,
    GaitQuality,
    RolloutResult,
)
from sim.gait import joint_targets

# Con cualquiera de estos avisos MuJoCo reinicia el estado: el resultado sería finito pero falso.
UNSTABLE = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
)
XML_PATH = Path(__file__).resolve().parent / "snake.xml"


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def to_frame(dw: np.ndarray, theta: float) -> np.ndarray:
    """Vector del mundo -> marco con x en el rumbo theta."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c * dw[0] + s * dw[1], -s * dw[0] + c * dw[1]])


class SnakeSim:
    """Implementa contracts.Simulator. Un objeto por proceso (MjData no se comparte)."""

    def __init__(self, cfg: dict, xml_path: str | Path = XML_PATH):
        s = cfg["sim"]
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model.opt.timestep = s["timestep"]
        self.data = mujoco.MjData(self.model)
        self.L = s["module_length"]
        self.warmup_cycles = s["warmup_cycles"]
        self.measure_cycles = s["measure_cycles"]
        self.n_joints = self.model.nu
        self.geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"g{i}")
            for i in range(self.n_joints + 1)
        ]
        self.floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._pairs = np.triu_indices(self.n_joints + 1, k=2)  # módulos no vecinos
        self.base_friction = self.model.geom_friction.copy()
        self.mass = float(self.model.body_mass.sum())
        self._renderer = None
        self._t0 = 0.0
        self._params: GaitParams | None = None
        self._q0 = np.zeros(self.n_joints)  # referencia al cambiar de marcha

    # ---- estado -------------------------------------------------------------
    def reset(self, seed: int | None = None, noise: float = 0.0) -> None:
        """Pose recta. Con noise > 0: fricción ±noise, rumbo y articulaciones con ruido."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        m.geom_friction[:] = self.base_friction
        if noise > 0:
            rng = np.random.default_rng(seed)
            m.geom_friction[:, 0] *= rng.uniform(1 - noise, 1 + noise, m.ngeom)
            yaw = rng.uniform(-np.pi, np.pi)
            d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            d.qpos[7:] = rng.normal(0, noise, self.n_joints)
        mujoco.mj_forward(m, d)
        self._t0 = 0.0
        self._params = None
        self._q0 = np.zeros(self.n_joints)

    def get_state(self) -> tuple:
        """Copia del estado completo: física (con warmstart) y reloj de la onda."""
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        s = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, s, spec)
        return s, self._t0, self._params, self._q0.copy()

    def set_state(self, state: tuple) -> None:
        """Restaura un estado de get_state (puede venir de otra SnakeSim con la misma serpiente)."""
        s, self._t0, self._params, q0 = state
        self._q0 = q0.copy()
        mujoco.mj_resetData(self.model, self.data)  # también limpia los avisos de inestabilidad
        mujoco.mj_setState(self.model, self.data, s, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_kinematics(self.model, self.data)  # posiciones al día sin tocar el warmstart

    def centers(self) -> np.ndarray:
        return self.data.geom_xpos[self.geom_ids]

    def pose(self) -> tuple[np.ndarray, float]:
        """(centro de masa xy, rumbo). Rumbo = dirección mitad cola -> mitad cabeza."""
        c = self.centers()
        h = len(c) // 2
        v = c[:h, :2].mean(axis=0) - c[h:, :2].mean(axis=0)
        return c[:, :2].mean(axis=0).copy(), float(np.arctan2(v[1], v[0]))

    def min_nonadjacent_distance(self, centers: np.ndarray | None = None) -> float:
        """Menor distancia entre módulos no vecinos; centers puede ser (pasos, módulos, 3)."""
        c = self.centers() if centers is None else centers
        i, j = self._pairs
        return float(np.sqrt(((c[..., i, :] - c[..., j, :]) ** 2).sum(-1).min()))

    def unstable(self) -> bool:
        """True si hubo una inestabilidad numérica desde el último reset."""
        return any(self.data.warning[int(w)].number > 0 for w in UNSTABLE)

    # ---- simulación ---------------------------------------------------------
    def step_gait(
        self,
        params: GaitParams,
        duration: float,
        *,
        ramp: float = 0.0,
        record: bool = False,
        fps: int = 30,
        camera: str = "top",
        frames: list | None = None,
        traj: list | None = None,
        log: dict | None = None,
    ) -> tuple[float, float]:
        """Avanza `duration` s con la marcha. Devuelve (trabajo mecánico J, distancia mínima).

        La distancia mínima se revisa en cada paso de física. Si se pasa `log`, se llena con
        las series que necesita GaitQuality.
        Al cambiar de marcha, `ramp` mezcla desde la última referencia hasta la marcha nueva;
        desde la pose recta es la rampa 0→1 con la que se generó el dataset.
        """
        m, d = self.model, self.data
        if self._params != params:  # al cambiar de marcha reiniciamos el reloj de la onda
            self._t0 = d.time
            self._params = params
            self._q0 = d.ctrl.copy()
        n_steps = int(round(duration / m.opt.timestep))
        every = max(1, int(round(1.0 / (fps * m.opt.timestep))))
        work = 0.0
        centers = np.empty((n_steps, self.n_joints + 1, 3))
        err2, air, touch = np.zeros(n_steps), np.ones(n_steps, bool), np.zeros(n_steps, bool)
        for k in range(n_steps):
            t = d.time - self._t0
            d.ctrl[:] = joint_targets(params, t, self.n_joints, ramp)
            if t < ramp:
                d.ctrl[:] += (1 - t / ramp) * self._q0
            if log is not None:
                err2[k] = ((d.qpos[7:] - d.ctrl) ** 2).mean()
            mujoco.mj_step(m, d)
            centers[k] = self.centers()
            if log is not None and d.ncon:
                g = d.contact.geom
                floor = (g[:, 0] == self.floor_id) | (g[:, 1] == self.floor_id)
                air[k], touch[k] = not floor.any(), not floor.all()
            work += float(np.abs(d.actuator_force * d.qvel[6:]).sum()) * m.opt.timestep
            if k % 20 == 0 and traj is not None:
                traj.append(self.pose()[0])
            if record and frames is not None and k % every == 0:
                frames.append(self.render(camera))
        if log is not None:
            log.update(centers=centers, err2=err2, air=air, touch=touch)
        return work, self.min_nonadjacent_distance(centers)

    def _quality(self, log: dict, dmin: float, dtheta: float) -> GaitQuality:
        c, h = log["centers"][..., :2], (self.n_joints + 1) // 2
        v = c[:, :h].mean(1) - c[:, h:].mean(1)  # mismo vector de rumbo que pose()
        head, length = np.unwrap(np.arctan2(v[:, 1], v[:, 0])), np.hypot(v[:, 0], v[:, 1])
        return GaitQuality(
            min_dist=dmin,
            self_contact=float(log["touch"].mean()),
            air=float(log["air"].mean()),
            track_rms=float(np.sqrt(log["err2"].mean())),
            head_len=float(min(length[0], length[-1])),
            turn_gap=float(abs((head[-1] - head[0]) / self.measure_cycles - dtheta)),
        )

    def rollout(
        self,
        params: GaitParams,
        *,
        seed: int | None = None,
        noise: float = 0.0,
        record: bool = False,
        camera: str = "top",
    ) -> RolloutResult:
        self.reset(seed, noise)
        T = params.period
        frames: list = []
        traj: list = []
        _, dmin_warm = self.step_gait(
            params,
            self.warmup_cycles * T,
            ramp=self.warmup_cycles * T,
            record=record,
            camera=camera,
            frames=frames,
        )
        com0, th0 = self.pose()
        log: dict = {}
        work, dmin = self.step_gait(
            params,
            self.measure_cycles * T,
            record=record,
            camera=camera,
            frames=frames,
            traj=traj,
            log=log,
        )
        dmin = min(dmin, dmin_warm)  # el calentamiento también cuenta
        com1, th1 = self.pose()
        k = self.measure_cycles
        d_local = to_frame(com1 - com0, th0) / k
        dist = float(np.linalg.norm(com1 - com0))
        disp = Displacement(
            dx=float(d_local[0]), dy=float(d_local[1]), dtheta=wrap_angle(th1 - th0) / k
        )
        quality = self._quality(log, dmin, disp.dtheta)
        valid = not self.unstable()
        if not valid:
            disp = Displacement(np.nan, np.nan, np.nan)
        metrics = GaitMetrics(
            speed=dist / (k * T),
            heading=float(np.arctan2(d_local[1], d_local[0])),
            cot=work / (self.mass * 9.81 * max(dist, 1e-3)),
            self_collision=float(dmin < self.L),
        )
        return RolloutResult(
            disp=disp,
            metrics=metrics,
            com_xy=np.array(traj),
            frames=frames if record else None,
            quality=quality,
            valid=valid,
        )

    def render(self, camera: str = "top") -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=540, width=960)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()


if __name__ == "__main__":
    # Prueba rápida: sidewinding (δ = π/4) y rolling (δ = π/2) del paper deben mover la serpiente.
    from common import load_config

    sim = SnakeSim(load_config())
    gaits = {
        "sidewinding δ=π/4": GaitParams(0, 0, np.pi / 6, np.pi / 18, np.pi / 6, np.pi, np.pi / 4),
        "rolling δ=π/2": GaitParams(0, 0, np.pi / 18, np.pi / 18, 0.0, np.pi, np.pi / 2),
        "onda vertical": GaitParams(0, 0, 0.0, np.pi / 6, np.pi / 6, np.pi, 0.0),
    }
    for name, p in gaits.items():
        r = sim.rollout(p)
        print(f"{name:20s} -> {r.disp}  |  {r.metrics}")
