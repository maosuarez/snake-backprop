"""Informe de la auditoría: cuenta problemas, aplica el filtro propuesto y renderiza muestras.

Uso:  MUJOCO_GL=egl uv run python -m eval.audit_report     (antes: eval.audit_sim)
Salida en eval/plots/audit/: resumen.png, raros.png, tipicos.png, muestras.csv, filtro.npz
"""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from common import load_config
from eval.audit_sim import OUT, audit
from sim.rollout import SnakeSim

L = 0.0675
# Umbrales del filtro propuesto
T_CONTACT, T_HEAD, T_WRAP = 0.01, 0.15, 0.1  # fracción del tiempo, m, rad
T_ERR, T_AIR, T_SDXY, T_SDTH = 0.15, 0.20, 0.05, 0.20  # rad, fracción, m, rad
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#666666", "#e7e7e7"


def load() -> dict:
    with np.load(OUT / "metrics.npz") as z:
        return {k: z[k] for k in z.files}


def spread(z: dict) -> tuple[np.ndarray, np.ndarray]:
    """Desviación de (dx, dy) y dθ entre el rollout original y sus repeticiones con ruido."""
    al = np.concatenate([z["Y"][:, None], z["reps"]], 1).astype(float)
    s = al.std(axis=1, ddof=1)
    return np.hypot(s[:, 0], s[:, 1]), s[:, 2]


def flags(z: dict) -> dict[str, np.ndarray]:
    """Problemas que descartan una muestra, en orden de prioridad."""
    sxy, sth = spread(z)
    return {
        "Simulación inestable": ~z["valid"].astype(bool),
        "Colisión: centros a < L": (z["dmin"] < L) | (z["dmin_warm"] < L),
        "Contacto propio > 1 % del tiempo": z["self_contact"] > T_CONTACT,
        "Giro o rumbo mal definido": (z["head_len"] < T_HEAD)
        | (np.abs(z["dth"] - z["dth_unwrapped"]) > T_WRAP),
        "Servo no sigue (RMS > 0.15 rad)": z["err_rms"] > T_ERR,
        "En el aire > 20 % del tiempo": z["air"] > T_AIR,
        "No repetible con ruido 5 %": ~((sxy <= T_SDXY) & (sth <= T_SDTH)),
    }


def bad_mask(z: dict) -> tuple[np.ndarray, np.ndarray]:
    """(está en el dataset actual, la descarta el filtro)."""
    ds = (z["M"][:, 3] < 0.5) & np.isfinite(z["Y"]).all(1)
    return ds, np.any(list(flags(z).values()), axis=0)


def choose(z: dict, ds: np.ndarray) -> tuple[list, list]:
    """Los más raros por criterio y los más cercanos a la mediana, sin repetir."""
    sxy, _ = spread(z)
    Y, used = z["Y"], set()
    mag = np.hypot(Y[:, 0], Y[:, 1])
    ang = np.arctan2(z["reps"][:, :, 1], z["reps"][:, :, 0])
    hd = np.where(mag > 0.1, 1 - np.abs(np.exp(1j * ang).mean(1)), 0)
    crit = [
        ("mayor |dx|", np.abs(Y[:, 0])),
        ("mayor |dy|", np.abs(Y[:, 1])),
        ("mayor |dθ|", np.abs(Y[:, 2])),
        ("mayor potencia", z["power"]),
        ("mayor costo de transporte", z["M"][:, 2]),
        ("peor seguimiento", z["err_rms"]),
        ("más tiempo en el aire", z["air"]),
        ("menos repetible", sxy),
        ("rumbo más cambiante", hd),
        ("más vueltas sobre su eje", np.abs(z["roll_net"])),
        ("más contacto propio", z["self_contact"]),
        ("más alto", z["ztop"]),
    ]
    weird = []
    for name, v in crit:
        i = next(int(i) for i in np.argsort(-np.where(ds, v, -np.inf)) if int(i) not in used)
        used.add(i), weird.append((name, i))
    F = np.stack([mag, np.abs(Y[:, 2]), z["power"], z["err_rms"], z["air"], z["ztop"]], 1)
    med = np.median(F[ds], 0)
    dist = (np.abs(F - med) / (np.percentile(F[ds], 75, 0) - np.percentile(F[ds], 25, 0))).sum(1)
    order = [int(i) for i in np.argsort(np.where(ds, dist, np.inf)) if int(i) not in used][:6]
    return weird, [("típica", i) for i in order]


def strips(sim, ren, picks, z, fl, path) -> list[dict]:
    view, rows = mujoco.MjData(sim.model), []
    fig, axs = plt.subplots(len(picks), 5, figsize=(15, 1.95 * len(picks)))
    sxy, sth = spread(z)
    for ax, (why, i) in zip(axs, picks, strict=True):
        s = audit(sim, z["X"][i], keep=True)["series"]
        qp, nw = s["qpos"], s["n_warm"]
        c = s["com"][nw:]
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [*(c[:, :2].min(0) + c[:, :2].max(0)) / 2, 0.05]
        cam.azimuth, cam.elevation = 90, -35
        cam.distance = 1.5 + 1.3 * float(np.ptp(c[:, :2], axis=0).max())
        for a, k in zip(ax[1:], np.linspace(nw, len(qp) - 1, 4).astype(int), strict=True):
            view.qpos[:] = qp[k]
            mujoco.mj_forward(sim.model, view)
            ren.update_scene(view, camera=cam)
            a.imshow(ren.render()), a.axis("off")
            a.set_title(f"t = {(k - nw) * 0.005:.1f} s", fontsize=8, color=INK)
        bad = [n for n, f in fl.items() if f[i]]
        y = z["Y"][i]
        txt = (
            f"#{i} · {why}\n{'DESCARTAR' if bad else 'CONSERVAR'}\n"
            f"dx {y[0] * 100:.0f}  dy {y[1] * 100:.0f} cm  dθ {np.degrees(y[2]):.0f}°\n"
            f"± {sxy[i] * 100:.1f} cm  ± {np.degrees(sth[i]):.0f}°\n"
            f"aire {z['air'][i]:.0%}  error {z['err_rms'][i]:.2f} rad\n" + "\n".join(bad)
        )
        ax[0].axis("off"), ax[0].text(0, 0.98, txt, va="top", fontsize=9, transform=ax[0].transAxes)
        rows.append(
            dict(
                idx=i,
                criterio=why,
                decision="descartar" if bad else "conservar",
                razon="; ".join(bad) or "pasa el filtro",
                dx=y[0],
                dy=y[1],
                dtheta=y[2],
                sd_xy=sxy[i],
                sd_dth=sth[i],
                err_rms=z["err_rms"][i],
                air=z["air"][i],
                dmin=z["dmin"][i],
                contacto=z["self_contact"][i],
                power=z["power"][i],
                ztop=z["ztop"][i],
                vueltas_ciclo=z["roll_net"][i] / (2 * np.pi),
            )  # fmt: skip
        )
    fig.tight_layout(), fig.savefig(path, dpi=75), plt.close(fig)
    return rows


def main() -> None:
    z = load()
    fl = flags(z)
    ds, bad = bad_mask(z)
    left = np.ones(len(bad), bool)
    print(f"{'problema':36}{'de 6000':>9}{'dataset':>9}{'solo 1.ª causa (6000)':>23}")
    for n, f in fl.items():
        print(f"{n:36}{f.sum():9d}{(f & ds).sum():9d}{(f & left).sum():23d}")
        left &= ~f
    flip = np.abs(z["roll_net"]) > np.pi / 2
    print(f"(aviso) rueda > 1/4 de vuelta/ciclo  {flip.sum():8d}{(flip & ds).sum():9d}")
    print(f"descartar {bad.sum()} de {len(bad)}; dataset {ds.sum()} -> {(ds & ~bad).sum()}")
    np.savez(OUT / "filtro.npz", keep=~bad, in_dataset=ds)
    Y, k = z["Y"], ds & ~bad
    mag = np.hypot(Y[:, 0], Y[:, 1])
    for t in (0.1, 0.2, 0.3):
        print(f"|dxy| > {t}: dataset {(mag[ds] > t).sum()} -> filtrado {(mag[k] > t).sum()}")
    for n, m in (("dataset", ds), ("filtrado", k)):
        al = np.concatenate([Y[m][:, None], z["reps"][m]], 1).astype(float)
        print(n, "R² máximo por ruido", (1 - al.var(1, ddof=1).mean(0) / Y[m].var(0)).round(3))

    sim = SnakeSim(load_config())
    weird, typical = choose(z, ds)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    names = list(fl)[::-1]
    v = [(fl[n] & ds).sum() for n in names]
    ax[0].barh(names, v, color=BLUE, height=0.6)
    for j, n in enumerate(v):
        ax[0].text(n + 8, j, str(n), va="center", color=INK)
    ax[0].set_title("Problemas en las 5180 del dataset (se solapan)")
    sxy, _ = spread(z)
    for m, c, lb in ((k, BLUE, "conservar"), (ds & bad, ORANGE, "descartar")):
        ax[1].scatter(mag[m] * 100, np.maximum(sxy[m] * 100, 0.01), s=5, c=c, alpha=0.5, label=lb)
    ax[1].axhline(T_SDXY * 100, color=INK, lw=1, ls="--")
    ax[1].set_yscale("log"), ax[1].legend(markerscale=3)
    ax[1].set_xlabel("desplazamiento, cm/ciclo"), ax[1].set_ylabel("variación con ruido, cm")
    ax[1].set_title("Cuánto cambia la etiqueta al repetir con ruido")
    for (_, i), c, lb in ((typical[0], BLUE, "típica"), (weird[5], ORANGE, "peor seguimiento")):
        s = audit(sim, z["X"][i], keep=True)["series"]
        e = np.abs(s["q"] - s["ref"])[s["n_warm"] :].max(1)
        ax[2].plot(np.arange(len(e)) * 0.005, np.degrees(e), color=c, label=f"{lb} (#{i})")
    ax[2].legend(), ax[2].set_xlabel("s"), ax[2].set_ylabel("grados")
    ax[2].set_title("Peor error articular: real vs. ordenado")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False), a.set_axisbelow(True)
        a.grid(color=GRID, axis="x" if a is ax[0] else "both")
    fig.tight_layout(), fig.savefig(OUT / "resumen.png", dpi=100), plt.close(fig)

    ren = mujoco.Renderer(sim.model, height=200, width=320)
    rows = strips(sim, ren, weird, z, fl, OUT / "raros.png")
    rows += strips(sim, ren, typical, z, fl, OUT / "tipicos.png")
    with open(OUT / "muestras.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)
    for r in rows:
        print(
            f"#{r['idx']:<5}{r['criterio']:27}{r['decision']:10} "
            f"dx {r['dx']:+.2f} dy {r['dy']:+.2f} dθ {r['dtheta']:+.2f} "
            f"±{r['sd_xy']:.3f} aire {r['air']:.2f} err {r['err_rms']:.2f} "
            f"vueltas {r['vueltas_ciclo']:+.1f} | {r['razon']}"
        )


if __name__ == "__main__":
    main()
