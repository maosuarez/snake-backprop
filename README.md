# snake-backprop

Red neuronal que aprende cómo se mueve una serpiente modular tipo **Lola-OP** (16 módulos,
simulada en **MuJoCo**) y, invirtiéndola con **backprop**, calcula los parámetros de la ecuación de
marcha de Melo & Paez para llegar a un punto. Proyecto para la BACKPROP Hackathon 2026.

```
θ(n,t) = O_o + A_o·sin(n/λ + ω·t)        n impar (yaw)
θ(n,t) = O_e + A_e·sin(n/λ + ω·t + δ)    n par   (pitch)
red: (O_o, O_e, A_o, A_e, 1/λ, ω, δ) ∈ R⁷  ->  (dx, dy, dθ) por ciclo
```

## Arranque (3 comandos)
```bash
uv sync
uv run python -m data.generate     # ≈20 min con 6 procesos, 20000 marchas
uv run python -m model.train       # ≈2 min en CPU, curvas en eval/plots/loss.png
```

## Después
```bash
uv run python -m model.invert --dx 0 --dy 0.25 --check   # parámetros para moverse 25 cm/ciclo a la izquierda
uv run python -m eval.validate                           # error real en MuJoCo + repetibilidad RTx/RDd
uv run python -m demo.run_demo --x 1.0 --y 0.8           # "ve a (x, y)" con video
uv run python -m demo.run_route "ve a la mesa y luego a la puerta"   # recorrido con puntaje en la arena
uv run python -m demo.run_route mesa silla --segment 1 # recalcula cada 1 m en vez de cada 25 cm (0 = una sola vez)
uv run python -m demo.run_model mesa puerta silla        # sin MuJoCo: solo lo que la red cree que pasará
uv run python -m viz.explorer                            # explora el dataset y simula marchas en el navegador
uv run python -m viz.viewer --sample 100                 # una muestra en el visor 3D de MuJoCo
uv run python -m web.export                              # actualiza web/data.js; la página es web/index.html
uv run pytest -q
```
En Linux/WSL sin pantalla, antepón `MUJOCO_GL=egl` a la demo para el video.
Más datos = mejor red: `uv run python -m data.generate --seed 1` suma lotes al dataset.

## Estructura
```
config.yaml          rangos de los 7 parámetros, tiempos, hiperparámetros
contracts/           firmas y tipos que todas las piezas respetan
sim/                 snake.xml (MJCF), gait.py (ecuación 1), rollout.py (simulación + métricas),
                     arenas/ (sala.xml y sus lugares en sala.yaml)
data/                generate.py -> raw/*.npz (todo) y dataset.npz (lo que pasa el filtro)
model/               forward_net.py, train.py, invert.py, plan.py (tramos de N ciclos), checkpoints/
eval/                validate.py -> plots/ (loss, paridad, validación)
demo/                run_demo.py (ve a x, y), run_route.py (lugares con nombre),
                     run_model.py (sin física) -> videos/
viz/                 explorer.py (dataset + simulación en el navegador), viewer.py (visor 3D)
web/                 index.html: presentación que explica la red, se pasa con las flechas (corre los pesos en el navegador)
docs/context.md      contexto, papers, reglas de factibilidad
```

## torch solo CPU
`torch` viene del índice `pytorch-cpu` configurado en `pyproject.toml` (~200 MB). Para usar CUDA,
quita los bloques `tool.uv.sources` y `tool.uv.index` y corre `uv lock && uv sync`.

## Referencias
- Melo & Paez, *Experimental Determination of Control Parameter Intervals for Repeatable Gaits in
  Modular Snake Robots*.
- Paez & Melo, *A Preliminary Review on Metrics for Modular Snake Robots Locomotion*, IEEE CYBER 2014.
