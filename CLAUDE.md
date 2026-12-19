# CLAUDE.md

Instrucciones para Claude Code en este repo. Contexto completo del proyecto: `docs/context.md`.

## Qué es
Red neuronal que predice los parámetros de la ecuación de marcha (Melo & Paez, ec. 1) de una
serpiente modular tipo Lola-OP (16 módulos) simulada en MuJoCo. Hackathon BACKPROP 2026: hay que
entrenar de verdad y entregar repo, curvas de loss y demo de 3 min. **El tiempo manda**: cambios
pequeños, que corran, y verificados.

## Cómo correr (siempre con uv, Python 3.11)
```bash
uv sync                                   # instala todo
uv run python -m sim.rollout              # prueba rápida de la simulación
uv run python -m data.generate            # dataset (≈20 min con 6 procesos)
uv run python -m model.train              # entrena y guarda eval/plots/loss.png
uv run python -m model.invert --dx 0 --dy 0.25 --check
uv run python -m eval.validate            # error real + RTx/RDd
uv run python -m demo.run_demo --x 1.0 --y 0.8
uv run python -m demo.run_route mesa puerta silla   # recalcula cada 25 cm (--segment)
uv run python -m demo.run_model mesa puerta silla   # sin MuJoCo: lo que la red cree
uv run python -m viz.explorer             # dataset + simulación en el navegador
uv run python -m viz.viewer --sample 100  # visor 3D de MuJoCo
uv run pytest -q                          # tests
uv run ruff check .
```
- Corre los scripts **como módulos** (`python -m carpeta.archivo`) desde la raíz; los imports son
  absolutos desde la raíz (`from contracts.interfaces import ...`).
- En Linux sin pantalla (WSL, servidor) el video necesita `MUJOCO_GL=egl`.
- Agrega dependencias con `uv add paquete` (nunca pip). Dev: `uv add --dev paquete`.

## Estructura
- `config.yaml`: única fuente de rangos, tiempos e hiperparámetros. No pongas números mágicos en el
  código; léelos de aquí.
- `contracts/interfaces.py`: **los contratos**. `GaitParams` (R⁷ de la red), `GaitParams9` (R⁹ del
  paper), `Displacement` (dx, dy, dθ por ciclo), `GaitMetrics`, `ParamRanges` (muestreo, proyección
  y factibilidad), y los `Protocol` `Simulator`, `ForwardModel`, `Inverter`.
- `sim/`: `snake.xml` (MJCF), `gait.py` (ecuación 1), `rollout.py` (`SnakeSim`).
- `data/generate.py` → `data/raw/*.npz` (todo) y `data/dataset.npz` (X, Y, M, Q; solo lo que
  pasa el bloque `filter` de `config.yaml`).
- `model/`: `forward_net.py` (MLP), `train.py`, `invert.py` (`BackpropInverter`), `plan.py`
  (`SegmentPlanner`: una marcha y N ciclos por tramo; no importa MuJoCo).
- `viz/`: `explorer.py` (servidor local + `explorer.html`) y `viewer.py` (visor 3D). Solo leen datos.
- `eval/audit_*.py`: auditoría del primer dataset (6000 marchas, en `data/raw/v1/`), origen del filtro.
- `eval/validate.py` → `eval/plots/`. `demo/run_demo.py` y `demo/run_route.py` → `demo/videos/`.
- `sim/arenas/`: arenas que incluyen `snake.xml`; los lugares con nombre van en el `.yaml`.

## Convenciones
- Comentarios y mensajes en español, cortos. Código y nombres en inglés.
- Tipos en las firmas públicas. Toda pieza nueva respeta `contracts/interfaces.py`.
- Todo lo que salga de la simulación es **por ciclo** y en el **marco de la serpiente** (x = hacia
  la cabeza, y = izquierda).
- Ruff con línea de 100.
- Datos y videos no se versionan. Sí el checkpoint final (`forward.pt`) y las gráficas de loss y
  validación (ver `.gitignore`).

## Qué no cambiar sin avisar a Mao
- El orden de `PARAM_NAMES` / `DISP_NAMES` (rompe datasets y checkpoints viejos).
- Las reglas de factibilidad del paper (`|O|+|A| ≤ π/3`, `|1/λ| ≤ π/3`, `ω < 2π`, Lissajous,
  colisión ≥ L). Si algo no cabe, se discute, no se relaja en silencio.
- El protocolo del rollout (1 ciclo de calentamiento + ciclos medidos, salida por ciclo).
- Si cambias `sim/snake.xml`, `config.yaml` o el protocolo, **regenera el dataset y reentrena**:
  el checkpoint viejo deja de servir.

## Antes de dar algo por hecho
- `uv run pytest -q` pasa.
- Si tocaste sim/ o model/: corre `eval.validate` y reporta el error medio y cuántas marchas son
  repetibles.
