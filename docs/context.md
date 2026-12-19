# Contexto del proyecto: serpiente-backprop

## La hackathon
- BACKPROP Hackathon 2026, 19 de diciembre, ECCI Bogotá. Cierra a las 5:00 p. m.
- Regla clave: hay que **entrenar o hacer fine-tuning de un modelo de verdad**.
- Entregables: repositorio, **curvas de loss** y una **demo de 3 minutos**.

## La idea en una frase
Una red neuronal aprende qué desplazamiento produce cada conjunto de parámetros de marcha de una
serpiente modular simulada en MuJoCo; luego la **invertimos con backprop** para obtener los
parámetros que llevan a la serpiente a donde queremos.

La red **no descubre ecuaciones**: la ecuación de marcha está fija (la del paper) y la red predice
sus **parámetros**.

## El robot: Lola-OP (KM-RoBoTa)
- Robot serpiente modular de **N = 16 módulos** de 1 GDL, cada uno con un servo Dynamixel AX-12A
  (≈1.5 N·m, ≈6 rad/s).
- Cada módulo está **girado 90°** respecto al anterior: las articulaciones alternan eje horizontal
  (yaw) y vertical (pitch).
- Largo del módulo **L = 6.75 cm**.
- Nuestro modelo MuJoCo (`sim/snake.xml`) es una aproximación: cajas de 75 g, servos como
  actuadores de posición con fuerza limitada a 1.5 N·m. No es el CAD real.

## La ecuación de marcha (Melo & Paez, ec. 1)

```
θ(n,t) = O_o + A_o·sin(n/λ_o + ω_o·t)        n impar   (en nuestro modelo: yaw)
θ(n,t) = O_e + A_e·sin(n/λ_e + ω_e·t + δ)    n par     (en nuestro modelo: pitch)
```

- `n`: número de articulación (1..15). `O`: offset, `A`: amplitud, `λ`: longitud de onda
  (módulos por radián; 2πλ = módulos por onda completa), `ω`: frecuencia temporal, `δ`: desfase
  entre las dos ondas.
- Espacio completo **P = R⁹** = (O_o, O_e, A_o, A_e, λ_o, λ_e, ω_o, ω_e, δ).

### Reglas de factibilidad del paper (las aplicamos al muestrear y al invertir)
| Regla | Valor | Dónde vive en el código |
|---|---|---|
| Cota articular | \|O\| + \|A\| ≤ π/3 por paridad | `ParamRanges.project`, `joint_targets` |
| Aliasing espacial | \|1/λ\| ≤ π/3 rad/módulo (mínimo 6 módulos por onda) | rango de `inv_lam` |
| Velocidad del actuador | 0 < ω < 2π; el AX-12A no es repetible con ω ≥ 2π. En el paper ω = π (ciclo de 2 s) | rango de `omega` = [π/2, 3π/2] |
| Lissajous | ω_o = ω_e y λ_o = λ_e, con el mismo signo | por construcción: vector R⁷ |
| Quiralidad | λ negativo = quiralidad izquierda; ω negativo invierte la dirección | signo de `inv_lam` |
| Sin auto-colisión | distancia mínima entre centros de módulos no vecinos ≥ L | `self_collision` en `sim/rollout.py`, revisada en cada paso de física (también en el calentamiento); se descartan |
| Rolling plano | δ = π/2, O = 0, \|A\| ≤ 4π/N, λ = ∞ | se respeta vía la regla de colisión |

Nota sobre λ: el texto del paper lista λ = {π/3, π/6, 24/π, 8000/π} pero dice "6, 12, 48 y 16000
módulos por onda" y su Fig. 8 rotula λ = 3/π y 6/π. Con la ecuación (1) eso cuadra con
λ = {3/π, 6/π, 24/π, 8000/π}, es decir **1/λ ≤ π/3**. Por eso la red usa `inv_lam = 1/λ`
(λ = ∞ es simplemente 0).

### Vector de la red: R⁷
Con Lissajous queda `(off_o, off_e, amp_o, amp_e, inv_lam, omega, delta)`. Está definido en
`contracts/interfaces.py` (`GaitParams`) y su forma completa R⁹ en `GaitParams9`.

### Tipos de marcha según δ (paper)
- δ = π/2: **rolling** (lateral rolling si λ = ∞).
- δ ≠ π/2: ondas compuestas; **δ = π/4 da sidewinding**, el más repetible en el paper, sobre todo
  con amplitudes "shallow" (una amplitud mayor que la otra).
- A_e = 0 o A_o = 0: onda pura (por ejemplo, onda vertical = progresión lineal).

## Métricas
### Repetibilidad (Melo & Paez, ec. 4 y 5, basadas en ISO 9283)
```
RTx = (x̄ + 3σx) / x̄      x = avance en la dirección esperada
RDd = d̄ + 3σd             d = desvío lateral a esa dirección
Repetible si RTx ≤ 1.3 y RDd ≤ 1.3·d̄   (σ < 10 % del valor medido)
```
`eval/validate.py` reporta esa regla (`repetible`) y aparte otra con 1 cm de tolerancia en RDd
(`repetible_1cm`), porque con desvíos de milímetros la estricta falla por diferencias mínimas.

En simulación las repeticiones se hacen con ruido: fricción ±5 % por geometría, rumbo inicial
aleatorio y ruido en la pose inicial (`eval/validate.py`).

### Desempeño (Paez & Melo 2014, métricas para serpientes modulares)
El paper propone, entre otras: **rapidez traslacional** (v), **orientación del vector velocidad**
(maniobrabilidad) y **eficiencia energética**. En el dataset guardamos su versión simulada
(`GaitMetrics`):
- `speed`: distancia del centro de masa / tiempo medido (m/s).
- `heading`: dirección del desplazamiento en el marco de la serpiente (rad).
- `cot`: costo de transporte = trabajo mecánico de los servos / (m·g·distancia). Menor es mejor.
- `self_collision`: 1 si se violó la regla de colisión.

## El plan técnico
1. **Datos** (`data/generate.py`): muestreo uniforme dentro del espacio factible, rollout en
   MuJoCo (1 ciclo de calentamiento con rampa + 2 ciclos medidos), salida **por ciclo** en el marco
   de la serpiente: (dx, dy, dθ) + métricas. Medir en múltiplos exactos del periodo quita el ruido
   de "en qué fase quedó la onda".
   Se descartan las marchas con etiqueta poco fiable (`filter` en `config.yaml`): colisión o contacto
   propio, rumbo mal definido, servo que no sigue, mucho tiempo en el aire o no repetible con ruido.
2. **Modelo directo** (`model/forward_net.py`, `model/train.py`): MLP R⁷ → R³ (+ sin δ, cos δ como
   features porque δ es un ángulo). Huber loss en unidades estandarizadas, AdamW, OneCycle,
   early stopping. Guarda `eval/plots/loss.png`.
3. **Inversión** (`model/invert.py`): se congela la red y se hace descenso de gradiente sobre los
   parámetros, con 64 inicios en paralelo y proyección al espacio factible en cada paso.
4. **Validación** (`eval/validate.py`): los parámetros invertidos vuelven a MuJoCo; error real y
   RTx/RDd.
5. **Planeación por tramos** (`model/plan.py`): la red elige una marcha y N ciclos que llevan al
   punto, con backprop a través de la composición en SE(2) (si la marcha gira, los ciclos no se
   suman). MuJoCo simula cada propuesta completa desde una copia del estado vivo, descarta choques
   y salidas de la arena, exige que al terminar pueda enderezarse sin chocar, y con el error medido se corrige la puntería antes de moverse.
6. **Demo** (`demo/run_demo.py`, `demo/run_route.py`): lazo cerrado. Cada 25 cm
   (`segment_length` o `--segment`) mide dónde quedó la serpiente y vuelve a planear, para no
   acumular error; también si se desvía del plan más de `replan_deviation`. `demo/run_model.py` muestra lo que la red cree, sin MuJoCo ni verificación.

## Advertencias
- **Fricción**: MuJoCo usa fricción isotrópica. La ondulación lateral clásica necesita fricción
  anisotrópica (escamas/ruedas) y casi no avanza aquí. Lola-OP tampoco depende de eso: sidewinding,
  rolling y onda vertical funcionan con fricción isotrópica, y son lo que la red aprende.
- **Sim-to-real**: aire, holguras de los servos, tierra irregular y el CAD real cambian los números.
  Esto es un punto de partida de modelado, no un controlador listo para el robot.
- **Zonas caóticas**: con amplitudes grandes en ambas paridades y λ grande el resultado varía
  mucho con pequeñas perturbaciones (el paper lo ve igual: esas marchas no son repetibles). Ahí
  la red se equivoca más; la validación lo muestra con RTx/RDd.
- **Alcance por ciclo**: la mayoría de marchas mueve ≲ 0.3 m por ciclo; la demo pide a la red entre
  0.10 y 0.25 m por ciclo (`step_range`) para quedarse donde hay datos.

## Para la demo de 3 minutos (sugerencia)
1. 20 s: el problema (serpiente modular, ecuación de 7 parámetros, ¿cuáles uso para ir a (x, y)?).
2. 40 s: datos de MuJoCo + curva de loss + gráfica de paridad.
3. 60 s: inversión por backprop, en vivo con `model.invert --check`.
4. 60 s: video de `demo.run_demo` llegando al objetivo y tabla de RTx/RDd.

## Referencias
- K. Melo y L. Paez, "Experimental Determination of Control Parameter Intervals for Repeatable
  Gaits in Modular Snake Robots", IEEE (KM-RoBoTa). Ecuación (1), reglas de factibilidad, índices
  RTx y RDd.
- L. Paez y K. Melo, "A Preliminary Review on Metrics for Modular Snake Robots Locomotion",
  IEEE CYBER 2014, Hong Kong. Métricas de rapidez, vector velocidad y eficiencia energética.
