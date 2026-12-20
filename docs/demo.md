# Guion de la demo (3 minutos)

## Antes de subir
1. Abre `demo/presentacion.html` en el navegador y pulsa F. No necesita internet.
2. Deja una terminal en la raíz del repo, con letra grande, y corre una vez el comando del minuto 1:10
   para que todo quede en caché.
3. Comprueba que el video de la diapositiva 4 se reproduce.

Los videos no se versionan. En otro computador se regeneran así (unos 2 min y medio):
```bash
MUJOCO_GL=egl uv run python -m demo.run_route mesa puerta silla
ffmpeg -y -i demo/videos/recorrido.mp4 -vf "setpts=PTS/3,drawtext=text='Velocidad x3':x=w-tw-16:y=14:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8" -r 30 -pix_fmt yuv420p demo/videos/recorrido_x3.mp4
```

## Guion
| Tiempo | Pantalla | Qué decir |
|---|---|---|
| 0:00 – 0:25 | 1 | «Esta serpiente tiene 16 módulos y no tiene ruedas. Se mueve con una ecuación de 7 parámetros. El problema: ninguno dice "ve a la mesa". ¿Cuáles uso?» |
| 0:25 – 1:10 | 2 | «Simulamos 20 000 marchas en MuJoCo y nos quedamos con las 13 570 fiables. Con eso entrenamos desde cero una red que predice cuánto se mueve por ciclo. Esta es la loss: la validación se estabiliza y guardamos la época 95, antes de que sobreajuste.» |
| 1:10 – 1:50 | 3 y terminal | «Ahora la usamos al revés: pesos congelados, y backprop cambia la entrada. Le pido 25 cm a la izquierda.» Corre el comando (unos 3 s) y compara `objetivo` con `MuJoCo`. |
| 1:50 – 2:35 | 4 | «Con eso recorre la sala. Cada 25 cm mide dónde quedó y vuelve a planear; la red propone y MuJoCo verifica antes de moverse.» El video dura 36 s. |
| 2:35 – 3:00 | 5 | «Llegó a los tres lugares. Por ciclo, el error medio es de 2.3 cm en 40 objetivos. Todo es simulación; lo siguiente es el robot real.» |

Comando en vivo:
```bash
uv run python -m model.invert --dx 0 --dy 0.25 --check
```
Si falla o tarda, sigue: el resultado ya está en la diapositiva 3.
En otro computador los decimales pueden cambiar un poco (dependen del número de hilos).

## Preguntas probables
- **¿Por qué no buscar directo en MuJoCo?** Se puede, pero cada prueba es una simulación. La red es
  derivable: prueba 64 inicios a la vez siguiendo el gradiente y MuJoCo solo verifica unos pocos.
- **¿La red aprendió la ecuación?** No. La ecuación está fija; la red aprende qué movimiento produce.
- **¿Está sobreajustada?** Al final del entrenamiento sí, por eso se usa la época 95. En validación
  R² es 0.72 (dx), 0.89 (dy) y 0.71 (giro).
- **Si la red se equivoca, ¿cómo llega?** Por la verificación en MuJoCo y por recalcular cada 25 cm.
  `demo/videos/modelo.mp4` muestra lo que cree la red sola, sin física.
- **¿Es repetible?** 28 de 40 marchas con 1 cm de tolerancia lateral; 2 de 40 con la regla estricta
  del paper.
- **¿Esquiva obstáculos?** No. Las rutas entre lugares tienen que estar despejadas.
- **¿Funcionaría en el robot real?** No lo hemos probado. El modelo es aproximado (cajas de 75 g,
  fricción simple).
