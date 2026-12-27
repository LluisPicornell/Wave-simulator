# Luz en tres dimensiones

`wavesim/em/montecarlo3d.py`, y `luz_3d` en el lenguaje. Sigue fotones por las celdas de un `cuerpo_3d` o de un tramo
de extremidad. La física es la del [Monte Carlo en 2D](optica.md): paquetes con peso, absorción continua,
Henyey-Greenstein, Fresnel y ruleta rusa. Cambian tres cosas:

- **La malla también corta en y.** Un láser es un disco y una fibra es un punto, no líneas infinitas.
- **El aire y el agua se atraviesan.** La luz que sale de un dedo puede entrar en el de al lado.
- **La superficie es lisa para Fresnel.** La normal sale del contorno suavizado, no de la cara de la celda.

Las pruebas están en `tests/test_montecarlo3d.py`, `tests/test_cross_optica3d.py` y `tests/test_lang_luz3d.py`.

## Frente a soluciones conocidas

| Prueba | Referencia | Resultado |
|---|---|---|
| Losa de profundidad óptica 2, albedo 0.9, g = 0.75, sin salto de índice: R + T | 0.75835 (van de Hulst) | 0.7585 ± 0.0001 |
| Músculo de 5 cm a 800 nm, con y sin salto de índice: reflectancia | MCML | dentro del error (≤ 0.0005 más 4 σ) |
| El mismo músculo: fluencia en cada plano, hasta 1 cm | MCML | ≤ 2 % |
| Punto en un medio infinito, de 6 a 15 mm | difusión | ≤ 2 % |
| Bola con la fuente en el centro: luz que sale | 0.5958 (exacto) | 0.5956 |
| La misma bola con las caras de las celdas | 0.5958 | 0.479 |
| Haz que cruza una bola a medio radio: desvío | 18.2° (Snell) | 16.5° |
| Camino medio de la luz detectada frente a −d ln(señal)/dμa | la misma cantidad | ≤ 2 % |

La bola enseña por qué se suaviza la normal: con las caras de las celdas, un 20 % de la luz que debería salir se queda
rebotando dentro. El haz que cruza la bola enseña lo que falta: en una superficie poco inclinada los escalones no se
borran del todo, y se desvía un 9 % menos de lo que debe. La normal yerra 1.5° de media cuadrática en bolas de 8 a 40
celdas de radio.

## Frente a MCX, en un antebrazo

`benchmarks/cross_optica3d.py`. El volumen son 90 mm del antebrazo del cuerpo entero, con sus huesos, vasos, músculo,
grasa y piel, en celdas de 1 mm. A 800 nm entra un haz de 6 mm de diámetro. MCX (`pmcxcl` 0.8.1 en procesador, 8
millones de fotones) refleja en las caras de las celdas, así que en esta comparación wavesim también.

| Fracción de la luz | wavesim (n = 1) | MCX (n = 1) | wavesim (n = 1.4 y aire) | MCX (n = 1.4 y aire) |
|---|---|---|---|---|
| Absorbida en total | 0.4053 | 0.4054 | 0.5409 | 0.5407 |
| en la piel | 0.2697 | 0.2697 | 0.3640 | 0.3639 |
| en la grasa | 0.0052 | 0.0052 | 0.0069 | 0.0069 |
| en el músculo | 0.1239 | 0.1239 | 0.1612 | 0.1611 |
| en la sangre | 0.0065 | 0.0065 | 0.0089 | 0.0089 |

| Fluencia: diferencia media cuadrática con MCX | n = 1 | n = 1.4 y aire |
|---|---|---|
| en cada plano de profundidad | 0.3 % | 0.2 % |
| a lo largo del antebrazo, a 10 mm del plano de entrada | 1.5 % | 1.0 % |
| a lo ancho, a la misma profundidad | 1.9 % | 1.4 % |

Los perfiles se comparan donde pasan del 1 % de su máximo. Lo que queda es el ruido de los dos programas.

Para repetirla: `PYTHONPATH=$PWD python benchmarks/cross_optica3d.py`. Las referencias están guardadas. `--volume` y
`--regen-mcx` las vuelven a crear, y sólo eso necesita MCX.

## Rendimiento

En los tejidos del antebrazo, cada fotón cuesta 26 µs de procesador a 500 nm, 41 a 660 y 44 a 800. Con cuatro núcleos son
unos 90 000 fotones por segundo a 800 nm. Hace falta Numba; sin él, unas quinientas veces menos. No usa la tarjeta gráfica. El
resultado es el mismo con cualquier número de hilos: cada fotón lleva su propia secuencia de números al azar.

## Límites

- **Un índice y una g para todo.** Los tejidos comparten n = 1.4 y g = 0.9, así que no hay reflexión entre ellos, y el
  agua y el aire que rodean al cuerpo sólo se distinguen por el índice.
- **Propiedades ópticas.** Son valores de la literatura entre 450 y 1100 nm, con la dispersión que hay entre estudios:
  un factor de dos no es raro. El simulador reproduce la física, no la piel de una persona concreta.
- **El líquido cefalorraquídeo del atlas es una capa gruesa y casi transparente.** En la frente, la luz que llega a un
  detector a 30 mm hace por él un 43 % de su camino. En una cabeza real, la capa es más fina y la cruzan tabiques que
  dispersan.
- **Lo que llega al borde de lo simulado sale.** Con `margen` se agranda; por defecto son 40 mm alrededor de la lámpara
  y de los detectores.
- Sin fluorescencia, polarización ni interferencia.
