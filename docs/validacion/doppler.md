# Doppler de la ecografía

`wavesim/ultrasound/doppler.py`, y `flujo` en la `ecografia` del lenguaje. La sangre de los vasos corre mientras se toma
la imagen, y de cómo cambia la fase del eco entre una emisión y la siguiente sale su velocidad, igual que en un ecógrafo.

- **Lo que se mueve.** El moteado de la sangre son los glóbulos rojos (`SCATTER_STRENGTH["blood"]`, unos 22 dB por
  debajo del músculo y creciendo como f⁴). Entre emisión y emisión ese moteado se corre lo que avanza la sangre,
  `velocidad / prf`, y el resto del cuerpo se queda quieto. El desplazamiento se hace por fase en el espacio de Fourier,
  que es exacto hasta fracciones de celda y no suaviza el moteado como lo haría una interpolación.
- **Perfil.** Con `tapon` toda la sección va a la misma velocidad; con `poiseuille` cada lámina lleva la suya,
  `v(r) = vmax (1 - (r/R)²)`, repartiendo las celdas en `bands` grupos según su distancia a la pared.
- **Filtro de pared.** A cada píxel se le quita el polinomio de grado `order` a lo largo de la tanda, que es el filtro
  clásico de los equipos: así desaparece el eco del tejido, mil veces más fuerte que el de la sangre.
- **Velocidad.** El estimador de autocorrelación de Kasai (Kasai et al., *IEEE Trans Sonics Ultrason* 32:458, 1985): la
  fase media entre emisiones consecutivas da la velocidad a lo largo del haz, y el módulo de esa autocorrelación, la
  anchura del espectro. Positiva es la que se acerca a la sonda, como el rojo de un ecógrafo.
- **Espectro.** Cada píxel de la puerta aporta su propio espectro y se promedian las potencias; sumar antes las señales
  las cancelaría, porque el moteado le da a cada punto una fase suya.

Las pruebas están en `tests/test_doppler.py`, y las del lenguaje en `tests/test_lang_escenas.py`.

## Un vaso recto

Un vaso de 3 mm de radio dentro de músculo, que cruza el corte inclinado respecto al eje del haz, a 5 MHz con celdas de
λ/8 y una tanda de doce ondas planas. La velocidad que se mide es la componente a lo largo del haz, `v cos θ`,
donde θ es el ángulo entre el haz y la sangre: 0° es de frente a la sonda y 180°, de espaldas
(`benchmarks/doppler_validation.py`).

| Ángulo | Axial (m/s) | Mediana medida | Pico del espectro | Contraste con el tejido |
|---|---|---|---|---|
| 0° | −0.200 | −0.192 | −0.205 | 13 dB |
| 30° | −0.173 | −0.166 | −0.154 | 19 dB |
| 60° | −0.100 | −0.096 | −0.103 | 33 dB |
| 90° | 0.000 | −0.002 | 0.000 | 23 dB |
| 120° | +0.100 | +0.096 | +0.103 | 33 dB |
| 150° | +0.173 | +0.166 | +0.154 | 20 dB |
| 180° | +0.200 | +0.191 | +0.205 | 13 dB |

El coseno sale bien en todo el rango, con la misma medida y signo contrario a un lado y a otro, y un vaso paralelo a la
sonda (90°) no da velocidad aunque la sangre corra. La medida se queda un 4 % corta siempre hacia cero: es lo que deja
el filtro de pared del eco del tejido, que no se mueve y tira de la fase hacia el cero. Con un vaso que va derecho a la
sonda el contraste baja a 13 dB porque el vaso cruza la imagen en profundidad y no hay apenas tejido quieto con el que
comparar.

A 60°, cambiando la velocidad (Nyquist 0.308 m/s):

| Velocidad del vaso (m/s) | Axial (m/s) | Mediana medida |
|---|---|---|
| 0.05 | −0.025 | −0.032 |
| 0.10 | −0.050 | −0.056 |
| 0.20 | −0.100 | −0.096 |
| 0.40 | −0.200 | −0.189 |
| 0.60 | −0.300 | −0.271 |

Entre el 4 % y el 10 % de error, el mayor justo debajo de la velocidad de Nyquist, donde el estimador se satura.

Con el perfil parabólico, lo que baja es la mediana, no el máximo (0.4 m/s a 60°, axial −0.200):

| Perfil | Mediana medida | Percentil 90 |
|---|---|---|
| tapón | −0.189 | −0.214 |
| Poiseuille | −0.173 | −0.204 |

El percentil 90 recupera la velocidad del eje del vaso, que es la que se mide en la clínica, y la mediana cae porque las
láminas de al lado de la pared van más despacio.

## Cuando se pasa de Nyquist

Un Doppler pulsado no distingue velocidades mayores que `c · prf / (4 f0)`: por encima el signo se da la vuelta. Con el
vaso a 0.8 m/s y 30° (axial −0.693 m/s), cambiando sólo la prf:

| prf (kHz) | Nyquist (m/s) | Esperada con la vuelta | Medida |
|---|---|---|---|
| 2 | 0.154 | −0.077 | −0.067 |
| 4 | 0.308 | −0.077 | −0.083 |
| 8 | 0.616 | +0.539 | +0.549 |
| 16 | 1.232 | −0.693 | −0.663 |

Las cuatro salen donde dice la cuenta de envolver la velocidad en el intervalo `±` Nyquist, incluida la vuelta entera de
2 kHz, y a 16 kHz, que ya no se pasa, se recupera la velocidad buena con el mismo 4 % de defecto de la tabla anterior.
El lenguaje avisa antes de calcular cuando la velocidad axial se pasa de Nyquist.

## El grado del filtro de pared

Con el vaso a 90°, donde no hay velocidad axial, cualquier cosa que se mida es un error del estimador (malla de
200 × 240 celdas y vaso a 0.3 m/s, es decir axial −0.150 a 60°):

| Grado | Emisiones | Medida a 90° | Medida a 60° |
|---|---|---|---|
| 0 | 8 | −0.001 | −0.148 |
| 1 | 8 | −0.014 | −0.151 |
| 1 | 16 | −0.002 | −0.147 |
| 2 | 16 | −0.003 | −0.148 |
| 3 | 8 | +0.172 | — |
| 3 | 12 | −0.035 | — |

Con pocas emisiones, un polinomio de grado alto deja un residuo de frecuencia alta que empuja la fase hacia π, es decir
la velocidad hacia uno de los dos extremos de Nyquist: con ocho emisiones el grado 3 se inventa medio Nyquist donde la
sangre no se acerca ni se aleja. De 0 a 2 no se ve ese sesgo, así que de ahí no conviene pasar salvo con tandas largas. El valor por defecto es 1.

## El latido

Con `Pulse` (`pulso` en el lenguaje) la velocidad del eje sigue la forma de onda de un latido y entre dos emisiones la
sangre corre la integral de esa velocidad, no `velocidad / prf`. La forma que trae (`Pulse.arterial`) es típica, no
medida: subida sinusoidal, bajada exponencial y un suelo diastólico que fija el índice de resistencia, (pico − fin de
diástole) / pico. En la carótida común sana se han medido 0.56 en un estudio de 100 normotensos
([PMC11805154](https://pmc.ncbi.nlm.nih.gov/articles/PMC11805154/)) y 0.75 en los controles de otro
([PubMed 25725791](https://pubmed.ncbi.nlm.nih.gov/25725791/)); el 0.7 por defecto cae entre los dos, pero no es el de
ninguna persona. Lo que se comprueba es la cuenta: el pico y el suelo son los pedidos, el ciclo entero avanza la media, el
avance es aditivo y en un tramo corto es la velocidad de ese punto por el tiempo.

Una tanda de doce emisiones a 4 kHz dura 3 ms, y un latido, 830 ms, así que dentro de la tanda la velocidad casi no cambia.
El pulso se ve repitiendo la tanda en distintos puntos del ciclo (`fase_latido`, o `cardiac_curve` en Python, que lo hace
y devuelve la velocidad de cada fase). Con un vaso a 60° y un pico de 0.3 m/s en el eje (`tests/test_doppler.py`), a
filtro de grado 0 y doce emisiones:

| Fase del ciclo | Axial esperada (m/s) | Medida (m/s) |
|---|---|---|
| 0.00 (diástole) | −0.048 | −0.048 |
| 0.07 (subida) | −0.130 | −0.127 |
| 0.30 | −0.076 | −0.075 |
| 0.60 (diástole) | −0.049 | −0.049 |

Sale a 0.003 m/s como mucho. El filtro de pared importa aquí: a la velocidad diastólica, un 16 % de la de Nyquist, el
de grado 1 con ocho emisiones se lleva parte de la sangre lenta y la mide un 48 % alta (−0.069 en la diástole,
−0.072 a la otra); con doce emisiones y grado 0, a un 1 %, y con dieciséis y grado 1, a un 4 %. Para flujo lento conviene una tanda
larga.

## Doppler vectorial

Una onda plana inclinada θ mide, con la recepción vertical, la velocidad a lo largo de la bisectriz entre el haz de
emisión y el de recepción: `½ (−vx sin θ + u (1 + cos θ))`, con `vx` hacia +x y `u` hacia la sonda. Con dos o más ángulos
distintos el sistema se resuelve por mínimos cuadrados (`vector_velocity`; Yiu y Yu,
*IEEE Trans Ultrason Ferroelectr Freq Control* 63:1733, 2016, que lo hacen con 3 y 5 ángulos), y `vector_doppler_scan`
(`vectorial` en el lenguaje) hace la tanda con una onda plana por ángulo. Cuesta tantas simulaciones como ángulos por
emisión. Con las componentes exactas de cada ángulo la fórmula las recupera con dos y con tres ángulos; sobre el vaso
recto de arriba, a 0.3 m/s y con ±15° (ocho emisiones):

| Ángulo del flujo | Lateral esperada | Lateral medida | Axial esperada | Axial medida | Módulo medido (0.3) |
|---|---|---|---|---|---|
| 60° | 0.260 | 0.230 | −0.150 | −0.152 | 0.275 |
| 30° | 0.150 | 0.161 | −0.260 | −0.246 | 0.303 |

La axial sale a un 1-5 %; la lateral, a 0.01-0.03 m/s: con ángulos tan juntos `sin θ` es pequeño y el sistema multiplica
por cuatro el error de la diferencia. El módulo, a un 8 % en un caso y un 1 % en el otro, y el ángulo del flujo, a 1.5° y 10°
(121.5° frente a 120° y 140° frente a 150°). Más ángulos o más separados lo mejoran; no se ha medido cuánto. La recepción
no es exactamente vertical: DAS suma sobre la apertura, y esa media sesga un poco la medida.

## Límites

- El flujo mueve el moteado de la sangre, no resuelve el fluido: no hay remolinos ni paredes que se
  muevan, y el pulso es el de la forma típica de arriba, no el de una persona ni el que sale de la
  elasticidad de la arteria. Un perfil de Poiseuille es el de un tubo largo y recto, lejos de una bifurcación o de una estenosis.
- El perfil se calcula con la distancia a la pared del vaso en el corte, así que en una bifurcación o en un vaso cortado
  de través el reparto de velocidades es aproximado.
- Es Doppler de la frecuencia que se emite: no hay Doppler armónico ni contraste con microburbujas.
- La tanda es de ondas planas, una por ángulo (uno solo salvo en el vectorial), como en los equipos rápidos. El Doppler
  línea a línea de un ecógrafo clásico necesitaría una tanda por línea, que aquí no se calcula. En el vectorial, el modo B
  es el de la primera onda, sin componer, y no hay espectro (es de un solo ángulo).
- El pulso se ve tanda a tanda, no en un espectrograma continuo: un ciclo entero a 4 kHz son más de tres mil emisiones.
- Como la ecografía, es un corte de dos dimensiones: el haz no se abre fuera del plano y el flujo que cruza el corte no
  se ve.
