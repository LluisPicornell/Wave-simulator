# El banco de pruebas transcraneal internacional

[Aubry y otros (2022)](https://doi.org/10.1121/10.0013426) definieron nueve problemas de ultrasonido a través del hueso y
los resolvieron con once programas: elementos de contorno y espectrales, diferencias finitas, métodos pseudoespectrales
y de espectro angular. Los once campos están en [Zenodo](https://doi.org/10.5281/zenodo.6020543) (CC BY 4.0).

`benchmarks/cross_transcranial.py` está preparado para los siete primeros, con `simulate_focused`. Una versión reducida de los campos
de k-Wave y de OptimUS está en `benchmarks/data/cross_transcranial/`, y `tests/test_cross_transcranial.py` comprueba un
caso en cada ejecución de la suite.

## Montaje

- Dos transductores de 500 kHz: un cuenco de 64 mm de diámetro y de radio, y un pistón plano de 20 mm. La superficie se
  mueve a 0.04 m/s, que son 60 kPa.
- Todos los medios son fluidos, también el hueso (2800 m/s, 1850 kg/m³ y 4 dB/cm el cortical). Así lo define el banco. En
  el resto de wavesim el hueso lleva además ondas transversales.
- Celdas de 0.5 mm, 6 por longitud de onda en agua, con las caras de las capas entre dos celdas. Las capas curvas son
  esferas concéntricas, con 75 mm de radio en la cara externa del hueso.
- Se compara la amplitud en un plano de 120 × 70 mm. La media cuadrática es relativa a la del otro programa. El foco es
  el máximo detrás del hueso con el cuenco, y el del plano a 60 mm con el pistón. Cada caso tarda unos 2 minutos en
  cuatro núcleos.

## Resultados

| caso | fuente | k-Wave: media cuadrática | foco | OptimUS: media cuadrática | foco | otros programas: mejor / mediana / peor | puesto |
|---|---|---|---|---|---|---|---|
| BM1 agua | cuenco | 3.2 % | +0.3 % | 3.2 % | +0.2 % | 0.2 / 1.3 / 7 % | 7 de 11 |
| BM1 agua | pistón | 1.2 % | −1.2 % | 1.1 % | −1.2 % | 0.1 / 1.1 / 4 % | 6 de 11 |
| BM2 agua con 1 dB/cm | cuenco | 3.0 % | +0.4 % | 3.0 % | +0.2 % | 0.2 / 1.7 / 7 % | 7 de 11 |
| BM2 agua con 1 dB/cm | pistón | 1.6 % | −1.9 % | 1.6 % | −2.0 % | 0.2 / 1.0 / 5 % | 8 de 11 |
| BM3 hueso plano | cuenco | 2.4 % | −1.5 % | 3.8 % | −0.9 % | 2.2 / 9.7 / 40 % | 2 de 11 |
| BM3 hueso plano | pistón | 2.4 % | −2.7 % | 2.3 % | −2.2 % | 0.8 / 9.6 / 40 % | 2 de 11 |
| BM4 piel, hueso en tres capas y cerebro, planos | cuenco | 3.2 % | −2.7 % | 3.1 % | −0.2 % | 2.8 / 13.2 / 48 % | 3 de 11 |
| BM4 piel, hueso en tres capas y cerebro, planos | pistón | 2.3 % | −2.8 % | 2.6 % | −3.8 % | 1.7 / 7.2 / 18 % | 3 de 11 |
| BM5 hueso curvo | cuenco | 14.1 % | +1.6 % | 13.9 % | +1.2 % | 2.1 / 11.3 / 52 % | 7 de 11 |

La columna de los otros diez programas da el mejor, la mediana y el peor frente a k-Wave, para situar las diferencias de
wavesim. El puesto es el que ocuparía entre ellos.

**Sin explicar todavía: el hueso curvo.** En BM5 con el cuenco, la diferencia es de un 25 % en los 20 mm de delante del
hueso, donde se cruzan la onda que va y la que vuelve, y de un 4 a un 6 % desde el foco en adelante. Se sospecha de la
superficie en escalones de 0.5 mm, que cambian el camino de ida y vuelta en un tercio de longitud de onda, pero falta
comprobarlo con celdas más finas.

**Pendientes:** los demás casos curvos (BM5 con el pistón y BM6) y el trozo de cráneo real (BM7). El programa ya los
admite, pero sus resultados no están aquí.

## Lo que se arregló con esto

En la primera pasada, el cuenco en agua difería un 9 % en media cuadrática de todos los programas, con el foco 1.5 mm más
lejos. Con 6 celdas por longitud de onda, la malla hacía viajar la onda un 0.4 % más deprisa por el eje y un 0.7 % a 30°:
lo que sale del borde del cuenco llegaba al foco unos 20° adelantado.

En onda continua sólo hay una frecuencia, y eso permite quitarlo sin afinar la malla ni calcular más:

- Las derivadas usan los dos pesos que menos fallan hasta la onda más corta del medio, en vez de los de cuarto orden
  (`elastic3d.tone_stencil`). El error de velocidad con 6 celdas pasa de un 0.53 % a un 0.07 %, y el del paso de tiempo
  desaparece.
- La superficie se reparte entre las celdas con pesos ajustados igual (`focused.tone_weights`). Los cúbicos perdían hasta
  un 2.6 % de amplitud.

El 9.1 % quedó en un 3.2 %. Frente a la integral de Rayleigh, con un cuenco de 20 mm y 6 celdas por longitud de onda, el
error en el eje pasa de un 1.5 % a un 0.3 %. Las tablas de [ultrasonido focalizado](ultrasonido_focalizado.md) son
anteriores a este cambio.

## Límites

- Sólo se ha usado el plano central, que es el que dan los autores en los seis primeros casos.
- Quedan sin hacer BM8 y BM9, el cráneo entero: son la misma física en una malla unas diez veces mayor.
- Coincidir con otros programas no es coincidir con una medida.
