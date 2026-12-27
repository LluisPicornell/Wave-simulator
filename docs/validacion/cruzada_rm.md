# Resonancia frente a MRzeroCore y Sycomore

`benchmarks/cross_rm.py` compara el motor de Bloch espacial (`wavesim/mri/spatial.py` y `noncartesian.py`) con dos
simuladores independientes, instalados aparte y ejecutados en CPU:

- **MRzeroCore 1.6.1** (Endres et al., *Magn. Reson. Med.* 2024): la señal de la secuencia entera, con grafos de
  distribución de fase, PyTorch y un núcleo en Rust.
- **Sycomore 2.0.0**: isocromatos en C++, para el pulso con forma.

Los resultados están en `benchmarks/data/cross_rm/` y `tests/test_cross_rm.py` los usa sin tener los programas.

## 1. La señal de la secuencia

MRzeroCore recibe los mismos isocromatos (posición, densidad, T1, T2, T2', desvío de frecuencia y bobina) y la misma
lista de pulsos, gradientes y tiempos. Los giros, la relajación, el desfase, el camino al estado estacionario y la suma de la
señal son código suyo. Se compara la señal compleja sin ajustar escala ni fase, a 1.5 T:

| secuencia | lectura | disco: media cuadrática / máxima | pierna: media cuadrática / máxima |
|---|---|---|---|
| T1, espín-eco 500/15 ms | cartesiana | 6·10⁻⁷ / 2·10⁻⁷ | 6·10⁻⁷ / 2·10⁻⁷ |
| T2, espín-eco 4000/100 ms | cartesiana | 1·10⁻⁶ / 3·10⁻⁷ | 7·10⁻⁷ / 4·10⁻⁷ |
| STIR 4000/40 ms | cartesiana | 5·10⁻⁷ / 3·10⁻⁷ | 8·10⁻⁷ / 3·10⁻⁷ |
| eco de gradiente 300/12 ms, 40° | cartesiana | 9·10⁻⁷ / 8·10⁻⁷ | 9·10⁻⁷ / 5·10⁻⁷ |
| eco ultracorto 300/0.05 ms, 40° | 12 radios | 2·10⁻⁷ / 2·10⁻⁷ | 3·10⁻⁷ / 4·10⁻⁷ |
| eco de gradiente 300/12 ms, 40° | 4 espirales | 8·10⁻⁷ / 1·10⁻⁶ | 7·10⁻⁷ / 1·10⁻⁶ |

La media cuadrática es relativa a la señal entera, y la máxima, al mayor valor. El disco tiene grasa, músculo, tendón
y líquido, un campo B0 que varía 50 Hz y una bobina compleja. La pierna es la de wavesim con sus artefactos: seis picos
de grasa, susceptibilidad con B0 cruzando el hueso, bobina de superficie y T2' (46 312 isocromatos). La diferencia es la de
la precisión simple con la que calcula MRzeroCore.

Lo que esto **no** comprueba: las tablas de tejidos y el campo de la susceptibilidad entran iguales en los dos. Tampoco
la saturación grasa, que en wavesim es un pulso ideal que MRzeroCore no tiene.

## 2. Con B1 no uniforme

Con un pulso que gira entre 0.8 y 1.05 veces lo pedido (`Isochromats.b1`; las imágenes de wavesim usan 1):

| secuencia | un solo TR desde el equilibrio | estado estacionario |
|---|---|---|
| T1, espín-eco 500/15 ms | 2·10⁻⁶ | **5 %** |
| T2, espín-eco 4000/100 ms | 2·10⁻⁶ | 0.5 % |
| eco de gradiente 300/12 ms | 2·10⁻⁶ | 9·10⁻⁷ |

Ese 5 % es física que wavesim quita a propósito. Un pulso de 180° que no llega deja magnetización longitudinal
desfasada, que en el TR siguiente da un eco estimulado. wavesim supone que al acabar cada TR se destruye también esa
parte (`Spoil`), que es la hipótesis de las ecuaciones de señal. Un equipo real queda entre los dos casos, según sus
gradientes de destrucción.

## 3. Un pulso con forma

Pulso de 90° y 3 ms, sinc con ventana de Hamming, con un gradiente de 10 mT/m y 100 Hz de desvío. Se comparan Mx, My y
Mz en 161 posiciones tras reenfocar:

| T2 | media cuadrática | máxima |
|---|---|---|
| sin relajación, 1200 pasos | 1.5·10⁻⁶ | 3.6·10⁻⁶ |
| 100 ms | 0.14 % | 0.32 % |
| 50 ms | 0.27 % | 0.61 % |
| 10 ms | 1.2 % | 2.5 % |

El giro y el desvío de frecuencia son exactos. La relajación durante el pulso no: wavesim la aplica mitad antes y
mitad después, y el error crece como la duración entre T2. La documentación decía que crecía con el cuadrado, y se ha
corregido. Las secuencias de `mri_scan` usan pulsos instantáneos y no les afecta.
