# Calentamiento frente a FiPy

Comparación de `wavesim.thermal` con [FiPy](https://www.ctcms.nist.gov/fipy/) 4.0.3, una biblioteca de volúmenes
finitos del NIST que no tiene nada que ver con este proyecto. Se repite con:

```
python -m venv venv_fipy && venv_fipy/bin/pip install fipy numba matplotlib
PYTHONPATH=$(pwd) NUMBA_NUM_THREADS=1 venv_fipy/bin/python benchmarks/cross_termico.py --save
```

`tests/test_cross_termico.py` repite la comparación en cada ejecución de la suite contra los perfiles guardados en
`benchmarks/data/cross_termico/fipy.npz`, sin necesidad de FiPy.

## El caso

40 mm de músculo con una fuente gaussiana de σ = 4 mm en el centro, diez minutos encendida y cinco enfriándose;
celdas de 0.5 mm y caras exteriores que no dejan pasar calor. Todo cambia en una dirección, así que FiPy lo resuelve
en 1D y wavesim en un corte de tres columnas.

Los dos resuelven la misma ecuación con esquemas distintos: wavesim avanza con Euler explícito y paso pequeño, y
FiPy con Euler implícito, 1800 pasos y cuatro barridos por paso para el riego, que depende de la temperatura que se
está calculando. Coincidir quiere decir que ninguno de los dos arrastra un error de método que importe.

| Caso | Qué resuelven | Pico wavesim | Pico FiPy | Mayor diferencia |
|---|---|---|---|---|
| Riego fijo | Pennes lineal, 1.2·10⁵ W/m³ | 44.60 °C | 44.60 °C | 0.03 % del aumento |
| Riego variable | el riego sube con la temperatura, misma potencia | 42.87 °C | 42.87 °C | 0.03 % |
| Coagulación | además, Arrhenius del músculo y vasos que se paran, 4·10⁵ W/m³ | 59.55 °C | 59.54 °C | 0.03 % |

El pico es el del instante en que se apaga la fuente; la diferencia es la mayor de los dos perfiles (al apagar y al
final) en porcentaje del aumento sobre 37 °C.

La respuesta del riego no es un detalle: con la misma potencia, tenerla en cuenta baja el pico 1.7 °C, de 44.6 a
42.9 °C. Y con los 4·10⁵ W/m³ del tercer caso, los vasos que se paran donde el tejido ya está muerto hacen que el
centro siga subiendo en los dos programas por igual.

## Lo que no se compara aquí

- **La ebullición.** FiPy, tal como se plantea aquí, no lleva el calor latente del agua, así que por encima de
  100 °C los dos dejan de resolver lo mismo (con 1.2·10⁶ W/m³, wavesim se queda en la meseta de 100 °C y FiPy sigue
  hasta 125 °C). La meseta se comprueba contra la solución exacta de una celda aislada en
  `tests/test_thermal.py::test_coagulacion_y_ebullicion`: dura la energía del agua dividida por la potencia.
- **El calor que deja la onda**, que no es cosa del solver térmico: eso está en [termico](termico.md).
- **Las propiedades de los tejidos**: las dos simulaciones usan las mismas, así que esto compara el método, no los
  datos.
