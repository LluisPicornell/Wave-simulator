# Calentamiento de los tejidos

`SimulationResult.heat`, `wavesim.thermal.simulate_heating` y, en el lenguaje, `onda.absorcion` y `calentamiento`.

Se repite con:

```
PYTHONPATH=. python benchmarks/thermal_validation.py
```

`tests/test_thermal.py` comprueba una parte en cada ejecución de la suite.

## Cuánto calor deja la onda

**Ultrasonido.** Lo habitual es calcular `2αI` con la intensidad de una onda plana. Eso falla donde se cruzan el haz y
sus ecos, y en el hueso, donde hay ondas P y S a la vez. Aquí se suma lo que disipan los amortiguadores del propio
modelo de atenuación: cada mecanismo del GSLS equivale a un muelle `ΔM` en serie con un amortiguador, y su memoria `r`
da la potencia `τ r·ΔM⁻¹·r`. Es exacto para el modelo, no puede salir negativo y cuenta por igual ondas P, S, ecos y
armónicos. Lo que se dispersa en el moteado sigue siendo onda y no cuenta como calor hasta que se absorbe.

La comprobación es un balance de energía. El calor sumado dentro de una caja tiene que ser el flujo neto de energía
(tensión por velocidad) que entra por su contorno durante todo el pulso:

| Medio | Celda | Calor frente al flujo neto |
|---|---|---|
| Grasa | 0.08 mm | +1.00 % |
| Músculo | 0.08 mm | +0.83 % |
| Músculo, 1 MPa no lineal | 0.08 mm | +0.15 % |
| Hueso cortical, onda P | 0.10 mm | +0.21 % |
| Hueso cortical, ondas P y S | 0.10 mm | +0.21 % |
| Hueso cortical anisótropo, ondas P y S | 0.10 mm | +0.20 % |
| Músculo y cortical, con conversión de modo en la interfaz | 0.10 mm | +0.21 % |
| Músculo y cortical | 0.06 mm | +0.07 % |

El error que queda es del orden de `(ωΔt)²/4`, por medir las memorias en un instante de cada paso, y baja al afinar la
malla.

El solver 3D suma lo mismo en su onda continua: con celdas de un octavo de longitud de onda da `2αI` en hígado y en
músculo con menos del 1 % de diferencia ([ultrasonido focalizado](ultrasonido_focalizado.md)).

**Microondas.** `ρ·SAR`, con el SAR validado en [maxwell](maxwell.md).

## Cuánto sube la temperatura

Ecuación de Pennes, `ρc ∂T/∂t = ∇·(k∇T) − ρ·riego·ρ_s c_s (T − T_s) + q`, en volúmenes finitos con paso explícito.
Con `riego: fijo` el riego es el de reposo y nada más cambia: ésa es la ecuación lineal con la que se comparan las
soluciones exactas. Mayor diferencia con la solución exacta, respecto al aumento máximo:

| Caso | Diferencia |
|---|---|
| Calentamiento uniforme de músculo con riego, 10 min | 0.03 % |
| Foco gaussiano de σ = 1.5 mm que se calienta 20 s y se enfría 40 s, celda de 0.50 mm | 0.69 % |
| El mismo, celda de 0.25 mm (la que usa el lenguaje) | 0.25 % |
| El mismo foco en 3D, celda de 0.50 mm | 0.96 % |
| Dos capas (cortical y cartílago) que se enfrían por el aire, régimen estacionario | 0.05 % |

La dosis térmica son los minutos equivalentes a 43 °C (CEM43) de Sapareto y Dewey. Como referencia, se suele tomar
como indicio de daño irreversible 240 en el músculo y 16 en el hueso (doi 10.1302/2046-3758.711.BJR-2018-0080.R1, PMC6269597).

## Cómo responde el tejido

Con `riego: variable`, que es lo que se hace si no se pide otra cosa:

- **El riego sube con la temperatura.** Se multiplica por una campana que vale 1 a 37 °C y llega a su máximo a 45 °C,
  donde se queda; cada tejido tiene su máximo en `wavesim/materials/thermal.py` (músculo 4, piel 8, encéfalo 2.5,
  los demás tejidos blandos 2, hueso 1), sacado de medidas en personas y en animales. Mantener constante el riego de
  reposo es lo que hacía que los aumentos salieran por exceso.
- **El tejido se coagula.** La integral de Arrhenius `Ω = ∫A·exp(−E/RT)dt` con los parámetros del hígado
  (`A = 7.39·10³⁹ s⁻¹`, `E = 2.577·10⁵ J/mol`; doi 10.1038/s41598-022-13420-w, PMC9166745) da la fracción muerta
  `1 − exp(−Ω)`, que es la propiedad `necrosis`. Sale `Ω = 1` en 61 s a 50 °C y en 3.4 s a 60 °C.
- **Los vasos de lo que está coagulado dejan de llevarse calor**: el riego se multiplica además por `exp(−Ω)`.
- **El agua hierve.** El estado que se integra es la energía de cada celda, no su temperatura, así que al llegar a
  100 °C la energía va al calor latente del agua del tejido (2.26 MJ/kg) y la temperatura se queda ahí hasta que se
  acaba. En músculo con 4·10⁷ W/m³ la meseta dura 44 s, los que predice el agua que tiene la celda.

La integral de Arrhenius sólo cuenta por encima de 45 °C. Un modelo de un solo paso con parámetros de ablación da por
muerto en minutos a 41-43 °C tejido que la clínica da por intacto; para la hipertermia la referencia es el CEM43, y
para la ablación, la `necrosis`. Por eso tampoco se apaga el riego a esas temperaturas, donde lo que se mide es que
sube.

## Límites

- **2D** (con una `onda` o unas `microondas`; con una `onda_3d` no pasa): ni el haz ni el calor se abren hacia los lados
  del plano. El haz pierde menos intensidad con la distancia, y el calor de un foco tarda más en irse. En exposiciones
  largas y con emisores pequeños el aumento sale mayor que el real; con emisores anchos y tiempos cortos la diferencia
  es pequeña.
- **Cuánto sube el riego** son aproximaciones de orden de magnitud, y la forma de la curva entre 37 y 45 °C está
  elegida, no medida. Con `riego: fijo` se vuelve al riego de reposo, que peca por exceso en el aumento.
- La absorción se toma igual a la atenuación de la tabla. En un tejido real una parte es dispersión.
- La partida son 37 °C uniformes. La piel está en realidad a 32-34 °C.
- El agua de cada tejido, que es la que fija lo que dura la meseta de ebullición, se estima de su calor específico
  si no está en la tabla: sale bien en los tejidos con mucha agua y alta en la grasa.
- Por encima de la meseta el modelo se queda corto: el vapor no se mueve ni empuja, el tejido no se retrae ni se
  carboniza y las propiedades (conductividad, calor específico, atenuación) no cambian al calentarse. Tampoco hay
  cavitación.
- La coagulación usa los parámetros de Arrhenius del hígado para todos los tejidos y sólo cuenta por encima de
  45 °C; para la hipertermia por debajo de esa temperatura, lo que vale es el CEM43.
- No hay comparación con medidas en personas; con otro simulador sí
  ([cruzada_termico](cruzada_termico.md), FiPy, 0.03 %).

Las propiedades térmicas y sus fuentes están en `wavesim/materials/thermal.py`. La médula, el edema y el hematoma son
estimaciones.
