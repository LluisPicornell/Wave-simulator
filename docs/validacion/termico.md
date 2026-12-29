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
- **El tejido se coagula.** La integral de Arrhenius `Ω = ∫A·exp(−E/RT)dt` da la fracción muerta `1 − exp(−Ω)`, que
  es la propiedad `necrosis`. Cada tejido usa sus parámetros donde un artículo abierto los da para él, y los del hígado
  en los demás:

  | Tejido | `A` (s⁻¹) | `E` (J/mol) | `Ω = 1` a 50 °C | a 60 °C | Fuente |
  |---|---|---|---|---|---|
  | Hígado y todos los demás | 7.39·10³⁹ | 2.577·10⁵ | 61 s | 3.4 s | doi 10.1038/s41598-022-13420-w (PMC9166745) |
  | Piel | 3.1·10⁹⁸ | 6.28·10⁵ | 17 min | 0.9 s | Henriques y Moritz 1947, como los usan PMC3190595 y PMC8698268 |
  | Músculo | 2.94·10³⁹ | 2.596·10⁵ | 5.2 min | 17 s | Pearce 2010 (doi 10.1615/CritRevBiomedEng.v38.i1.20), como en PMC9968112 y PMC13581297 |
  | Grasa | 4.43·10¹⁶ | 1.30·10⁵ | 6.5 h | 1.5 h | Servin et al. 2022 (PMC8850958): un solo artículo de modelado, sin medida detrás |

  La grasa es el valor menos firme: casi no se coagula por debajo de 90 °C, y la clínica no dice eso. No se han
  encontrado valores abiertos para el encéfalo (dos conjuntos publicados difieren 6 veces a 50 °C y al revés a 60 °C), el
  corazón (se modela con dos pasos), el riñón ni el hueso. Con `coagulacion: higado` (o `damage=(A, E)` en Python) todos
  los tejidos usan los del hígado, que es lo que hacía la versión anterior; la comparación con FiPy, en cambio, usa ya
  los del músculo en los dos programas ([cruzada_termico](cruzada_termico.md)).
- **Los vasos de lo que está coagulado dejan de llevarse calor**: el riego se multiplica además por `exp(−Ω)`.
- **El agua hierve.** El estado que se integra es la energía de cada celda, no su temperatura, así que al llegar a
  100 °C la energía va al calor latente del agua del tejido (2.26 MJ/kg) y la temperatura se queda ahí hasta que se
  acaba. En músculo con 4·10⁷ W/m³ la meseta dura 47 s, los que predice el agua que tiene la celda (76 % de la masa).
- **Se carboniza.** Seca la celda, la temperatura sigue subiendo; donde pasa de 200 °C queda marcada en `carbonizado`.
  La cifra es la de PMC8459055 («a más de 200 °C el tejido se deshidrata y luego se quema», que cita a Verma 2012);
  otras revisiones, como PMC10660479, lo ponen ya por encima de 100 °C, en cuanto se seca, y sin un valor medido que
  los separe se marca donde llega al más alto. Es sólo una marca: el tejido carbonizado conduce el calor y la
  electricidad igual que antes, aunque en la práctica la carbonización limita la conducción (PMC10581629).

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
- El agua de cada tejido, que es la que fija lo que dura la meseta de ebullición, es la medida de IT'IS v5.0 (en
  masa; la del pulmón es la de su volumen, 27.2 %, repartida sobre los 394 kg/m³ del pulmón inflado). Sólo el contenido
  digestivo, el aire y el agua usan la estimación a partir del calor específico, que sale bien en los tejidos con mucha
  agua y alta en la grasa (0.30 frente a 0.24) y sin agua en el hueso cortical (0 frente a 0.18); antes se usaba en
  todos, y la meseta del músculo era de 44 s
  ([propiedades](propiedades.md)).
- Por encima de la meseta el modelo se queda corto: el vapor no se mueve ni empuja, el tejido no se retrae y las
  propiedades (conductividad, calor específico, atenuación) no cambian al calentarse ni al carbonizarse.
- La cavitación no se simula, no hay burbujas: el ultrasonido sólo señala dónde el índice mecánico pasa de 1.9
  ([ultrasonido focalizado](ultrasonido_focalizado.md)).
- La coagulación usa los parámetros de Arrhenius de la piel, el músculo y la grasa y los del hígado en los demás
  tejidos (encéfalo, corazón, riñón y hueso incluidos, sin datos abiertos propios), y sólo cuenta por encima de
  45 °C; para la hipertermia por debajo de esa temperatura, lo que vale es el CEM43.
- No hay comparación con medidas en personas; con otro simulador sí
  ([cruzada_termico](cruzada_termico.md), FiPy, 0.03 %).

Las propiedades térmicas y sus fuentes están en `wavesim/materials/thermal.py`. La médula amarilla es la de IT'IS v5.0; el
edema usa los de la médula roja y el hematoma los de la sangre sin riego, que son estimaciones.
