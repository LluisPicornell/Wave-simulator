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
Mayor diferencia con la solución exacta, respecto al aumento máximo:

| Caso | Diferencia |
|---|---|
| Calentamiento uniforme de músculo con riego, 10 min | 0.03 % |
| Foco gaussiano de σ = 1.5 mm que se calienta 20 s y se enfría 40 s, celda de 0.50 mm | 0.69 % |
| El mismo, celda de 0.25 mm (la que usa el lenguaje) | 0.25 % |
| El mismo foco en 3D, celda de 0.50 mm | 0.96 % |
| Dos capas (cortical y cartílago) que se enfrían por el aire, régimen estacionario | 0.05 % |

La dosis térmica son los minutos equivalentes a 43 °C (CEM43) de Sapareto y Dewey. Como referencia, se suele tomar
como indicio de daño irreversible 240 en el músculo y 16 en el hueso (doi 10.1302/2046-3758.711.BJR-2018-0080.R1, PMC6269597).

## Límites

- **2D** (con una `onda` o unas `microondas`; con una `onda_3d` no pasa): ni el haz ni el calor se abren hacia los lados
  del plano. El haz pierde menos intensidad con la distancia, y el calor de un foco tarda más en irse. En exposiciones
  largas y con emisores pequeños el aumento sale mayor que el real; con emisores anchos y tiempos cortos la diferencia
  es pequeña.
- **Riego constante**, el de reposo. En la piel y el músculo calientes se multiplica varias veces, así que también por
  aquí se peca por exceso.
- La absorción se toma igual a la atenuación de la tabla. En un tejido real una parte es dispersión.
- La partida son 37 °C uniformes. La piel está en realidad a 32-34 °C.
- Sin ebullición, coagulación ni cavitación, y sin que las propiedades cambien al calentarse. Para planificar
  tratamientos de ablación hace falta otra herramienta.
- No hay comparación con medidas ni con otro simulador térmico: sólo con soluciones exactas y con el balance de energía.

Las propiedades térmicas y sus fuentes están en `wavesim/materials/thermal.py`. La médula, el edema y el hematoma son
estimaciones.
