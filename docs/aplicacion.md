# La aplicación, la consola y el asistente

Hay cuatro formas de usar `wavesim`, y las cuatro trabajan con lo mismo: una [escena](lenguaje.md).

| Forma | Para qué | Cómo se abre |
|---|---|---|
| **Aplicación** | Montar escenas con formularios o con código y ver los resultados | `wavesim app` |
| **Consola** | Probar cosas sueltas, en el lenguaje de escenas o en Python | dentro de la aplicación, o `wavesim consola` |
| **Línea de órdenes** | Ejecutar escenas desde un script o en un servidor | `wavesim ejecutar escena.onda` |
| **Asistente** | Pedir la simulación con tus palabras | dentro de la aplicación, o `wavesim preguntar "…"` |

- [Abrir la aplicación](#abrir-la-aplicación)
- [La ventana](#la-ventana)
- [La consola](#la-consola)
- [El asistente](#el-asistente)
- [Línea de órdenes](#línea-de-órdenes)
- [Seguridad](#seguridad)
- [Si algo falla](#si-algo-falla)
- [Cómo está hecha](#cómo-está-hecha)

## Abrir la aplicación

```bash
pip install -e ".[fast]"     # «fast» añade Numba: las simulaciones van bastante más rápido
                             # con una tarjeta gráfica, ".[fast,gpu]" añade OpenCL
wavesim app mis_escenas      # la carpeta de trabajo; sin ella, la actual
```

Se abre una pestaña del navegador. La primera vez aparece un ejemplo listo para ejecutar: pulsa **Ejecutar** y verás
una ecografía de una tibia sana, la misma tibia rota y qué cambia entre las dos.

La aplicación funciona sin Internet y no manda nada fuera del ordenador, salvo que conectes el asistente. Para cerrarla,
Ctrl+C en la terminal desde la que se abrió.

![La aplicación con el primer ejemplo](img/app_principal.png)

## La ventana

De izquierda a derecha: el panel, el código con la consola debajo, y el resultado. Los separadores se arrastran.

**Escena.** El árbol enseña los componentes que hay. Al elegir uno sale su formulario, con cada parámetro explicado y su
valor por defecto en gris. **+ Añadir** crea un componente nuevo. Los formularios y el código son dos vistas de lo mismo:
cambiar un campo cambia esa parte del texto y deja el resto como estaba, con sus comentarios.

En los campos no hace falta escribir la unidad: `30` donde se esperan milímetros es `30 mm`, y `0, 12` en una posición es
`[0, 12] mm`. Las flechas arriba y abajo cambian el número (con Mayús, de diez en diez pasos). La × vuelve al valor por
defecto.

**Código.** Se comprueba mientras escribes, sin calcular nada. Los errores salen debajo, con una pista cuando la hay, y al
pulsarlos el cursor va a su sitio. Con el cursor sobre una palabra se lee qué hace.

**Montaje.** El cuerpo con los aparatos en su sitio, antes de simular. Cambia al momento con cada cambio de la escena:
sirve para ver que la sonda está donde querías antes de gastar tiempo en el cálculo.

**Resultados.** Una tarjeta por cada cosa que se enseña. En las imágenes, arrastrar amplía una zona y doble clic la
devuelve entera; al pasar el ratón se lee el valor. Las gráficas se pueden ver como **Tabla**. **Guardar** da los formatos
que tienen sentido para cada una: `.png`, `.svg` y `.pdf` para todas, `.csv` y `.npz` con los datos, `.gif` para las
películas.

### Los volúmenes

Un `cuerpo_3d`, un `tac_3d` o una `dosis` se enseñan con tres cortes y una vista en tres dimensiones.

- Los tres cortes pasan por la misma cruz. Al pulsar o arrastrar en uno, los otros dos se mueven con él; los
  deslizadores, la rueda y las flechas pasan de corte en corte (la rueda, después de pulsar en él: si no, mueve la
  página).
- En 3D se gira arrastrando, la rueda acerca y doble clic lo deja como al principio. Se elige ver la **piel**, los
  **órganos** o los **huesos**, y las lesiones se ven siempre. **desde** es el valor a partir del que se dibuja la dosis
  o la densidad.
- **abrir** quita el trozo de delante hasta la cruz, para ver por dentro.
- El montaje de una `dosis` lleva el contorno de cada haz, o las semillas.

![Montaje de un tratamiento con tres haces](img/app_volumen.png)

La vista en 3D la dibuja la tarjeta gráfica con WebGL2. Si el navegador no lo tiene, quedan los cortes.

### Mientras calcula

El botón **Ejecutar** dice cuánto va a tardar. Mientras calcula se puede seguir editando, y **Parar** corta la simulación
al momento. Lo que ya está calculado no se repite: si cambias una sola simulación, las demás salen de la memoria.

| Atajo | Qué hace |
|---|---|
| Ctrl+Intro | Ejecutar |
| Ctrl+S | Guardar |
| Ctrl+Espacio | Sugerencias de lo que se puede escribir |
| Ctrl+/ | Comentar o descomentar las líneas elegidas |
| Ctrl+Z | Deshacer, también los cambios de los formularios |
| Esc | Salir del editor (dentro, el tabulador sangra) |

Los **archivos** son `.onda` normales en la carpeta de trabajo. Lo que no se ha guardado se conserva en el navegador, así
que cerrar la pestaña sin querer no lo pierde.

![Tema oscuro, con una tomografía de impedancia y la consola en modo Python](img/app_oscuro.png)

## La consola

Está debajo del código y comparte memoria con la escena: después de ejecutarla, sus nombres siguen ahí.

```text
onda> maximo(eco.amplitud)
onda> mostrar eco.pelicula
onda> cuerpo otra = pierna con { complexion: obeso }
onda> ayuda fractura
```

Una expresión suelta enseña su valor. Las órdenes propias de la consola son:

| Orden | Qué hace |
|---|---|
| `ayuda`, `ayuda fractura` | La lista de instrucciones, o una con sus parámetros |
| `nombres` | Lo que hay definido |
| `python` y `onda` | Cambian de lenguaje (también los botones de arriba) |
| `reiniciar` | Olvida lo definido y lo calculado |
| `limpiar` | Vacía la pantalla |

En modo **Python** los componentes son objetos, con sus resultados en `.data` en unidades del SI, y están ya importados
`np` y `wavesim`. Las figuras de matplotlib salen en Resultados.

```text
py> eco.data["envelope"].shape
py> import matplotlib.pyplot as plt
py> plt.plot(eco.data["z"], eco.data["envelope"].mean(axis=1))
```

Mayús+Intro escribe otra línea; las flechas recorren lo ya escrito y Ctrl+C para lo que esté en marcha.

## El asistente

Describe lo que quieres y el asistente escribe la escena, la comprueba, la ejecuta si hace falta para contestar y te la
propone. Nunca cambia tu código por su cuenta: la escena propuesta sale en una tarjeta, y eres tú quien pulsa **Pasar al
editor**.

### Conectarlo

En **Asistente → Conexión**, o con variables de entorno antes de abrir la aplicación:

| Servicio | Qué hace falta |
|---|---|
| Anthropic | Una clave, o la sesión de su programa `ant` |
| OpenAI u otro servicio compatible | Dirección, modelo y clave |
| Un modelo en tu ordenador (Ollama, LM Studio) | Dirección y modelo; no pide clave ni sale nada de tu equipo |

```bash
# Anthropic (el proveedor por defecto)
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

# Un modelo local con Ollama
export WAVESIM_LLM_PROVIDER=openai
export WAVESIM_LLM_URL=http://localhost:11434/v1
export WAVESIM_LLM_MODEL=nombre-del-modelo
```

| Variable | Para qué |
|---|---|
| `WAVESIM_LLM_PROVIDER` | `anthropic` (por defecto) u `openai` (cualquier servidor compatible) |
| `WAVESIM_LLM_MODEL` | El modelo. Con Anthropic, `claude-opus-5-6` si no se dice otro |
| `WAVESIM_LLM_URL` | La dirección, si no es la oficial |
| `WAVESIM_LLM_KEY` | La clave para esa dirección |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | Las claves habituales; sólo se usan con su propio servicio |

La clave escrita en la aplicación se queda en memoria hasta que se cierra. No se guarda en ningún archivo.

Un modelo pequeño puede escribir escenas con errores: como las comprueba antes de proponerlas suele corregirlas, pero le
costará más vueltas.

### Qué se envía y qué cuesta

- Al servicio elegido van tus mensajes, el código que hay en el editor, la descripción del lenguaje y lo que el asistente
  consulta: textos, medidas y las imágenes de las simulaciones que ejecuta.
- El uso lo cobra el servicio según su tarifa. Cada conversación nueva manda la descripción del lenguaje, unos 32 000
  caracteres.
- `claude-opus-5-6` exige que la organización acepte que Anthropic conserve los datos 30 días. Con retención cero hay que
  elegir otro modelo, por ejemplo `claude-opus-5-5`.
- Con los modelos de Anthropic que lo admiten está activado el modelo de reserva: si el principal rechaza una petición,
  contesta otro de la misma casa.

### Qué puede hacer

Leer la ayuda, comprobar escenas, ejecutarlas y proponerlas. No puede escribir archivos, usar Python ni tocar el editor.
En **Conexión** se le puede quitar el permiso de ejecutar o cambiar el límite de tiempo de lo que ejecuta (dos minutos).

Sus explicaciones pueden ser incorrectas. Los números salen del simulador, pero la interpretación es suya: contrástala.

## Línea de órdenes

```bash
wavesim ejecutar escena.onda -o resultados   # textos en pantalla e imágenes en la carpeta
wavesim comprobar escena.onda                # errores, avisos y tiempo previsto, sin calcular
wavesim consola mis_escenas                  # la misma consola, en la terminal
wavesim ayuda ecografia                      # una instrucción; sin nombre, la lista
wavesim ejemplos 04 > barrido.onda           # copiar un ejemplo
wavesim preguntar "¿Qué frecuencia me conviene para una fractura a 3 cm?"
wavesim preguntar "Añade el hueso sano" -e escena.onda -g nueva.onda
```

`ejecutar` y `comprobar` terminan con código 1 si hay errores, para usarlas en scripts. Sin instalar el paquete,
`python -m wavesim` hace lo mismo que `wavesim`.

## Seguridad

La consola ejecuta Python con tus permisos, así que el servidor se protege como si fuera una terminal:

- Sólo escucha en `127.0.0.1`: no se puede entrar desde otro ordenador.
- La dirección lleva una clave que cambia cada vez, y se comprueba de qué página viene cada petición. Otra web abierta en
  el mismo navegador no puede usarlo.
- Los archivos que abre y guarda la aplicación están en la carpeta de trabajo o dentro de ella.

El lenguaje de escenas no puede ejecutar programas ni salir de la carpeta de trabajo. El modo Python sí puede hacer lo que
quiera: no pegues en él código que no entiendas.

## Si algo falla

| Qué pasa | Qué hacer |
|---|---|
| «Sin conexión con la aplicación» | Se ha cerrado la terminal que la abrió. Vuelve a abrirla con `wavesim app` |
| «La sesión ha caducado» | La aplicación se ha reiniciado: usa la dirección nueva que sale en la terminal |
| No se abre el navegador | Copia la dirección de la terminal, entera, con su clave |
| Va a tardar demasiado | Baja `frecuencia` o `ancho`, o instala Numba (`pip install -e ".[fast]"`) |
| «El cálculo se ha cerrado» | Suele ser falta de memoria. La aplicación sigue, con lo definido olvidado: vuelve a ejecutar la escena |
| El archivo ha cambiado fuera de la aplicación | No se pisa. Guárdalo con otro nombre y compáralos |

## Cómo está hecha

Está en `wavesim/app`, sin dependencias nuevas: el servidor usa la biblioteca estándar de Python y la página, JavaScript
sin marcos de trabajo ni recursos de otras webs.

| Archivo | Qué hace |
|---|---|
| `server.py` | Rutas, permisos y archivos |
| `kernel.py` | Proceso aparte en el que se calcula, para poder pararlo y para que una caída no se lleve la aplicación |
| `shell.py` | La consola |
| `edits.py` | Convierte un cambio de un formulario en un cambio mínimo del texto |
| `llm.py`, `assistant.py` | Conexión con el modelo y herramientas del asistente |
| `static/` | La página: editor, formularios, visores, consola y asistente |

Los componentes, parámetros y ayudas no están repetidos en la página: salen del registro del lenguaje. Una instrucción
nueva en `wavesim/lang` aparece sola en el editor, los formularios, la ayuda y el asistente.
