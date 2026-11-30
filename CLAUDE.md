# wavesim: contexto para Claude

Simulador de ondas a través de tejidos humanos para detectar fracturas. Python ≥ 3.10 + NumPy + matplotlib;
Numba opcional (`backend="auto"|"numpy"|"numba"`). **Sin SciPy** (no está y no se añade). Sin GPU.

- Instalar: `pip install -e ".[dev,fast]"`
- Tests: `NUMBA_NUM_THREADS=4 python -m pytest -q` (~5-9 min). Durante el trabajo, sólo los ficheros afectados.
- Lint: `python -m ruff check --select E,F,W,B --ignore B905 --line-length 120 <ficheros>`
- No tocar: `outputs/` (caché, ignorado), `.claude/worktrees/`.

## Mapa

- `wavesim/core` mallas 2D/3D, CPML/M-PML. `materials` propiedades por tejido y física (con fuente).
- `phantoms` fantomas 2D (`longitudinal_limb`, `cross_section_limb`) y 3D (`limb_3d`, `leg_segment`, `extrude`).
- `ultrasound` FDTD elástico 2D/3D, sonda, imagen, FMC. `em` Maxwell 2D/3D, EIT, óptica, rayos X 2D/3D. `mri`.
- `body` cuerpo entero (atlas BodyParts3D, interfaz `BodyModel`). `app` app de navegador (`python -m wavesim.app`).
- `benchmarks/` validación larga; resultados en `docs/validacion/*.md`. `examples/` figuras en `outputs/`.
- README: `README.md` (inglés) y `README.es.md` (español); mantener los dos sincronizados.

## Convenciones

- Código, docstrings, tests, docs y commits en español. Comentar el porqué. Arrays `(nz, nx)` / `(nz, ny, nx)`, SI.
- 3D: x = eje del hueso, y = lateral, z = profundidad (fuente arriba).
- Commits a nombre del usuario (git ya configurado): sin `Co-Authored-By`; última línea `Claude-Session: <url>`.
- Comportamiento 2D existente no cambia salvo que sea el objetivo y esté medido.
- Nunca dar algo por bueno sin ejecutarlo; marcar cifras de literatura no verificadas.

## Ahorro de tokens (obligatorio, también para subagentes)

- Mensajes al usuario y al coordinador: estilo caveman (`/anthropic-skills:caveman`), en español.
  Código, docs, commits y comentarios: prosa normal.
- Subagentes: estilo caveman **ultra** en todo texto propio (narración, mensajes, informe final ≤ 150 palabras:
  ficheros, cifras medidas, commits, riesgos). Sin repetir el encargo ni explicar lo obvio.
- Leer con `grep -n` / `sed -n a,bp` la parte necesaria, no ficheros enteros; no releer lo ya leído.
- Salidas largas siempre con `| tail -n 20` o filtradas. Tests: sólo los afectados hasta el final.
