# Wave-simulator

**English** | [Español](README.es.md)

A simulator of waves travelling through human tissue. It is used to study
whether ultrasound, microwaves, light, X-rays or magnetic resonance can see
inside a limb (specifically, **bone fractures**) and how easily. It can also
generate labelled synthetic images to train a neural network that detects
fractures.

It works on 2D slices of a limb and on a **whole body in 3D** with its organs:
focused ultrasound, radio waves and microwaves, radiography and CT, magnetic resonance,
light, currents between electrodes, radiotherapy and nuclear medicine dose, and heating. It is written in Python + NumPy, with optional Numba and graphics
card (OpenCL) backends. It can be used from a graphical application, a small
scene language, a console or Python.

The code comments, the interface and the detailed documents under `docs/` are in
Spanish; this README summarises them in English.

## What it simulates and with which physics

Each kind of wave needs different physics. Using the wrong one gives
meaningless results (for example, solving X-rays as a wave on a grid would
need about 10¹⁰ points per millimetre).

| Modality | Physics | Module |
|---|---|---|
| **Ultrasound** (0.5-15 MHz) | Full elastodynamics: P and S waves, mode conversion in bone, reflection and refraction by impedance, speckle from microstructure, surface roughness. 4th-order FDTD, with numerical-dispersion correction in `simulate_scan` and `acquire_fmc`. GSLS viscoelastic attenuation with one weight per mechanism (2 mechanisms by default: error < 3 % against the α₀·f^y law within the pulse band). Fluid-solid interface correction at oblique incidence. CPML boundaries, with automatic M-PML when a solid layer (the cortex) crosses them. Optional transversely isotropic cortex (`anisotropic_bone=True`, off by default). Optional nonlinear propagation in soft tissue (Westervelt, B/A per tissue; `nonlinear=True`). | `wavesim.ultrasound` |
| **Ultrasound imaging** | Probe with element response and apodisation; plane-wave, focused and synthetic-aperture (STA) transmission; pulse-inversion harmonic imaging (`harmonic=True`); DAS, coherence factor, DMAS and SLSC beamformers; two-layer speed correction; optional per-channel electronic noise (`noise_db`); **Doppler** colour, power and spectral, with blood moving between the shots of the ensemble (with a cardiac-pulse waveform and a vector mode from several plane-wave angles), wall filter and Kasai estimator; PSF, speckle, CNR and gCNR metrics; full matrix capture (FMC) and reconstruction with any subset of transmitters and receivers. | `wavesim.ultrasound` (`transducer`, `scan`, `beamforming`, `doppler`, `quality`, `fmc`) |
| **3D ultrasound** | Same scheme (velocity-stress, 4th order, CPML with automatic M-PML in bone, GSLS, optional anisotropic cortex, interface correction) on a 3D grid, with a tubular tibia phantom and, optionally, statistical bone porosity and roughness (`variability3d`). For domains of a few cm at ≲ 1 MHz. Continuous-wave focused ultrasound with `simulate_focused`: bowl or disc transducer, with one or many elements, and phase correction through bone. **Volume scans** with a matrix probe (`simulate_volume`): plane or diverging waves, focused beams and synthetic aperture, DAS, CF and DMAS, and speckle with a calibrated backscatter level and each tissue's frequency law. | `wavesim.ultrasound.elastic3d`, `focused`, `matrix`, `wavesim.phantoms.limb3d` |
| **Radio and microwaves** (10 MHz-300 GHz) | Maxwell FDTD in both polarizations of the plane (TM and TE) with Gabriel 1996 Cole-Cole tissue models: narrowband (properties at f₀) or **broadband** with a multipole Debye fit (ADE) in a single pulse; optional sub-cell averaging; Numba kernels. Gives the field, penetration, SAR and, with a band, the absorption spectrum of a body. **In 3D** (`MaxwellSolver3D`), a plane wave, a dipole, a coil of one or several turns or a patch near the whole body, with SAR averaged over 10 g and the ICNIRP limits. | `wavesim.em.fdtd_tm`, `fdtd_te`, `fdtd_dispersive`, `fdtd_te_dispersive`, `maxwell3d` |
| **Low frequency** (< 10 MHz) | Quasi-static regime div(σ* ∇φ) = 0 with Gabriel's complex admittivity, ideal electrodes or the **complete electrode model (CEM)**, one-step difference reconstruction or **Gauss-Newton** (Tikhonov, Laplacian, NOSER, TV), **GREIT** trained on each body, multigrid preconditioner (EIT). In 2D there are also **finite elements** on triangles that follow the outline, as a second way of computing it (`calculo: elementos`). **In 3D** (`QuasiStaticSolver3D`), on the whole body: tomography with one or more electrode rings, the field of electrical stimulation in each tissue, ECG and EEG of a dipole, muscle with fibres. | `wavesim.em.quasistatic`, `quasistatic3d`, `fem`, `eit`, `multigrid` |
| **Terahertz, IR, visible, UV** | Light transport: diffusion, ballistic attenuation and **photon Monte Carlo** (MCML/MCX style, Fresnel, optional time resolution, Numba). **In 3D** (`simulate_light`), on the whole body: laser, LED or fibre, and skin detectors with the path and time of flight of the light. | `wavesim.em.optics`, `montecarlo`, `montecarlo3d` |
| **X-rays and gamma** (10 keV-10 MeV) | Beer-Lambert with NIST/ICRU-44 data, tube spectrum with K lines, heel effect and Al/Cu filters; parallel or fan beam (FBP with full rotation or short scan, OS-SART with TV) and cone beam on 3D segments or the whole body (2D radiograph and FDK); Monte Carlo scatter (Compton with S(x,Z), Rayleigh) and its correction in CT (`scatter_correction`), both in the 2D slice and in the cone beam, with an anti-scatter grid, and in the slice also with a deterministic first-order estimator that is not the generating Monte Carlo; detector with MTF and noise; beam hardening, Poisson noise. | `wavesim.em.xray`, `fanbeam`, `conebeam`, `xray_scatter`, `xray_first_order`, `cone_scatter`, `xray_detector` |
| **Radiotherapy and nuclear medicine** | 3D Monte Carlo of photons, electrons, positrons and protons with coupled transport, in the whole body: linac beams with a wedge and a leaf collimator that shapes itself to the target and delivers several segments to spare an organ, intensity modulation with an optimiser that meets per-organ goals, biological dose (EQD2), spread-out proton peaks, 22 radionuclides in an organ or in seeds; organ doses and histograms. | `wavesim.particles` |
| **Magnetic resonance** | Two engines: analytic signal equations (default, instantaneous) or **spatial Bloch** (`engine="bloch"`) with isochromats: fat chemical shift, susceptibility B0 field, T2*, surface coil and k-space noise; Cartesian, radial, spiral or echo-planar readout, with off-resonance correction for radial and spiral; breathing and other motion, flowing blood with a parabolic profile and its velocity by phase contrast. T1, T2, PD-FS, STIR, GRE, UTE and DWI sequences, with an ADC map from two diffusion weightings and, on request, perfusion (IVIM), kurtosis and the fibre direction of muscle. **In 3D** (`mri_volume`), on the whole body: multi-slice with a selective pulse, with or without cross-talk between neighbours, or a volume with two phase encodings, in any orientation, with the three-dimensional dipole field of susceptibility. | `wavesim.mri` |
| **Heating** | Heat deposited by ultrasound (what the viscoelastic model itself dissipates, P and S waves) and microwaves (SAR), Pennes equation with per-tissue perfusion, in 2D and 3D, CEM43 thermal dose, perfusion that responds to temperature, Arrhenius coagulation per tissue, boiling and charring, and the ultrasound mechanical index. | `wavesim.thermal` |

### Tissues

Skin, fat, muscle, blood, cortical bone, trabecular bone, yellow marrow,
haematoma, oedematous marrow, soft callus, water/gel and air. Each one has acoustic,
elastic, dielectric, X-ray, optical and MR properties (`wavesim/materials/`).

### Fracture phantoms

`wavesim.phantoms` generates longitudinal slices (tibia, forearm, thigh) and
cross-sections (leg with tibia and fibula, forearm with radius and ulna,
thigh). They include:

- rough interfaces (skin, periosteum, endosteum) and internal heterogeneity;
- transverse, oblique, hairline, comminuted, incomplete and displaced
  fractures (cortical step);
- **internal** fractures that do not open the cortex facing the probe:
  intracortical cracks, fractures of the far cortex, trabecular bone bruise
  (microfractures and oedema, `tibia_metafisis` preset) and stress fractures
  with periosteal or endosteal reaction;
- crack with a rough surface, periosteal haematoma and marrow oedema;
- **healing** (`with_healing(fracture, weeks)`): the haematoma turns into soft
  callus, which ossifies from its ends towards the crack, and a second callus of
  half the thickness grows inside the canal; past week 16 remodeling resorbs both
  (37 % left after a year, 14 % after two) and the canal opens up again. The
  timeline and the callus properties are estimates;
- **body types** (`BODY_TYPES`: thin, normal, overweight, obese, muscular,
  osteoporotic elderly) that scale skin, fat, muscle and bone within published
  ranges; the datasets draw them at random;
- ground-truth mask of the fracture (for segmentation);
- an optional **realistic mode** (`realism="realista"`, see below): porous
  bone, trabecular network, fractal roughness, fasciae and periosteum.

The same seed produces the same anatomy at any resolution, so modalities can
be compared on the same "patient".

## Installation

```bash
pip install -e ".[dev]"         # numpy, matplotlib (+ pytest for the tests)
pip install -e ".[dev,fast]"    # plus Numba: ultrasound ~5x faster per thread, CT ~40x
pip install -e ".[dev,fast,gpu]"  # plus pyopencl, to use the graphics card
pip install -e ".[dev,fast,ml]"   # plus PyTorch, to train the neural network
```

**Optional fast backend (Numba).** The elastic, Maxwell and Bloch solvers, the
Monte Carlo codes and the X-ray projectors default to `backend="auto"`: fused,
parallel Numba kernels if Numba is installed, NumPy otherwise. Both give the
same result (the tests compare them). `backend="numpy"` forces the reference
implementation; `backend="numba"` fails with a clear error if Numba is missing.
The elastic kernels are float32 only. The first run compiles the kernels (a few
seconds, then cached) and the number of threads is set with
`NUMBA_NUM_THREADS`. On Linux, wavesim makes waiting threads go to sleep soon
(`GOMP_SPINCOUNT=1000`, unless you have set it): with other programs running,
OpenMP's busy waiting can slow each step down by up to 100 times.

**Optional graphics card (OpenCL).** 2D and 3D ultrasound (waves, B-mode images and
full-matrix capture), the cone beam and the dose accept `backend="gpu"`
(`calculo: grafica` in the language). Results match the CPU (2D to 2·10⁻⁶ of the
maximum, 3D to 2·10⁻⁶), but this has only been tested with an OpenCL that runs on
the processor, where it is no faster than Numba (×0.5-1.2). Whether it is faster on
a real card is not known: `python benchmarks/gpu_timing.py` times it on yours
([details](docs/validacion/gpu.md)).

**Optional neural network (PyTorch).** `wavesim.datasets.train` trains a classifier
("is there a fracture?") or a small U-Net ("where?") on the datasets that
`generate_dataset` writes, and reports sensitivity by type of fracture on samples
it has not seen. Everything except the network (reading, splitting, metrics) works
without PyTorch. The results are on synthetic images only
([what it measures and what it does not](docs/validacion/red_neuronal.md)).

## Quick start

### The application

```bash
wavesim app my_scenes      # opens in the browser; nothing leaves your computer
```

![The application](docs/img/app_principal.png)

Build a simulation with forms or by typing it, see the set-up before running
anything, and explore the results. A console inside the window takes scene
commands or Python on the same variables, and an optional assistant writes and
runs scenes from a plain-language request (Anthropic, any OpenAI-compatible
service, or a local model). Guide: [`docs/aplicacion.md`](docs/aplicacion.md).

### The scene language

Everything is a small text file that defines the components and the simulations:

```onda
cuerpo pierna {                       # the body
  anatomia: tibia
  fractura { tipo: desplazada, escalon: 1.5 mm }
}
ecografia eco { cuerpo: pierna, frecuencia: 3 MHz }
resonancia rm { cuerpo: pierna, secuencia: STIR }
mostrar pierna, eco, rm
```

```bash
wavesim ejecutar scene.onda      # run it from the terminal
wavesim ejemplos                 # twenty-eight ready-made scenes
wavesim ayuda ecografia          # every parameter of an instruction
```

Units are part of the language, scenes are checked before computing anything,
and there are variables, functions, loops and sweeps. Guide:
[`docs/lenguaje.md`](docs/lenguaje.md); every instruction:
[`docs/referencia.md`](docs/referencia.md). The language, the interface and
their guides are in Spanish.

### From Python

```python
from wavesim.phantoms import longitudinal_limb, Fracture
from wavesim.ultrasound import simulate_bmode
from wavesim.em import xray
from wavesim.mri import mri_scan

# Tibia with a fracture displaced by 1 mm
p = longitudinal_limb("tibia", Fracture(displacement=1e-3), width=24e-3, depth=22e-3, dx=0.06e-3)

echo = simulate_bmode(p, f0=3e6, angles=(-8, 0, 8))          # ultrasound (1-2 min)
ct = xray.ct_scan(p.replace_tissue("water", "air"))           # CT (seconds)
mr = mri_scan(p.replace_tissue("water", "air"), "STIR")       # MRI (instantaneous)
```

## Examples

Each script saves its figures to `outputs/`:

| Script | What it shows |
|---|---|
| `examples/01_fantomas.py` | Anatomies and every fracture type |
| `examples/02_propagacion_ultrasonido.py` | Animation of the pulse crossing the fractured tibia and peak-pressure map (penetration and acoustic shadow) |
| `examples/03_ecografia_fractura.py` | B-mode ultrasound: healthy, displaced fracture and hairline crack |
| `examples/04_espectro_penetracion.py` | Penetration across the whole spectrum and loss table for crossing the forearm |
| `examples/05_microondas.py` | Electric field and SAR from 128 MHz to 10 GHz, and the change caused by the fracture |
| `examples/06_rayos_x_tac.py` | Transverse and longitudinal CT, and radiograph |
| `examples/07_resonancia.py` | The same leg with six MRI sequences |
| `examples/08_luz.py` | Light from 450 to 1450 nm through the forearm |
| `examples/09_generar_dataset.py` | Labelled dataset to train a neural network |
| `examples/10_impedancia_eit.py` | EIT of a leg at 50 kHz with 16 electrodes: potential and current density, healthy vs fractured, change in boundary voltages and difference reconstruction |
| `examples/11_fracturas_internas_baja_frecuencia.py` | Does low-frequency ultrasound (0.25-1 MHz) see the internal fractures that imaging misses? Through-transmission across the leg and axial transmission along the cortex, in normal and obese bodies (`--procesos N` to parallelise; ~8 min with 4) |
| `examples/12_realismo.py` | Basic vs realistic phantom (porous bone, trabeculae, fasciae) in ultrasound, CT and MRI, in a healthy adult and an osteoporotic elderly person |
| `examples/13_luz_montecarlo.py` | Light in the forearm at 800 nm: photon Monte Carlo vs diffusion (diffusion fails near the illuminated skin and at boundaries) |
| `examples/14_rm_artefactos.py` | MRI of the leg with the spatial Bloch simulator: fat chemical shift and susceptibility B0 field, without and with artefacts |
| `examples/15_consolidacion.py` | The same fracture at 1, 4, 8 and 16 weeks in ultrasound (with electronic noise) and CT: from haematoma to bony callus |
| `examples/16_entrenar_red.py` | Trains a classifier or a segmenter (PyTorch) on a generated dataset and measures it on samples it has not seen |

### Main result: what gets through a ~47 mm forearm?

Output of `04_espectro_penetracion.py`: intensity loss when crossing the
whole forearm at normal incidence, surrounded by water. For radio and
microwaves the reflections are computed coherently (transfer matrix: layers
thinner than λ interfere); for ultrasound they are summed per interface (the
broadband pulse averages out the interference).

| Wave | Loss | Comment |
|---|---|---|
| Ultrasound 1 MHz / 5 MHz | 15 / 42 dB | Gets through, but bone reflects and attenuates strongly; this is why ultrasound images see the bone surface and leave a shadow below it |
| MRI RF 64 MHz | 3 dB | Penetrates (which is why MRI works), but λ in tissue ≈ 50 cm: gives no resolution on its own |
| Microwaves 915 MHz / 2.45 GHz | 9 / 21 dB | Penetrate a few cm; λ ≈ 1.8 cm in muscle at 2.45 GHz: very poor resolution |
| mm-waves 60 GHz | 650 dB | Absorbed in the skin |
| Terahertz 1 THz | ~1900 dB | Water absorbs it within ~50 µm |
| Near infrared 800 nm | 79 dB (diffuse) | Some light gets through, but fully diffuse: no photon arrives undeviated |
| Green light 530 nm | 460 dB | Absorbed by haemoglobin |
| UV 300 nm | > 3000 dB | Does not get past the epidermis |
| X-rays 60 keV | 5 dB | Gets through with bone/soft-tissue contrast: the standard tool for fractures |
| Gamma 662 keV | 2 dB | Gets through with almost no contrast |

### Ultrasound image of the fracture

![B-mode ultrasound](docs/img/03_ecografia.png)

3 MHz linear probe (λ ≈ 0.5 mm) over the tibia. The displaced fracture (1 mm
step) is clearly visible: a mean change of 10.0 dB in the region. The 0.15 mm
hairline crack is barely distinguishable (4.5 dB) because it is thinner than
λ/3, as in clinical practice. The marrow oedema is not visible: it lies in the
acoustic shadow of the bone.

![Pulse propagation](docs/img/02_propagacion.png)

Pulse propagation (frames from `02_propagacion.gif`): reflection at the bone
surface, splitting of the wavefront at the fracture step, faster transmission
along the cortex and scattering by the microstructure.

### X-rays, CT and MRI

![CT and radiograph](docs/img/06_rayos_x.png)

![MRI](docs/img/07_resonancia.png)

MRI sees the fracture mainly through the oedema and haematoma (bright in STIR
and fat-saturated PD). With microwaves (`05_microondas.py`), the fracture with
its oedema and haematoma changes the field by a median of 1.5 dB at 2.45 GHz,
but with centimetre resolution.

![Penetration across the spectrum](docs/img/04_penetracion.png)

### Internal fractures: do low frequencies see them?

![Detection of internal fractures](docs/img/11_resumen.png)

`11_fracturas_internas_baja_frecuencia.py` compares ultrasound imaging
(3 MHz) with two low-frequency ultrasound techniques (0.25, 0.5 and 1 MHz):
through-transmission across the leg (TT) and axial transmission along the
cortex (AT, the technique used in bone ultrasonometry). To avoid confusing the
fracture with anatomical differences, the index D subtracts the difference
between two healthy legs from the change caused by the fracture
(D ≥ 6 dB = detectable).

| Lesion | Imaging at 3 MHz | Low frequency |
|---|---|---|
| Fracture displaced 1 mm (control) | yes (D ≈ +12 dB) | yes with AT (+8 to +12 dB) |
| Intracortical crack or far-cortex crack | no | no (D between −2 and −21 dB) |
| Stress fracture with endosteal reaction | no | **yes with TT** (+7 to +9 dB): the signal arrives ~0.45 µs earlier |
| Bone bruise (trabecular oedema) | no | doubtful with TT (+4 to +6 dB) |

Figures for the normal body. In the obese body, AT at 0.25 MHz gives
D ≈ +2 dB for the superficial crack and +3 dB for the intracortical crack
(doubtful), and only at that frequency (D < 0 at 0.5 and 1 MHz); with a single
pair of healthy reference legs that is not enough to count as detection.

Conclusion: no technique distinguishes the internal **crack** itself, because
it is 0.1-0.3 mm wide, much smaller than the wavelength (6 mm at 0.25 MHz),
and scatters almost nothing. What low frequencies do see is the **bone's
reaction**: the endosteal thickening of a stress fracture changes the time of
flight through the whole bone. In practice, thickness differences between
people also change that time, so the measurement would need to be compared
with the other leg or swept along the bone. In an obese body the wave guided
by the cortex (AT) no longer separates from the direct wave at low frequency.
Limits: 2D slice (the real tibia is a tube), isotropic, non-porous bone,
noise-free simulation.

### How many transmitters and receivers does a portable device need?

[docs/estudio_emisores_receptores.md](docs/estudio_emisores_receptores.md)
(`benchmarks/estudio_emisores_receptores.py`, 893 simulations with electronic
noise and different healthy legs as negatives) compares everything from a
single transducer up to a 32 × 32 probe. In 3 MHz imaging, detection of a
displaced fracture grows with transmitters × receivers (in the normal body, AUC
0.37 with 1 × 1, 0.72 with 8 × 8 and 0.95 with 16 × 16), and firing all
elements at once gives the best return per channel. In axial transmission at
0.5-1 MHz, one receiver per transmitter is enough with good electronics (AUC
0.79-0.94); more receivers only add robustness to noise, and the technique is
not reliable in the obese body. Among the subtle lesions, the only one with a signal
in both bodies is the stress fracture, in through-transmission. With 18 healthy legs vs 8-9
of each lesion these are trends, not sensitivity figures.

### Realistic mode: porous bone, trabeculae and fasciae

![Basic vs realistic phantom](docs/img/12_realismo.png)

`longitudinal_limb(..., realism="realista")` and `cross_section_limb(..., realism="realista")`
add to the layered phantom:

- **cortical porosity**: 5 % Haversian canals in the healthy adult and ~18 %,
  with cavities and endocortical trabecularisation, in `anciano_osteoporotico`;
- an explicit **trabecular network** (BV/TV, thickness, orientation and
  perforation);
- **fine self-affine roughness** (power-law spectrum) on periosteum, endosteum
  and fractures;
- **fasciae, fat septa, perimysium and periosteum**.

What the grid resolves is drawn explicitly; the rest is kept as a pore
fraction per cell, with the same mean density. Each physics uses its own
mixing rule: linear (density, X-rays, optics and MRI), Maxwell Garnett
(dielectric) and Hashin-Shtrikman (elasticity). By default (`realism=None`)
the phantom is the usual one; the datasets use the realistic mode.

In `12_realismo.py`:
- **ultrasound**: the fasciae produce echoes in the fat (+17.5 dB) and the
  porous cortex replaces clean reverberations with diffuse speckle;
- **CT**: in the elderly person the cortex drops by ~300 HU and its standard
  deviation goes from 146 to 657 HU;
- **MRI**: the porous cortex of the elderly person brightens in T1 (from 0.18
  to 0.63 relative to muscle).

The fascia and periosteum properties are estimates. Bone is isotropic by
default; the transversely isotropic cortex (Rho 1996 tensor, see
`docs/validacion/anisotropia.md`) is enabled with `anisotropic_bone=True`.

### Electrical impedance (low frequency)

At 50 kHz the current crosses the leg without difficulty, but the resolution
is ~1 cm. In `10_impedancia_eit.py` the fracture haematoma changes some
boundary voltages by up to ~40 % (~13 % of the maximum voltage), and the
one-step reconstruction locates it with an error of ~6 mm (7.2 mm in the
validation; Gauss-Newton with a Laplacian prior brings it down to 2-4 mm, with
a single noise realisation). It can detect and roughly locate, not see the
crack. The complete electrode model (`contact_impedance`) includes the contact
impedance, but with the phantom's skin the contact barely changes the image.
See `docs/validacion/eit.md`.

In 3D, `impedancia_3d` places the electrodes on the whole body. With two rings around
the chest, a ball of blood 3 cm in radius inside the lung lands about 2 mm from its
place (without noise). See `docs/validacion/impedancia3d.md`.

`ecografia_3d` rests a matrix probe on the skin and gives an image that can be cut in any
direction, also parallel to the skin. A 3 mm break in the tibia shows as a gap in the echo
of the bone. See `docs/validacion/ecografia3d.md`.

`microondas_3d` gives the power that the body absorbs from a distant transmitter or from
an antenna near the skin: a dipole, a loop of one or several turns (the coil's inductance lands within 3-15 % of the
Grover and Mohan formulas) or a patch over its ground plane, with or without a substrate (it resonates 2.8 % below the
Balanis formula in air and 8-10 % below with FR-4, and the probe follows the cosine-squared law within 20 %). Any of
them can carry a `chasis` behind it, a phone's board or an appliance's case: in front of a plate the dipole's
resistance changes by what image theory says, within 0.4 % on a fine mesh; with `pared` the case is hollow, and in
metal it behaves on the outside exactly like the solid box; and with `permitividad` and `conductividad` it is made of a
lossy material, which attenuates within 3-11 % of what the three-layer solution says. `giro` tilts it and `ranura`
cuts openings in it: a slot in a plate resonates within 2-3 % of its complementary dipole, as Babinet requires.
`pieza` puts the board, the battery or the display next to it, and the exposure table says how much of what the antenna
delivers stays in the case, in each part and in the patch's substrate (inside a lossy box the sums close to 0.4 %). A
phone-like antenna of 0.25 W at 900 MHz, 2 cm from the ear, leaves
1.0 W/kg averaged over 10 g, half of the public limit. See `docs/validacion/microondas3d.md`.

## Layout

```
wavesim/
  core/         2D/3D grids, CPML/M-PML absorbing boundaries, signals
  materials/    properties per tissue and per physics (with their sources)
  phantoms/     limb generators, roughness, fractures, 3D tibia, whole body
  ultrasound/   2D/3D elastic solvers, GSLS attenuation, probe, STA, FMC,
                beamformers, image quality metrics, focused ultrasound
  em/           Maxwell FDTD (narrow- and broadband), EIT (CEM, Gauss-Newton,
                multigrid), optics (diffusion and Monte Carlo), X-rays
                (spectrum, fan beam, SART, scatter, detector), spectrum map
  particles/    3D radiation Monte Carlo: beams, radionuclides and dose
  mri/          analytic sequences, spatial Bloch, susceptibility
  thermal.py    tissue heating and thermal dose
  viz/          figures and animations
  datasets/     labelled data generation and neural-network training (optional PyTorch)
  lang/         scene language: parser, components, simulations, examples
  app/          local web application, console and assistant
  cli.py        the `wavesim` command
  analysis.py   fracture visibility metrics
examples/       demonstration scripts
benchmarks/     quantitative and performance validation (writes docs/validacion/)
tests/          physical validation (pytest)
docs/           guides, language reference, comparison and validation results
```

## Validation

`pytest` (1762 tests) compares each solver
with analytic solutions and checks the phantoms and datasets. The scripts in
`benchmarks/` repeat the comparisons at higher resolution and write their
tables to [`docs/validacion/`](docs/validacion/) (one document per topic, with
the measured figures, the references that could not be verified and the
risks). Summary of what was measured:

- **Elastic ultrasound** ([elastico](docs/validacion/elastico.md)): phase
  velocity equal to the scheme's own (1e-6); second-order convergence in R
  and T; water-cortex |R(θ)| ≤ 0.7 % up to 22° and critical angle within
  ±0.15°; S0/A0 Lamb waves within ≤ 2 % of Rayleigh-Lamb (free plate and in
  water). Out of tolerance: |R| of 4-5 % at the 28-53° and 59-70° edges and
  9-17 % near the critical angles (a limitation of the finite set-up; it does
  not change with the grid).
- **Attenuation** ([atenuacion](docs/validacion/atenuacion.md)): error against
  the α₀·f^y law < 3 % in [0.5, 1.8]·f₀ with 2 mechanisms (y from 1 to 2);
  14 % to 97 % with 1 mechanism. Cost of 2 mechanisms: ×1.5.
- **Anisotropy** ([anisotropia](docs/validacion/anisotropia.md)): qP and qSV
  velocities against Christoffel within ≤ 0.1 %.
- **Nonlinearity** ([no_lineal](docs/validacion/no_lineal.md)): 2nd harmonic
  within 0.9 % of Fubini up to 60 % of the shock distance and within 0.7 % of
  the solution with attenuation up to 6 cm; 1 MPa focused beam through layers
  within 5 % of k-Wave with 15 cells per wavelength and 1.5 % with 30. In 3D with
  16 cells, 2nd harmonic within 1.5 % from the focus on and within 7 % near the
  emitter, where it is still weak.
- **Heating** ([termico](docs/validacion/termico.md)): ultrasound heat within 1 %
  of the net energy flux (in bone too, with S waves); Pennes equation within
  0.3 % of three exact solutions, within 1 % in 3D and within 0.03 % of FiPy (with muscle coagulation;
  [cruzada_termico](docs/validacion/cruzada_termico.md)). The skin and fat coagulation is only checked against its
  formula, not against measurements.
- **Stability** ([estabilidad](docs/validacion/estabilidad.md)): a cortex
  crossing the CPML no longer grows over 40 000 steps (automatic M-PML, in the bone
  only); the price is a −28 dB (amplitude) reflection inside the bone, larger in 3D.
  Next to the skin the layer changes the signal by less than −50 dB.
- **3D** ([elastico3d](docs/validacion/elastico3d.md)): velocities ≤ 0.4 %,
  equivalence with extruded 2D to ~1e-6 and oblique reflection within 0.8 %.
- **Doppler** ([doppler](docs/validacion/doppler.md)): the measured velocity follows the cosine of the angle between
  beam and blood with a 4 % shortfall, reads zero at 90°, and wraps exactly where the Nyquist velocity says in the four
  pulse repetition frequencies tested. Over the heartbeat the axial velocity follows the waveform within 0.003 m/s
  (an ensemble at four phases), and the vector mode recovers the axial component within 1-5 % and the lateral one
  within 0.01-0.03 m/s at 0.3 m/s with two angles of ±15°.
- **Volume scans** ([ecografia3d](docs/validacion/ecografia3d.md)): a point lands within 0.05 mm and is
  up to 9 % wider than an ideal one (16 % with synthetic aperture); the speckle's backscatter coefficient is 1.01 ± 0.04 times the
  Born one.
- **Focused ultrasound** ([ultrasonido_focalizado](docs/validacion/ultrasonido_focalizado.md)):
  focus in water within 0.4 % of the Rayleigh integral and, behind a bone
  plate, within 0.3 % of the exact solution. The mechanical index (`indice_mecanico`, warning at 1.9) is only
  checked against its formula.
- **Radiation** ([particulas](docs/validacion/particulas.md)): total energy within 0.5 % of Geant4 for
  photons and electrons and within 1 % for protons; proton range within 0.3 mm.
- **Whole body** ([cuerpo_entero](docs/validacion/cuerpo_entero.md)): 1.72 m and 70.7 kg against the 1.76 m and
  73 kg of the ICRP reference man; organ masses in a table, with the ones that do not match. With `edad` and
  `sexo`, the twelve reference persons come out with their height and muscle, mass within 1.1 % and organs
  within 3 % (7 % for the newborn's brain).
- **Ultrasound imaging** ([imagen_ultrasonido](docs/validacion/imagen_ultrasonido.md)):
  lateral FWHM within 13 % of theory; axial FWHM of a point scatterer within −2 to
  +5 % of theory once it is treated as the line it is in 2D (+6 to +13 % otherwise);
  speckle SNR 1.85 vs 1.91.
- **Maxwell** ([maxwell](docs/validacion/maxwell.md)): Debye fit ≤ 0.7 %
  against Gabriel (0.1-10 GHz); β and α in muscle and fat within ≤ 0.23 % and
  ≤ 1.6 %; multilayer slab within ≤ 0.11 dB (narrowband) and ≤ 0.31 dB
  (broadband, dx 0.125 mm); cylinder against 2D Mie within 1.7-3.3 % with
  15-20 points per wavelength and sub-cell averaging. With the field in the
  plane (TE mode), the slab stays within 0.09 dB and the cylinder is at 9.3 %
  inside and 5.3 % outside with 20 points per wavelength; the in-plane dipole
  gives the exact cosine pattern and the loop radiates evenly in the plane,
  both conserving power within 0.5 %. The same mode in broadband (one pulse):
  slab within 0.03 dB and 0.6°, the forearm within 1 % of the narrowband field
  and 0.25 % of its absorbed power, and the muscle cylinder at 6-9 % inside and
  5-6 % outside from 0.5 to 3 GHz. In 3D
  ([microondas3d](docs/validacion/microondas3d.md)), a muscle sphere absorbs 4-17 % more than Mie
  (40 to 10 cells of radius), and the whole body resonates at 70 MHz.
- **Optics** ([optica](docs/validacion/optica.md)): Monte Carlo against van de
  Hulst (R and T within ≤ 1.6 σ), exact Fresnel (1e-7) and ballistic
  attenuation (≤ 1.2 σ); against diffusion, ±1.5 % in μ_eff, 1-3 % in fluence
  from the first millimetre on, and 34 % more in the illuminated skin; a circle (smoothed
  normal) within 1 % of the exact solution, and splitting photons by importance within 1 % of 10⁷
  plain photons in a 70 mm slab.
  In 3D ([optica3d](docs/validacion/optica3d.md)), what each tissue of a forearm
  absorbs matches MCX within ≤ 0.0005 of the light.
- **X-rays** ([rayos_x](docs/validacion/rayos_x.md)): fan beam equal to
  parallel beam in FBP, also with a short scan (207°, 42 % fewer views); OS-SART
  beats FBP by 25-32 % with 30-60 views; HVL against SpekPy within 0.2 % on average
  (0.7 % at worst) in 14 spectra left out of the fit.
- **MRI** ([rm](docs/validacion/rm.md)): the spatial Bloch engine reproduces
  the signal equations to 1e-11 or better; chemical shift and the field of a
  cylinder (≤ 0.7 % with B0 aligned with the grid) against the exact solution. The 3D
  engine matches the 2D one on an extruded object.
- **EIT** ([eit](docs/validacion/eit.md)): CEM against the Fourier series
  within ≤ 1.5 %; Gauss-Newton locates an inclusion in a disc within
  0.08-0.33 mm (Laplacian, TV, Tikhonov; 0.15-0.6 mm at other sizes and noise levels); GREIT, trained on each body, lands
  2.2 mm from a leg fracture over 20 noise draws; multigrid takes the solver from 922
  to 13-16 iterations ([rendimiento_em](docs/validacion/rendimiento_em.md)).
  In 3D ([impedancia3d](docs/validacion/impedancia3d.md)), electrodes and dipoles on a ball
  match the exact solution within 2.6 % with 2 mm cells, and the field of stimulation in the brain is
  0.16-0.19 V/m per mA (95th percentile), against 0.14 ± 0.02 measured in patients.
- **Materials**: the dielectric model reproduces the Gabriel/IT'IS reference
  values at 1 GHz (< 1 %); X-ray attenuation reproduces that of
  every element in the NIST tables from 10 keV to 1 MeV (≤ 0.4 %).

Besides the analytic solutions, every modality has been compared with at
least one reference simulator (see the next section).

## Comparison with other simulators

[docs/comparativa_simuladores.md](docs/comparativa_simuladores.md) compares
wavesim with the reference simulators of each modality: k-Wave, SimSonic,
Field II, openEMS, Meep, gprMax, MCX, GATE, ASTRA, KomaMRI, JEMRIS, EIDORS and
the XCAT/Virtual Population phantoms. It explains what each one does better,
when to use another tool instead of wavesim and how to validate against them,
with a table of closed and open gaps.

**Direct cross-validation** (each tool run here on the CPU, in a separate
environment; they are not project dependencies; details in
`docs/validacion/cruzada_*.md`):

| Modality | Reference | Measured agreement |
|---|---|---|
| Ultrasound | k-Wave, Devito | waveform 0.6-1.7 % (delay removed); 2nd harmonic ≤ 1.5 %; R and T ≤ 0.28 %; attenuation ±1.1 %; water-bone \|R\| at 45° within 0.1-0.7 % of the analytic value |
| 3D elastic ultrasound | Devito (same scheme, written differently) | [point force in a solid and water-solid interface](docs/validacion/cruzada_elastico3d.md): without the interface correction, ≤ 0.18 % of the peak; the correction changes the traces by 0.3-2 %. Same discretisation, so it checks the implementation, not the scheme |
| 3D transcranial ultrasound | k-Wave, OptimUS (and 9 others) | [international benchmark](docs/validacion/cruzada_transcraneal.md): 1-3 % with flat layers, 7 % with curved layers, 17 % with a piece of real skull, where the others differ by 5-20 % among themselves |
| Volume scan | k-Wave | 144 channels: correlation 0.9956; image within 2.9 % |
| Maxwell | gprMax | slab 0.013 dB; leg: field 0.04-0.6 %, SAR 0.13-1.2 %; dipole and flat phantom in 3D ≤ 0.02 % |
| Light | MCML, MCX | totals ≤ 0.15 %; profiles ≤ 2.5 %. In 3D, a forearm against MCX: ≤ 0.1 % |
| X-rays | ASTRA, SpekPy, Geant4, XCIST | projector ≤ 0.4 %; HVL 0.2 % on average; scatter within 1.6-3.5 % of Geant4 (XCIST uses a generic kernel and does not agree) |
| MRI | MRzeroCore, Sycomore | complex signal of six sequences to one part per million; shaped pulse 0.3 % |
| EIT | pyEIT | voltage change 0.5 %; position 0-0.9 mm |

The `tests/test_cross_*.py` tests compare wavesim with stored results from
those tools, without needing to install them.

## Data accuracy and limitations

- **Sources**: the tables come from the literature, and
  [propiedades](docs/validacion/propiedades.md) compares them one by one with open-access
  measurements, with version 5.0 of the IT'IS database (density, sound, heat, water, MRI
  and X-ray composition) and with the OMLC spectra. The **absorption of light** by
  haemoglobin, water and lipid is the OMLC spectrum (within 3 %, lipid up to 1100 nm only,
  with rough points beyond), but its **scattering** and the composition of each tissue
  are representative and differ by a factor of two between people and studies. The
  **MRI** data for oedema, haematoma and skin are representative, and IT'IS has no
  relaxation times for skin, fat, bone, lung, kidney, digestive tract, lens, vitreous
  or bile. Where wavesim keeps a value that differs from IT'IS (the attenuation of
  muscle, fat, cartilage, grey matter, lung and lens; T1 and T2 of muscle, liver, brain
  and yellow marrow) it follows the sources cited in propiedades (for attenuation,
  ex vivo measurements and Duck), not the average of IT'IS. Between
  people, sound speed varies by 5 % and attenuation by up to 50 %.
- **Whole body**: the anatomy is [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/)
  (© The Database Center for Life Science, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) in 2 mm
  cells: one adult man of 1.72 m and 70.7 kg. `edad` and `sexo` give the ICRP 89
  reference person, newborn to adult, with its height, mass, proportions, muscle
  and the mass of each organ (uterus, ovaries and breasts in a woman), and size,
  fat and proportions can also be set by hand (`estatura`, `anchura`, `grasa`,
  `piernas`, `cabeza`, `mamas`). The shapes are still one man's: the woman's pelvis
  is his, a child's bones have no growth cartilage and its tissues take adult
  properties. Skin is one cell thick and weighs too much (214 g in the newborn
  against a reference of 175). Muscles, thyroid and lung were incomplete and had
  to be inferred.
- **Attenuation**: with 2 mechanisms (default) the error is < 3 % in the pulse
  band (±0.5-1.8 f₀); for very broadband pulses use `n_mechanisms=3`. With
  1 mechanism, the previous default, it reaches ~14 %. With `y = 2` and very
  high losses the error rises to 3.7 % (2 mechanisms).
- **2D**: scattering and diffraction by a 3D object are not identical to those
  of a slice (a point source is an infinite line: amplitude decays as d^-1.9
  instead of d^-3 in axial transmission). The 3D solver handles this, but only
  for small domains (~40 Mcell·step/s per thread, ~130 with 4), and bone only has
  statistical porosity and roughness (cell by cell), not drawn pores. The
  "radiograph" of a 2D slice is a 1D profile; the useful 2D X-ray image is CT.
  For a real radiograph use the cone beam (`radiografia_3d` in the language,
  `conebeam.radiograph` in Python).
- **Ultrasound**: soft tissue as a fluid; nonlinearity is optional, for pulses in
  soft tissue only, and does not resolve shocks; ideal probe except for the
  element response. Volume scans run at 1-2 MHz because the time grows with the fourth power
  of the frequency, and every emission is a whole simulation. How fast speckle grows with
  frequency has only been measured in people for liver, kidney and fat; in 2D its level is not
  the measured one, which is a 3D quantity. Doppler moves the blood speckle rather than solving the fluid: no eddies,
  no harmonic or contrast-bubble Doppler, and the heartbeat is a typical waveform (not measured, no vessel wall
  motion) that is seen one ensemble per phase, not as a continuous spectrogram; the ensemble is plane waves, one per
  angle ([doppler](docs/validacion/doppler.md)). No beamforming variant clearly
  improves the visibility of the 0.15 mm crack (without electronic noise or an
  observer). The absorbing layer reflects, inside bone, −28 dB (amplitude) in 2D and between
  −17 and −20 in 3D, which matters for waves guided along it
  ([estabilidad](docs/validacion/estabilidad.md)). Cortical anisotropy is only
  grid-aligned: ignoring an axis tilt of 5° changes the speed across the bone by 0.2 %, 10° by 0.7 % and 20° by
  2.5 % ([anisotropia](docs/validacion/anisotropia.md)).
- **Heating**: with a 2D wave, heat does not leave the plane and the rise tends to come
  out high; absorption is taken equal to attenuation. Perfusion rises with temperature and
  stops where tissue coagulates, but how much it rises is approximate. Coagulation uses
  Arrhenius parameters for skin, muscle and fat (the fat ones, from a single modelling paper, are the
  least firm) and the liver's for every other tissue. Past the boiling plateau the vapour
  does not move, and charred tissue (above 200 °C) is only flagged: it conducts as before. Cavitation
  is not simulated: the mechanical index only warns when it passes 1.9. Not checked against
  measurements in people (it is against FiPy).
- **Focused ultrasound**: linear and continuous-wave; the transducer does not reflect
  and each kind of bone has a fixed speed unless variation is asked for (`porosidad_cortical`,
  `porosidad_trabecular`, `rugosidad_hueso`: statistics from cell to cell, not a particular bone; with ±3 % porosity
  the peak pressure in soft tissue changes by 0.03 %, with 0.4 mm of roughness by 0.2-2 %). Behind curved bone, at 6 cells per wavelength,
  the pressure comes out 3-9 % high. Not for treating anyone.
- **Radiation**: with protons, neutrons and nuclear gammas are not followed; no heavy
  ions. The treatment couch can be added (`mesa: verdadero`, it takes 2.8 % away at 6 MV),
  but it is flat and uniform, with no rails or spine support; the collimator defines the
  field and passes the leakage it is given (`fuga: 0.2 %`, spread evenly over the head's
  field). Leaves shape the field to the target (`laminas: 10 mm`) and a wedge tilts the dose
  (`cuna: 10 mm` of copper, about 30°), but both only attenuate: they do not scatter, and each
  leaf edge is straight and vertical. The `objetivo` optimiser shares out the intensity
  among angles and energies picked by hand, delivers step-and-shoot with no moving leaves,
  and ignores the patient breathing or lying differently each day: its limits are what it
  aims for, not a guarantee. Biological dose (`eqd2`) is the linear-quadratic model with 1.1
  for protons, with no overall time or repair between fractions. It must not be used to plan
  a person's treatment.
- **Maxwell**: 2D has both polarizations, narrowband and broadband, but in the one with the field in
  the plane the error on curved surfaces is two to three times the other one's (9 % against 3 % with 20
  cells per wavelength). In 3D, one frequency per run (a band is swept by repeating the run with `para`: a pulsed
  3D solver with Debye poles would need about 770 bytes per cell to store the DFT of three components at 16
  frequencies, and is not built), axis-aligned dipoles, loops (of one or several turns) and
  patches as the
  only antennas, the chassis is a straight box, a rounded-corner one or an elliptical
  section, solid or walled, of perfect metal or of a
  material with few losses (in real metal the current enters far less than one cell), with
  straight slots, the parts inside are solid boxes of one material each, everything snaps to an
  even number of cells, what stays in the device is given as a total per part and not as its heating,
  and bodies 10-20 cells in radius absorb 5-17 % too much (half of it the
  staircase of the surface, half the mesh against the wave). In 2D the broadband plane-wave
  source must sit in a homogeneous region, and the field error outside the bone cylinder
  stays at ~0.8 % with no identified cause.
- **Optics**: the absorption spectra of haemoglobin, water and lipid are those of OMLC, but how much of each a tissue
  holds and its scattering are representative values, and a factor of two between studies is not unusual; the g of some is an assumption
  ([propiedades](docs/validacion/propiedades.md)); the normal of a curved surface comes from the
  smoothed outline, in 2D and in 3D (about 1.5 degrees off in 3D; a circle reflects like a circle, within 1 % of the exact
  solution, where the face normal of the cell, used before, gave 11 % too much and did not improve with `dx`); the leg's
  transmission at 800 nm is 10⁻⁸ in the thickest columns and 10⁻¹¹ at the centre: with 2·10⁶
  photons only the first is measured, and with a large error. Splitting photons by importance
  (`importancia: abajo`, Numba only and in 2D) reaches about 10⁻⁹, with a 19-31 % error when 10⁶ photons
  are launched per run (with 10⁵ it can come out up to 6 times low with a small estimated error; the program warns when the result
  rests on very few photons), but does not reach the centre (it would need an importance jump above its copy cap), and
  warns if it hits the cap, because the result then comes out below the true value with a small
  apparent error.
- **X-rays**: the scatter of the 2D slice extrudes the object along the axis, and without
  `largo` it takes it as infinite, which overestimates the scatter of a short body (+9 % at
  16 cm, +79 % at 8); fluorescence is taken as absorbed on the spot, which with these tissues
  costs 1 % of the energy at worst, and there is no Doppler broadening; the cone-beam scatter stops at the edge
  of the grid; its CT correction uses by default the same Monte Carlo that generates it, which is more
  favourable than real data; the alternative (`correction_estimator="first_order"`, in the language
  `estimador_dispersa: primer_orden`) is a different calculation but leaves out multiple scattering, so it removes
  only 53-66 % of the error (it exists for the 2D slice only and shares the atomic data with the Monte Carlo); neither
  has been compared with a real scanner; the spectrum is fitted to SpekPy, not to measurements.
- **MRI**: motion within a single TR is not included, nor is the heartbeat; the flow profile assumes vessels running
  along the body. Diffusion is applied as attenuation, without gradients; direction only in muscle and no tensor (no
  DTI), and perfusion and kurtosis are averages of healthy adults. EPI distortion shows but is not corrected, and fat
  is not suppressed before it. Ideal spoiling; organ χ ≈ water, except brain, liver, fat and bone, because the
  measurements cannot tell them apart; 2.6-5.5 % error in the B0 field when B0 is oblique to the grid. Compared with
  MRzeroCore, not with KomaMRI or JEMRIS.
- **EIT**: finite elements are 2D only and, on bodies drawn in pixels, no more accurate than finite differences (they
  differ by 10 % in the voltage change caused by a fracture). In 3D the hand-to-foot resistance comes out 20-25 % above
  what is measured in people of the same build (half of it is the body being drawn in 1.5-3 mm voxels), and Numba is
  required. In 2D the GREIT image is blurry (a 4 mm fracture spreads over about 17).
- **Performance**: a 3 MHz, 24×22 mm ultrasound image with 3 angles takes
  ~11 s with Numba and 4 threads (2 mechanisms); ~1.5 min with NumPy. At
  7-10 MHz the grid grows a lot (several minutes or more). The GPU backend has only been measured on the
  processor's OpenCL, where it is not faster than Numba; the speed-up on a real card is unmeasured. Maxwell, MRI,
  optics, impedance, heating and the light and 2D X-ray Monte Carlo do not use the GPU.
- **Neural network**: trained and measured only on synthetic images from the same generator, with no change of
  distribution and no real image. CT: classification AUC 0.97, segmentation Dice 0.80; MRI STIR: classification 100 %,
  which is trivial (one image statistic alone gives AUC 0.98: every fracture has a bright oedema and nothing else is
  bright). One seed, 160 validation samples, 3-16 per type of fracture; bone contusion is not seen on CT. No ultrasound
  dataset has been trained (~1 min per image) ([details](docs/validacion/red_neuronal.md)).
- **Partial cross-validation**: done with k-Wave, Devito, gprMax, MCML, MCX,
  ASTRA, SpekPy, XCIST, pyEIT, Geant4 and MRzeroCore (see above), and with the eleven codes of the
  transcranial benchmark; missing against SimSonic or Field II. The 3D elastic solver is compared with Devito only
  (the same scheme, so a check of the implementation; k-Wave has no elastic solver here). The X-ray scatter does
  not agree with XCIST, which is not a physical reference; it does with Geant4, to 1.6-3.5 %. `ElasticSolver`
  corrects the time part of the numerical dispersion except in nonlinear runs; `ElasticSolver3D` used
  directly does not correct it by default (in 2D, uncorrected, the waveform differs from k-Wave by 6-8 % after a few
  centimetres and by up to 32 % after 40 mm). No peer-reviewed validation.

## Possible next steps

- Complete the cross-validation of elastic ultrasound with a program that does not share its scheme
  (SimSonic or elastic k-Wave): the 3D solver is only compared with Devito, which uses the same discretisation.
- Time the GPU backend on a real card (`python benchmarks/gpu_timing.py`): so far it has only run on the processor's
  OpenCL.
- FEM in 3D EIT, which only pays off for a body given as surfaces rather than voxels.
- Female and child anatomies built from their own images (today the man's is
  deformed to reference measurements).
- Harder datasets for the neural network (lesions that look like a fracture, several scanners, ultrasound) and a test on
  real images, which the project does not have.
