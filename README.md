# Wave-simulator

**English** | [Español](README.es.md)

A simulator of waves travelling through human tissue. It is used to study
whether ultrasound, microwaves, light, X-rays or magnetic resonance can see
inside a limb (specifically, **bone fractures**) and how easily. It can also
generate labelled synthetic images to train a neural network that detects
fractures.

Almost everything is 2D (a slice of the limb), written in Python + NumPy, and
runs on the CPU (Numba optional). Every modality also has a 3D version for small
domains, and there is a whole-body browser app (see "3D and whole-body app").

The code, comments and detailed documents under `docs/` are in Spanish; this
README summarises them in English.

## What it simulates and with which physics

Each kind of wave needs different physics. Using the wrong one gives
meaningless results (for example, solving X-rays as a wave on a grid would
need about 10¹⁰ points per millimetre).

| Modality | Physics | Module |
|---|---|---|
| **Ultrasound** (0.5-15 MHz) | Full elastodynamics: P and S waves, mode conversion in bone, reflection and refraction by impedance, speckle from microstructure, surface roughness. 4th-order FDTD. GSLS viscoelastic attenuation with one weight per mechanism (2 mechanisms by default: error < 2 % against the α₀·f^y law within the pulse band). Fluid-solid interface correction at oblique incidence. CPML boundaries, with automatic M-PML when a solid layer (the cortex) crosses them. Optional transversely isotropic cortex (`anisotropic_bone=True`, off by default). | `wavesim.ultrasound` |
| **Ultrasound imaging** | Probe with element response and apodisation; plane-wave, focused and synthetic-aperture (STA) transmission; DAS, coherence factor, DMAS and SLSC beamformers; two-layer speed correction; PSF, speckle, CNR and gCNR metrics; full matrix capture (FMC) and reconstruction with any subset of transmitters and receivers. | `wavesim.ultrasound` (`transducer`, `scan`, `beamforming`, `quality`, `fmc`) |
| **3D ultrasound** | Same scheme (velocity-stress, 4th order, CPML, GSLS, optional anisotropic cortex, interface correction) on a 3D grid, with a tubular tibia phantom. For domains of a few cm at ≲ 1 MHz. | `wavesim.ultrasound.elastic3d`, `wavesim.phantoms.limb3d` |
| **Radio and microwaves** (10 MHz-300 GHz) | TM-mode Maxwell FDTD with Gabriel 1996 Cole-Cole tissue models: narrowband (properties at f₀) or **broadband** with a multipole Debye fit (ADE) in a single pulse; optional sub-cell averaging; Numba kernels. Gives the field, penetration and SAR. | `wavesim.em.fdtd_tm`, `fdtd_dispersive` |
| **Low frequency** (< 10 MHz) | Quasi-static regime div(σ* ∇φ) = 0 with Gabriel's complex admittivity, ideal electrodes or the **complete electrode model (CEM)**, one-step difference reconstruction or **Gauss-Newton** (Tikhonov, Laplacian, NOSER, TV), multigrid preconditioner (EIT). | `wavesim.em.quasistatic`, `eit`, `multigrid` |
| **Terahertz, IR, visible, UV** | Light transport: diffusion, ballistic attenuation and **photon Monte Carlo** (MCML/MCX style, Fresnel, optional time resolution, Numba). | `wavesim.em.optics`, `montecarlo` |
| **X-rays and gamma** (10 keV-10 MeV) | Beer-Lambert with NIST/ICRU-44 data, tube spectrum with K lines, heel effect and Al/Cu filters; parallel or fan beam (FBP and OS-SART with TV); Monte Carlo scatter (Compton with S(x,Z), Rayleigh); detector with MTF and noise; beam hardening, Poisson noise. | `wavesim.em.xray`, `fanbeam`, `xray_scatter`, `xray_detector` |
| **Magnetic resonance** | Two engines: analytic signal equations (default, instantaneous) or **spatial Bloch** (`engine="bloch"`) with isochromats: fat chemical shift, susceptibility B0 field, T2*, surface coil and k-space noise. T1, T2, PD-FS, STIR, GRE and UTE sequences (UTE analytic only). | `wavesim.mri` |

### Tissues

Skin, fat, muscle, blood, cortical bone, trabecular bone, yellow marrow,
haematoma, oedematous marrow, water/gel and air. Each one has acoustic,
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
- **body types** (`BODY_TYPES`: thin, normal, overweight, obese, muscular,
  osteoporotic elderly) that scale skin, fat, muscle and bone within published
  ranges; the datasets draw them at random;
- **children** (`wavesim.phantoms.pediatric`, 0.5-16 years): age-scaled anatomy, thinner and more porous cortex,
  less mineralised bone matrix (new `mineralization` parameter of the effective medium), thick periosteum, red
  marrow in the young child, the growth plate (physis) and a cartilaginous epiphysis with a secondary ossification centre that grows with age;
  presets `radio_distal_pediatrico`, `tibia_distal_pediatrica` and `tibia_proximal_pediatrica`; paediatric
  fractures (torus/buckle, greenstick, plastic deformation, Salter-Harris I-V, toddler's fracture, subperiosteal
  haematoma). Sources and what is verified: [docs/validacion/pediatrico.md](docs/validacion/pediatrico.md);
- ground-truth mask of the fracture (for segmentation);
- an optional **realistic mode** (`realism="realista"`, see below): porous
  bone, trabecular network, fractal roughness, fasciae and periosteum.

The same seed produces the same anatomy at any resolution, so modalities can
be compared on the same "patient".

## Installation

```bash
pip install -e ".[dev]"         # numpy, matplotlib (+ pytest for the tests)
pip install -e ".[dev,fast]"    # plus Numba: ultrasound ~1.6-3x faster
```

**Optional fast backend (Numba).** The elastic solver defaults to
`backend="auto"`: fused, parallel Numba kernels if Numba is installed, NumPy
otherwise. Both give the same result (the tests compare them).
`backend="numpy"` forces the reference implementation; `backend="numba"`
fails with a clear error if Numba is missing. Float32 only. The first run
compiles the kernels (a few seconds, then cached) and the number of threads
is set with `NUMBA_NUM_THREADS`.

## Quick start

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
| `examples/11_fracturas_internas_baja_frecuencia.py` | Does low-frequency ultrasound (0.25-1 MHz) see the internal fractures that imaging misses? Through-transmission across the leg and axial transmission along the cortex, in normal and obese bodies (`--procesos N` to parallelise; ~30 min) |
| `examples/12_realismo.py` | Basic vs realistic phantom (porous bone, trabeculae, fasciae) in ultrasound, CT and MRI, in a healthy adult and an osteoporotic elderly person |
| `examples/13_luz_montecarlo.py` | Light in the forearm at 800 nm: photon Monte Carlo vs diffusion (diffusion fails near the illuminated skin and at boundaries) |
| `examples/14_rm_artefactos.py` | MRI of the leg with the spatial Bloch simulator: fat chemical shift and susceptibility B0 field, without and with artefacts |
| `examples/15_fantoma_3d.py` | 3D leg phantom (tibia and fibula, displaced oblique fracture): orthogonal slices, projection and 3D view |
| `examples/16_multimodal_3d.py` | The same 3D patient with every 3D modality: ultrasound, radiograph, cone-beam CT, Maxwell SAR, light, MRI and EIT (~70 s, 430 MiB) |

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
step) is clearly visible: a mean change of 10.1 dB in the region. The 0.15 mm
hairline crack is barely distinguishable (4.7 dB) because it is thinner than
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
| Fracture displaced 1 mm (control) | yes (D ≈ +13 dB) | yes with AT (+9 to +14 dB) |
| Intracortical crack or far-cortex crack | no | no (D between −1 and −21 dB) |
| Stress fracture with endosteal reaction | no | **yes with TT** (+7 to +9 dB): the signal arrives ~0.45 µs earlier |
| Bone bruise (trabecular oedema) | no | doubtful with TT (+4 to +6 dB) |

Figures for the normal body. In the obese body, AT at 0.25 MHz gives
D ≈ +8 dB for the superficial crack and the intracortical crack, but only at
that frequency (between +0.4 and −8 dB at 0.5 and 1 MHz) and with a single
pair of healthy reference legs: not enough to count as detection.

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
(`benchmarks/estudio_emisores_receptores.py`, 281 simulations with electronic
noise and different healthy legs as negatives) compares everything from a
single transducer up to a 32 × 32 probe. In 3 MHz imaging, detection of a
displaced fracture grows with transmitters × receivers (AUC 0.38 with 1 × 1,
0.93 with 8 × 8), and firing all elements at once gives the best return per
channel. In axial transmission at 0.5-1 MHz, one transmitter + one receiver is
enough with good electronics (AUC 0.84-0.94); more receivers only add
robustness to noise, and the technique fails in the obese body. Small sample
(6 healthy legs vs 2-3 of each lesion): these are trends, not sensitivity
figures.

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
- **ultrasound**: the fasciae produce echoes in the fat (+17.6 dB) and the
  porous cortex replaces clean reverberations with diffuse speckle;
- **CT**: in the elderly person the cortex drops by ~300 HU and its standard
  deviation goes from 147 to 694 HU;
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
impedance, but with the phantom's skin the contact barely changes the image;
its typical value is unverified. See `docs/validacion/eit.md`.

## Datasets for machine learning

`examples/09_generar_dataset.py` (`wavesim.datasets.generate_dataset`) writes labelled samples (image, mask, label,
fracture kind, severity, bounding box, pixel spacing, seed) for ultrasound, CT and MRI. For ultrasound the label
separates fractures that reflection imaging can see (a crack from the near cortex, periosteal reaction) from internal
ones that it cannot (intracortical, far cortex, bone bruise, endosteal stress): `label_mode="visible"` (default) or
`"present"`, and both flags are stored. `randomize=True` draws a different scanner per sample (2.5-5 MHz, plane
waves, aperture, TGC, gain, dynamic range, channel noise before beamforming, speckle smoothing, edge enhancement,
beamformer sound speed); `save_raw` adds IQ and channel RF. Generation is parallel (`workers=N`), resumable, with
seeds per sample (the result does not depend on `N`) and train/val/test splits by simulated patient. Measured on 4
cores: ~38 s per image at 3 MHz; ~1.0 image/min with `randomize` and 4 workers. Format, visibility measurement,
costs and a PyTorch loading example: [docs/dataset.md](docs/dataset.md). Children: `body="nino"` (or a paediatric
preset) and `age_range`, or `child_fraction` to mix adults and children; each sample stores `age` and
`physis_in_view`, because the normal growth plate is a fracture mimic that also appears in the negatives.
Hard negatives: `mimic_fraction` adds a fracture mimic (nutrient canal, remodelled or healing callus, tendon
insertion) to samples with and without fracture, with `mask_mimic`, `mimic_kind`, `healing` and `hard_negative`
fields; `transverse_fraction` adds short-axis (transverse) views of the same patient, with their own mimics and, in
children, the paediatric fractures that have a cross-section (torus, greenstick, toddler's, subperiosteal haematoma;
not Salter-Harris). Measured against healthy twins, with and without calibrated channel noise,
in [docs/validacion/negativos_dificiles.md](docs/validacion/negativos_dificiles.md).
Sim-to-real gap: `benchmarks/sim_vs_real.py` computes the same image statistics (speckle, grain size, bone echo, shadow,
histogram; `wavesim.datasets.realism_metrics`) on simulated images and on real ones: the open UltraBones100k cadaver
frames (CC BY 4.0; Aixplorer + SL18-5, 62 dB, spatial compounding, as verified in the paper), in vivo shoulder slices
(Zenodo 20283247, CC BY 4.0, `--referencia hombro`), both downloaded at run time, or your own PNGs. The two real sources
differ from each other about as much as the tuned simulation does from either (Fréchet 13 vs 12-17): UltraBones100k has
averaged speckle, the shoulder scanner does not. `scanner_ranges=REAL_LIKE_RANGES` (incoherent plane-wave compounding,
`ScannerParams.compound`) targets the first and `UNSMOOTHED_REAL_RANGES` the second; what remains is mostly the grain
size in mm, set by the lower simulated frequency: [docs/validacion/sim_vs_real.md](docs/validacion/sim_vs_real.md). Compare at
equal framing (`--real-encuadre`): real images put the bone at 17-28 % of the height and the shadow below lowers their
mean gray; the bone and shadow echoes themselves match within 2-3 dB, while the displayed shadow is still weaker in the
forearm. Judge the distance against the patient-disjoint real-real reference that the benchmark prints.

Axial transmission (`--modalidad axial`, `wavesim.datasets.axial.generate_axial_dataset`): raw multichannel traces
`(n_tx, n_rx, nt)` of a portable screening device without imaging (1-2 emitters and 1-8 receivers on the skin along
the bone, 0.5-1 MHz; frequency, geometry, probe placement relative to the fracture, channel noise and per-element
coupling drawn per sample), first-arrival features and labels (`visible` = detectable by this technique; the
criterion agrees 90 % with a measurement against healthy twins). ~6 s per sample with 4 workers. A single absolute
measurement does not detect (AUC 0.53): inter-patient variation hides the fracture delay. `reference=ReferenceProtocol()`
adds the contralateral limb and 2 sections of the same bone (4 times the cost); relative features give AUC 0.62
overall and 0.77-0.92 in adults with normal or thin soft tissue, not in obese, osteoporotic or child patients. Format, labels and
measurements: [docs/dataset.md](docs/dataset.md#transmisión-axial-aparato-de-cribado-sin-imagen) and
[docs/validacion/transmision_axial.md](docs/validacion/transmision_axial.md).

## 3D and whole-body app

Every modality now has a 3D version that reads the same `Phantom3D`
(arrays `(nz, ny, nx)`, x = bone axis, y = lateral, z = depth, probe or source
on top). The 2D code is unchanged.

| Modality | Module | Measured (see the document) |
|---|---|---|
| Phantom (tibia and fibula, every fracture, body types) | `phantoms/limb3d_full.py` (`limb_3d`, `Fracture3D`) | 0.6 M cells in 0.23-0.31 s and ~77 MB at dx = 1 mm; 38 M cells in 2.3-4.1 s and 157-535 MB at 0.25 mm ([fantoma3d](docs/validacion/fantoma3d.md)) |
| Elastic ultrasound, B-mode, matrix probe, FMC | `ultrasound/{elastic3d,transducer3d,beamforming3d,scan3d,fmc3d}.py` | extruded 3D equals 2D to 4e-7 (rf); lateral PSF −7 to −9 % against theory; axial **+12 %** (misses the 10 % target); 60 s of FDTD per emission at 5.5 Mcells ([imagen_ultrasonido3d](docs/validacion/imagen_ultrasonido3d.md)) |
| Maxwell FDTD (TF/SF plane wave, SAR) | `em/fdtd3d.py` | β within +0.4 % and α within +1.2 % at 20 points per wavelength; field of a dielectric sphere against Mie within 3-5 % at 20-30 points per wavelength ([maxwell3d](docs/validacion/maxwell3d.md)) |
| X-rays, cone-beam CT (FDK, OS-SART), 3D scatter | `em/xray3d.py` | trilinear projector against the 2D to 0.1 %; FDK central-plane error ~7 % independent of the cone angle (0-23.6°); extruded FDK against 2D FBP 1.4 % rms ([rayos_x3d](docs/validacion/rayos_x3d.md)) |
| Light (Monte Carlo and diffusion) | `em/optics3d.py` | slabs against MCML within 4e-4 of the incident power (slab transmittance 0.9 % lower) ([optica3d](docs/validacion/optica3d.md)) |
| MRI (susceptibility, arbitrary slices, chemical shift; **3D spatial Bloch** with isochromats, selective RF, GRE/SE, k-space) | `mri/{mri3d,bloch3d}.py` | chemical shift −1.89 px against −1.92 px of the 2D Bloch engine; 3D Bloch: single-voxel SE/GRE within 4e-4 of the signal equation, extruded phantom equals the 2D Bloch to 1e-4, slice profile FWHM within 0.4 % of the 2D engine, 3 ns per isochromat·line·step ([rm3d](docs/validacion/rm3d.md)) |
| EIT (CEM, Jacobian, 3D multigrid, Gauss-Newton) | `em/eit3d.py`, `em/multigrid3d.py` | homogeneous box against the analytic potential, max error 0.15-0.56 %; multigrid keeps COCG at 15-18 iterations from dx 4 to 1 mm (SSOR 48 to 203, 8.5x slower at 1 mm); sphere haematoma located to 4.6 mm (L-curve, 9 mm blocks, 60 dB; Gauss-Newton gives no gain over one step), realistic fracture haematoma 0.2-9 mm with Gauss-Newton (erratic, one case); 2D overestimates a finite haematoma 3.3-4.5 times ([eit3d](docs/validacion/eit3d.md)) |

`examples/16_multimodal_3d.py` studies one 3D leg with a displaced oblique
fracture with all of them at small sizes (about 70 s and 430 MiB in total):

![Same 3D patient, every modality](docs/img/multimodal_3d.png)

### Whole body and browser app

`wavesim/body/` provides the whole body behind the `BodyModel` interface: the
**BodyParts3D** atlas (release 4.0, one adult male of 1.73 m, 2234 meshes
voxelised into the probe frame) or, as a fallback, a parametric body.
`load_body("auto")` uses the atlas if it is in the cache
(`python -m wavesim.body.download`, to `~/.cache/wavesim`, never to the
repository). `load_body()[0].sample(...)` returns a local `Phantom3D` that any
solver above accepts.

```bash
python -m wavesim.app        # local server (127.0.0.1 only), opens the browser
```

You pick a body region, place the probe or source with the mouse, choose the
study (ultrasound, ultrasound transmission, radiograph, CT, microwaves, light,
MRI, EIT), add fractures to the long bones and see the result in its plane
inside the 3D scene. It works offline. See [`docs/app.md`](docs/app.md).

![Whole-body app](docs/img/app_cuerpo.png)

Measured ([atlas](docs/validacion/atlas.md), [tejidos_cuerpo](docs/validacion/tejidos_cuerpo.md)):
a sphere of r = 10 mm voxelised at 0.25 mm gives 4.1845 cm³ against 4.1888
analytic; the body volume is 69.71 L against 69.72 L of the outer mesh; a 6 cm
block with a transverse fracture is voxelised in 1.0-6.3 s (0.5-1.3 GB peak)
for dx between 0.5 and 0.25 mm; the eight app modalities run in 0.2-8.9 s with
minimal parameters (right tibia). The 20 tissues added for the body were checked
against published tables (Gabriel 1996, ICRP 110, Stanisz 2005, Jacques 2013)
through secondary copies, since the primary sites were not reachable: ~45 values
confirmed and ~20 corrected; the acoustic properties, μ/ρ against NIST and the
optics per organ remain unverified.

**Attribution and licence** (the data are not in the repository):
*BodyParts3D, © The Database Center for Life Science licensed under CC
Attribution 4.0 International* (release 4.0, 2013; Mitsuhashi N. et al.,
Nucleic Acids Res. 37:D782-5, 2009). Only code is in the repository; the
derived caches are generated on the user's machine.

## Layout

```
wavesim/
  core/         2D/3D grids, CPML/M-PML absorbing boundaries, signals
  materials/    properties per tissue and per physics (with their sources)
  phantoms/     2D limb generators, roughness, fractures; 3D limb (tibia and
                fibula, every fracture, body types)
  ultrasound/   2D/3D elastic solvers, GSLS attenuation, probe, STA, FMC,
                beamformers, image quality metrics
  em/           Maxwell FDTD (narrow- and broadband), EIT (CEM, Gauss-Newton,
                multigrid), optics (diffusion and Monte Carlo), X-rays
                (spectrum, fan beam, SART, scatter, detector), spectrum map;
                3D: Maxwell, EIT, optics, X-rays and cone-beam CT
  mri/          analytic sequences, spatial Bloch, susceptibility, 3D MRI
  body/         whole body (BodyParts3D atlas, parametric fallback) -> Phantom3D
  app/          browser app (python -m wavesim.app)
  viz/          figures and animations
  datasets/     labelled data generation
  analysis.py   fracture visibility metrics
examples/       demonstration scripts
benchmarks/     quantitative and performance validation (writes docs/validacion/)
tests/          physical validation (pytest)
docs/           comparison with other simulators and validation results
```

## Validation

`pytest` (872 tests, about 6.5 min with 4 Numba threads) compares each solver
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
  the α₀·f^y law ≤ 2 % in [0.5, 1.8]·f₀ with 2 mechanisms (y from 1 to 2);
  14 % to 97 % with 1 mechanism. Cost of 2 mechanisms: ×1.5.
- **Anisotropy** ([anisotropia](docs/validacion/anisotropia.md)): qP and qSV
  velocities against Christoffel within ≤ 0.1 %.
- **Stability** ([estabilidad](docs/validacion/estabilidad.md)): a cortex
  crossing the CPML no longer grows over 40 000 steps (automatic M-PML); the
  price is a −28 dB (amplitude) reflection in bone.
- **3D** ([elastico3d](docs/validacion/elastico3d.md)): velocities ≤ 0.4 %,
  equivalence with extruded 2D to ~1e-6 and oblique reflection within 0.8 %.
- **Nonlinearity** ([no_linealidad](docs/validacion/no_linealidad.md)): second
  harmonic in water against Fubini −0.4 % at 30 points per wavelength (σ = 0.5)
  and against Burgers with attenuation within 0.7 %; extra cost +2-4 % in 2D.
  Tissue harmonic imaging (pulse inversion, `examples/17_armonica.py`) narrows
  the lateral FWHM from 1.48 to 0.90 mm and lowers fat clutter 9 dB, but the
  fracture contrast drops from 14.2 to 10.8 dB.
- **Ultrasound imaging** ([imagen_ultrasonido](docs/validacion/imagen_ultrasonido.md)):
  lateral FWHM within 12 % of theory; axial FWHM of a point scatterer
  **+9 to +17 %** (misses the 10 % target); speckle SNR 1.85 vs 1.91.
- **Maxwell** ([maxwell](docs/validacion/maxwell.md)): Debye fit ≤ 0.7 %
  against Gabriel (0.1-10 GHz); β and α in muscle and fat within ≤ 0.23 % and
  ≤ 1.6 %; multilayer slab within ≤ 0.11 dB (narrowband) and ≤ 0.31 dB
  (broadband, dx 0.125 mm); cylinder against 2D Mie within 1.7-3.3 % with
  15-20 points per wavelength and sub-cell averaging.
- **Optics** ([optica](docs/validacion/optica.md)): Monte Carlo against van de
  Hulst (R and T within ≤ 1.6 σ), exact Fresnel (1e-7) and ballistic
  attenuation (≤ 1.2 σ); against diffusion, ±1.3 % in μ_eff and 27 % more
  fluence in the illuminated skin.
- **X-rays** ([rayos_x](docs/validacion/rayos_x.md)): fan beam equal to
  parallel beam in FBP; OS-SART beats FBP by 25-32 % with 30-60 views;
  spectrum against SpekPy within ±5 % from 80 to 120 kVp, but −6.6 % and
  −5.2 % HVL at 50 and 70 kVp.
- **MRI** ([rm](docs/validacion/rm.md)): the spatial Bloch engine reproduces
  the signal equations to 1e-11 or better; chemical shift and the field of a
  cylinder (≤ 0.7 % with B0 aligned with the grid) against the exact solution.
- **EIT** ([eit](docs/validacion/eit.md)): CEM against the Fourier series
  within ≤ 1.5 %; Gauss-Newton locates an inclusion in a disc within
  0.08-0.33 mm (Laplacian, TV, Tikhonov); multigrid takes the solver from 922
  to 13-16 iterations ([rendimiento_em](docs/validacion/rendimiento_em.md)).
- **Children** ([pediatrico](docs/validacion/pediatrico.md)): sources reached only through search-engine
  abstracts (marked verified/unverified/estimate); the child cortex comes out 12-17 % slower than the adult one
  (consistent with −34 % modulus in Öhman et al. 2011); the normal growth plate changes the image by 9-10 dB
  against the same child without it, more than most fractures; the visibility criterion of the paediatric
  fractures agrees with the measurement in 16/20 cases. Adults are unchanged bit for bit.
- **Tissue values against sources** ([verificacion_valores](docs/validacion/verificacion_valores.md)): ultrasound
  values checked in PubMed, PMC and arXiv (full text, abstract, secondary table or unverified, per value); limb
  tissues fall within published ranges; the isotropic cortex (3500 m/s) is 6-9 % faster than the measured radial
  speed; nutrient canal tilt corrected to 70-85°; contralateral axial-transmission AUC drops from 0.64 to 0.52 with
  the published bilateral asymmetry of the radius.
- **3D** (one document per modality, linked in the table of "3D and whole-body
  app"): each solver is checked against analytic solutions and, on an
  extruded case, against the 2D; the atlas against the volumes of known
  solids.
- **Materials**: the dielectric model reproduces the Gabriel/IT'IS reference
  values at 1 GHz (< 1 %); the X-ray decomposition reproduces the NIST muscle
  table (< 1.5 %).

Besides the analytic solutions, every 2D modality except MRI has been compared
with at least one reference simulator (see the next section). The 3D solvers
have **not** been compared with any external simulator (k-Wave 3D, MCX,
openEMS/Meep, ASTRA, EIDORS, MRiLab...): only with analytic solutions and with
the 2D.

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
| Ultrasound | k-Wave, Devito | R and T ≤ 0.28 %; attenuation ±1.1 %; water-bone \|R\| at 45° within 0.1-0.7 % of the analytic value |
| Maxwell | gprMax | slab 0.013 dB; leg: field 0.04-0.6 %, SAR 0.13-1.2 % |
| Light | MCML, MCX | totals ≤ 0.15 %; profiles ≤ 2.5 % |
| X-rays | ASTRA, SpekPy, XCIST | projector ≤ 0.4 %; HVL 2.8 % on average; scatter does not agree with XCIST |
| EIT | pyEIT | voltage change 0.5 %; position 0-0.9 mm |

The `tests/test_cross_*.py` tests compare wavesim with stored results from
those tools, without needing to install them.

## Data accuracy and limitations

- **Sources**: the tables were transcribed from the literature (the online
  databases were not reachable from the development environment). The
  dielectric and X-ray data are checked against reference values (see the
  tests). The **optical** data (especially mid-infrared and UV) are order of
  magnitude. The **MRI** data for oedema, haematoma and skin are
  representative. Each module in `materials/` states its source and
  uncertainty. Several figures in the validation documents come from memory
  and are marked as unverified (Cu and W tables, optical g, cortical c13 and
  density, tissue χ, electrode contact impedance).
- **Attenuation**: with 2 mechanisms (default) the error is < 2 % in the pulse
  band (±0.5-1.8 f₀); for very broadband pulses use `n_mechanisms=3`. With
  1 mechanism, the previous default, it reaches ~14 %. With `y = 2` and very
  high losses the error rises to 3.7 % (2 mechanisms).
- **2D**: scattering and diffraction by a 3D object are not identical to those
  of a slice (a point source is an infinite line: amplitude decays as d^-1.9
  instead of d^-3 in axial transmission). The 3D solver handles this, but only
  for small domains (~27 Mcell·step/s per thread), without speckle, porosity
  or roughness, and **with the classic CPML**: an anisotropic cortex entering
  the layer without attenuation is unstable (use `bone_length`). The
  "radiograph" of a 2D slice is a 1D profile; the useful 2D X-ray image is CT.
- **Ultrasound**: quadratic nonlinearity (B/A) only in fluids, opt-in with
  `nonlinear=True` (bone stays linear; B/A of muscle and other tissues
  unverified); soft tissue as a fluid;
  ideal probe except for the element response. The axial FWHM of a point
  scatterer is 9-17 % larger than theory and no beamforming variant clearly
  improves the visibility of the 0.15 mm crack (without electronic noise or an
  observer). The interface correction and the M-PML have costs: the M-PML
  reflects −28 dB (amplitude) in bone. The instability of the realistic
  osteoporotic tibia (its cortex crossed the CPML) is fixed by the M-PML
  ([estabilidad](docs/validacion/estabilidad.md)). Cortical anisotropy is only
  grid-aligned and the c13 value is unverified.
- **Maxwell**: 2D TM, no antennas or real sources; the broadband plane-wave
  source must sit in a homogeneous region; the field error outside the bone
  cylinder stays at ~0.8 % with no identified cause.
- **Optics**: Monte Carlo with a single refractive index per tissue (1.4) and
  the same g for all (0.9): no verified per-tissue g values; staircased curved
  surface; the leg's transmission at 800 nm is 10⁻⁸ in the thickest columns,
  at the limit of what can be measured.
- **X-rays**: the scatter is Monte Carlo with an object infinite in y, without
  fluorescence or Doppler, and there is no scatter correction in the
  reconstruction; no short scan or 3D cone beam; the spectrum's HVL deviates
  from SpekPy (−5 to −7 %) at 50-70 kVp; the two free parameters were fitted
  to the same SpekPy cases.
- **MRI**: 2D (no slice profile, flow or motion), ideal spoiling, Cartesian
  trajectories only, soft-tissue χ ≈ water, 2.6-5.5 % error in the B0 field
  when B0 is oblique to the grid. Not compared with KomaMRI or JEMRIS.
- **EIT**: 2D with finite differences (no FEM or 3D); trained GREIT not
  implemented; the Gauss-Newton results come from a single noise realisation
  (70 dB) and one inclusion size.
- **3D** (details in `docs/validacion/*3d.md` and `atlas.md`):
  - Phantom: circular tubular bones (the real tibia is triangular), uniform
    soft-tissue thickness, no fasciae or periosteum, no realistic mode
    (porosity, trabeculae); the crack cuts a single bone.
  - Ultrasound: the M-PML reflects −34 dB in water and −28 dB in cortical bone;
    the lens is a thin-lens delay (no refraction or attenuation); axial PSF
    +12 % over theory; no speckle in the 3D phantom; full matrix STA
    (256 emissions, ~1.7 h) not run.
  - Maxwell: normal-incidence plane wave only, with its box faces in a
    homogeneous background (`limb_3d` brings only 5 mm of water: enlarge the
    grid); the leg is staircased; a muscle sphere is above the 3-5 % goal
    at 20 points per wavelength (+6 % / +9 % absorption); the averaged SAR is
    simplified (not for certification); multi-thread performance not measured.
  - X-rays: FDK needs a full 360° orbit without truncation, no scatter
    correction in CT; the detector is a simple panel and the CsI absorption is
    reconstructed (±20 % expected, unverified); `shepp_logan_3d` is not the
    canonical phantom.
  - Light: the NumPy backend is ~100× slower (toy cases only); the diffusion
    has no 3D multigrid and fails near sources and surfaces; slab
    transmittance 0.9 % below MCML; convergence in dx not studied for curved
    heterogeneous phantoms.
  - MRI: no 3D spatial Bloch (event sequences, spectral saturation, T2' and the
    surface coil stay 2D); no intravoxel T2* loss in `mri_scan3d`; the tissue χ
    values are not validated.
  - EIT: one linearised step (no 3D Gauss-Newton or TV), CEM electrodes and the
    adjacent pattern only, no 3D multigrid; a realistic transverse-fracture
    haematoma is located with an error of 12.9 mm (best synthetic case 4.6 mm,
    optimistic).
  - Atlas: a single subject (adult male); no lung, meninges or peripheral
    nerve meshes; 2013 meshes with polygon reduction (the tibia has 1692
    triangles: faceted bone surface at the ~3-5 mm scale); cortical thickness
    is fixed per bone, not measured. The ICRP 89 organ masses quoted in
    `atlas.md` are from memory and unverified.
- **Performance**: a 3 MHz, 24×22 mm ultrasound image with 3 angles takes
  ~20 s with Numba and 4 threads (2 mechanisms); ~1 min with NumPy. At
  7-10 MHz the grid grows a lot (several minutes or more). No GPU.
- **Partial cross-validation**: done with k-Wave, Devito, gprMax, MCML, MCX,
  ASTRA, SpekPy, XCIST and pyEIT (see above); missing for MRI (KomaMRI,
  JEMRIS), the 3D solver and against SimSonic or Field II. It exposed three
  weak points: the ultrasound waveform differs by 6-8 % from k-Wave at the
  default CFL of 0.9 (0.3-0.9 % at CFL 0.3), the X-ray spectrum's HVL deviates
  by +6-7 % at 140-150 kVp, and the scatter does not agree with XCIST (which is
  not a physical reference). No peer-reviewed validation.

## Possible next steps

- Complete the cross-validation: KomaMRI or JEMRIS for MRI, GATE or MC-GPU for
  scatter, SimSonic or elastic k-Wave for bone, and the same 3D solvers against
  k-Wave 3D, MCX, openEMS/Meep, ASTRA, EIDORS and MRiLab.
- Reduce the ultrasound temporal dispersion (lower default CFL or dispersion
  correction) and recalibrate the X-ray spectrum at high kVp.
- GPU (CuPy, JAX or Numba-CUDA) for 3D and for high-frequency B-mode images.
- A material-dependent p in the 2D M-PML.
- Scatter correction in the reconstruction and short scan (cone-beam FDK exists).
- Spatial 3D Bloch, radial/spiral trajectories and flow in MRI; GREIT and FEM,
  and 3D Gauss-Newton with multigrid, in EIT; antennas and oblique plane waves
  in Maxwell.
- Realistic mode (porosity, trabeculae) and other subjects in the 3D phantom
  and the atlas.
- Healing callus and other anatomies; training the neural network (PyTorch)
  on the generated datasets.
