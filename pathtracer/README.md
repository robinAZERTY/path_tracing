# `pathtracer` — engine reference

> Code identifiers and comments are in French; this document is the English reference.

Phase 1: spectral core; phase 2: polarization; phase 3: denoising; phase 4: media, scenes, diagnostics; iteration 3: temporal mode, thin films, nested volumes, glass box scene.

Spectral path tracer (4 hero wavelengths) in Slang, launched from Python through SlangPy, with
hardware ray tracing through inline `RayQuery` (D3D12 by default, Vulkan possible). Phase 0
(`prototypes/phase0/`, not published) stays frozen as a measurement reference.

## Usage

```python
from pathtracer import GLASSES, Camera, Dielectric, Lambertian, Light, Renderer, Scene, Sphere, quad

scene = Scene(background=0.0)
scene.add(quad((-2, -1, -2), (4, 0, 0), (0, 0, 4)), Lambertian(0.7))       # normal = u × v
scene.add(Sphere((0, 0, 0), 0.5), Dielectric(GLASSES["N-SF11"], roughness=0.1))
scene.add(Sphere((0, 3, 0), 0.3), Light(10.0))
r = Renderer(scene, Camera((0, 1, -4), (0, 0, 0)), 640, 360, max_depth=8)
r.render(256)
r.save_png("rendu.png")
p = r.probe(origin=(0, 0, -4), direction=(0, 0, 1), n=1 << 20)          # probe: L(λ) per path
print(p.mean_se(p.luminance()))

# Polarization: 4 Stokes vectors per path, polarizing filter in front of the camera
from pathtracer import Conductor, Polarizer, polarization as P
scene.add(Sphere((1.2, 0, 0), 0.5), Conductor("Au"))                   # Au, Ag, Cu, Al (n + ik)
rp = Renderer(scene, Camera((0, 1, -4), (0, 0, 0)), 640, 360, polarized=True,
              analyzer=P.linear(90))                                   # vertical axis of the image
rp.render(256)
images = {}
for k, a in P.STOKES_ANALYZERS.items():                                # S0..S3 from 4 renders
    rp.analyzer = a                                                    # (changing the analyzer:
    rp.reset(seed=1)                                                   #  reset to zero)
    rp.render(256)
    images[k] = rp.xyz()[..., 1]
S0, S1, S2, S3 = P.stokes_from(images)

# Denoising (phase 3; OIDN installed by tools/get_oidn.py)
rd = Renderer(scene, Camera((0, 1, -4), (0, 0, 0)), 1280, 720, denoise="fast")   # None|fast|balanced|high
rd.render(4)
ms = rd.denoise_now()            # resolve → OIDN (CUDA, no copy); ms = {wait, oidn, copy, remod, total}
rd.save_png("debruite.png")      # default source: "denoised" if denoise, otherwise "raw"
rd.save_png("brut.png", source="raw")
rgb, brut = rd.denoised_rgb(), rd.raw_rgb()      # linear HDR RGB (before exposure)
alb, nrm = rd.aov()                               # mean AOVs (without OIDN)
rd.denoise = None                # back to raw rendering (same kernel, bit-identical to phase 2)

# Scattering medium (phase 4): inside a dielectric, scene units⁻¹, Henyey-Greenstein
from pathtracer import Medium, scenes
pla = Dielectric(1.46, roughness=0.3, medium=Medium(sigma_a=0.10, sigma_s=3.75, g=0.0))
scene, cam = scenes.lithophane(n_leds=50, layout="dos")       # or "pourtour", colors="arc-en-ciel"
rl = Renderer(scene, cam, 1280, 720, max_depth=32, max_volume_events=65536)

# Diagnostics (phase 4): noise oracles, outside the engine
from pathtracer.diag import DiagRenderer
dr = DiagRenderer(scene, cam, 320, 180, max_depth=32)
dr.render_diag(64, lam_source=True)       # all_lights=, lam_passes=4, split=K, count=, caustics=
```

Viewer: `python -m pathtracer.viewer --scene vitrine|cornell|polarisation|lithophanie|intérieur|verrerie|demo|irisations
[--polarized] [--denoise] [--path] [--no-temporal]` (iteration 3: temporal mode by
default, section "Temporal mode"; settings "temporel", "images gardées", "filtre
spatial", "écrêtage", "à travers le verre", "rayon de recherche R", "affichage
(temporel)"; `--no-temporal`: behavior described
below) (lithophane: `--leds N --layout dos|pourtour --colors
blanc|arc-en-ciel --light leds|tube --step K`, where `dos` is the back layout and `pourtour` the rim layout; `--path`: scripted trajectory from
`tools/camera_path.py`, accumulation reset to zero at each frame; "diffusions max" slider
when the scene has a medium; default scene depth in `scenes.VIEW_DEFAULTS`; spp per frame, max bounces, switchable NEE + MIS, exposure, polarized mode,
filter none / linear at angle 0–180° / circular right or left — any change resets
accumulation to zero —, "débruiteur (OIDN)" checkbox and display denoised / raw / albedo /
normal, capture into `renders/`). Denoiser: `fast` at each frame during
motion; when still, `high` from the first still frame, then each time
accumulation has grown by 50 % (and by at least 16 spp) since the last `high` pass; denoiser time shown next to the render time.

## Organization

| Python | Role |
|---|---|
| `spectral.py` | 380–780 nm grid (0.1 nm step, 4001 values), CIE 1931 (Wyman 2013 lobes), spectra: `Constant`, `Tabulated`, `RGBReflectance`, `RGBIlluminant`, `Blackbody`, `GaussianLine`, `Sellmeier`, `Cauchy` (C/λ⁴ term since the glass box scene), `D65` (CIE table, `data/cie_d65.txt`); `GLASSES` (N-BK7, N-SF11, N-SK16, F2, N-LASF9, Schott coefficients taken from the old engine) |
| `geometry.py` | analytic `Sphere`, `Mesh` (`transformed`); `quad`, `box`, `uv_sphere`, `icosphere`, `merge`; phase 4: `heightfield_solid` and `capsule` (ported from the old engine, bit-identical), `lathe` (solid of revolution); glass box scene: `rounded_rect_frame`, `rounded_rect_lathe` (revolution around a rounded rectangle) |
| `materials.py` | `Lambertian`, `Mirror(R, roughness)`, `Dielectric(ior, roughness, absorption, medium)`, `Medium(sigma_a, sigma_s, g)`, `Light(émission)`, `Conductor(metal or n=, k=, roughness)`, `Polarizer(axe)`; iteration 3: `ThinFilm` (`gradient="normal" | "position"`), `ThinSheet`, `coating=` (smooth glass, conductor), `Dielectric(priority=)` (nested volumes); `METALS`, `metal_nk` (tables from `data/nk/`) |
| `polarization.py` | camera analyzers (Stokes covectors): `NO_FILTER`, `linear(θ)`, `circular(±1)`, `STOKES_ANALYZERS`; `stokes_from`, `degree_of_polarization` |
| `data/nk/` | n, k of Au, Ag, Cu (Johnson & Christy 1972) and Al (McPeak 2015), header with source, DOI and license |
| `scene.py` | `Scene.add(forme, matériau)`; `compile()` → spectral tables, materials, objects, spheres, lights (CDF ∝ power) |
| `renderer.py` | buffers, one BLAS per mesh + one AABB BLAS for the spheres, TLAS; `render`, `probe`, `xyz`, `save_png`; `polarized`, `analyzer`; `denoise`, `denoise_now`, `denoise_signed`, `raw_rgb`, `denoised_rgb`, `aov`, `tonemap(source=…)` |
| `oidn.py` | `ctypes` wrapper of the OIDN 2.5.1 C API: device (chosen by LUID), buffers, Win32 handle import (D3D12 / Vulkan), `RT` filter; OIDN errors → `OIDNError` |
| `denoise.py` | working space (linear sRGB or Rec.2020, white balanced on E), per-material RGB albedos for the AOVs, OIDN device per adapter, `Denoiser` (shared buffers, filters per quality, `shared` or `copy` path) |
| `scenes.py` | `cornell_box` (Cornell from the old engine), `showcase` ("vitrine": 2 lights at 3000 K / 6500 K, glass and rough gold, N-SF11 prism…), `polarization_demo` ("polarisation": water basin near Brewster, window pane, Au / Ag / Cu / Al spheres); phase 4: `lithophane`, `interior`, `glassware`; iteration 3: `demo`, `iridescence` ("irisations", iridescence), `boite` ("boîte", glass box); `VIEW_DEFAULTS` |
| `leds.py` | WS2812B LEDs: Ohno line, peaks fitted to the dominant wavelengths of the datasheet, intensities (mcd) → luminance, `chip_spectra` |
| `diag.py` | `DiagRenderer.render_diag` (diagnostic oracles), `nee_counts`, `caustic_xyz`, `source_density`, `check_lambda_independent` |
| `data/` | `lithophane_relief.npz` (generated procedurally by `tools/make_lithophane_relief.py`), `cie_d65.txt` (source in header) |
| `tupperware.py` | glass box scene (mm): `BoxDims`, glass and water profiles and meshes, `Meniscus`, `studio`, optical data (water, borosilicate), `submerged_bubbles`, `droplets`, `build` |
| `foam.py` | foam: `place`, `build_foam` (Laguerre cells, walls, Plateau borders, air pockets), `film_classes`, clipping (`clip_triangles`, `clip_polygon`), `capsules` |
| `data/eau_absorption.txt` | water absorption 380–780 nm (Pope & Fry 1997, Kou et al. 1993), sources in header |
| `temporal.py` | iteration 3: `TemporalFilter` (viewer in-motion / exact-accumulation-when-still mode, section "Temporal mode"; history through glass, step 2) |
| `device.py` | shared device, programs compiled once per variant (constants `HAS_SPHERES`, `HAS_CONDUCTORS`, `HAS_MEDIA`, `HAS_FILMS`, `SHEET_SHADOWS`, `SHEET_CROSS_MAX`, `HAS_NESTED`, `PHASE_TEST`, `DIAG`, polarized mode), shader disk cache |

| Slang (`shaders/`) | Role |
|---|---|
| `common` | constants, PCG, hash, orthonormal basis (Duff 2017), origin offset |
| `spectrum` | hero wavelength (Wilkie 2014) + INTEGER Weyl sequence, table lookup, CIE |
| `throughput` | `Interaction` (unpolarized weight + Mueller form + s axis), `IPathWeight`: `ScalarWeight` (one scalar per λ) or `StokesWeight` (Stokes covector per λ), chosen at compile time |
| `optics` | dielectric Fresnel (separate r_s², r_p²), Mueller forms (reflection, total reflection and its phases, transmission), n + ik conductor (complex), reflection, refraction; thin film (single-layer Airy, complex amplitudes, Mueller forms) |
| `microfacet` | GGX (Walter 2007): D, Smith G1, VNDF (Heitz 2018), rough dielectric and mirror |
| `sampling` | cosine, cone, triangle, power heuristic, CDF lookup |
| `scene` | scene data (including the `FilmData` table), `trace_closest` / `visible` (triangles + procedural spheres) |
| `lights` | light point sampling (triangle: area; sphere: cone) and density; `sample_given_light` (imposed light, no pmf: diagnostic oracle) |
| `materials` | `sample_bsdf<W>`, `eval_bsdf<W>` per type (including conductor, polarizer, thin sheet; glass and metal handled, thickness and swirls); Mueller blocks compiled only if `W.polarized()` |
| `aov` | `IAov`: `NoAov` (empty methods, raw rendering unchanged) or `FirstHitAov` (albedo and normal of the first non-specular vertex) |
| `integrator` | `trace_path<W, A>`: multi-light NEE + MIS, Russian roulette, AOV hooks; priority-based nested volumes (`HAS_NESTED`); shadows through bubbles (`nee_visibility`, sheet = null interface); medium walk (`walk_medium`, path-scale spectral MIS); `DIAG` hooks (0 in the engine) |
| `medium` | Henyey-Greenstein (sampling, `hg_eval`), depolarization; `PHASE_TEST`: polarized or unpolarized Rayleigh (MEASUREMENT only) |
| `diag` | `render_diag` entry point: λ passes, λ per light, splitting, counters, caustic class |
| `kernels` | entry points `render`, `probe` (unpolarized), `render_pol`, `probe_pol`, `tonemap` (clipping or AgX); `render_aov`, `render_aov_pol`, `resolve`, `remodulate`, `tonemap_rgb` (phase 3) |
| `testing` | wrappers for unit tests (SlangPy functional API) |
| `temporal` | iteration 3: `gbuffer`, `temporal` (reprojection, validation, capped sums, moments, exact accumulation when still), `atrous`, `to_oidn` / `oidn_to_tex`, `compose` |

## Conventions and assumptions (taken from the old engine)

- Outer medium of index 1, no nested dielectrics; lights = one-sided emissive
  Lambertian surfaces; uniform background not sampled by NEE.
- 4 λ per path: uniform hero, 3 equidistant secondaries. Smooth refraction in a
  dispersive glass: only the hero continues (weight ×4). Dispersive rough boundary: hero
  only from the interaction on. Smooth dispersive reflection: same direction for the 4 λ, weight
  R(λk)/R(hero).
- `max_depth` = number of scattering vertices; Russian roulette from the 4th vertex,
  q = min(0.95, max β).
- GGX: D without tan² (stable in float32), separable Smith, VNDF; no (n₂/n₁)² factor
  in transmission ("importance" radiance transport), like the old engine.
- Spectra: baked at 0.1 nm, stored at 1 nm for the GPU if the interpolation error stays
  ≤ 5e-4 × max (otherwise kept at 0.1 nm: a 0.3 nm line stays resolved). The 5e-4 threshold
  comes from a measurement: an RGB reflectance deviates by 1.7e-4 at 1 nm.
- Ray-sphere intersection in float32: stable form of Haines, Günther and
  Akenine-Möller, "Precision Improvements for Ray/Sphere Intersection", *Ray Tracing
  Gems*, chap. 7, Apress 2019, DOI 10.1007/978-1-4842-4427-2_7.
- Portability: the Cornell (96×72, 1024 spp, same seed) gives Y = 0.352442 in D3D12 and
  in Vulkan (difference < 1e-7); tests and measurements done in D3D12.

## Polarization (phase 2)

`Renderer(polarized=True, analyzer=…)`: each path carries, per λ, the **Stokes
covector** of what the camera measures (the analyzer a, transposed), propagated from the camera back to
the lights: at each interaction r ← r · R(θ) · M (rotation of the reference basis then
Mueller matrix), and an unpolarized light contributes r₀ · Le. This is the
adjoint transport of the Stokes vector propagated from the light (the tests check it against a
forward propagation written in numpy, `tests/refs_polar.py`). Russian roulette on r₀ (for a
physical analyzer, |r₁,₂,₃| ≤ r₀ along the path).

- **Switch**: the weight is a generic parameter (`IPathWeight`); `ScalarWeight`
  (unpolarized mode) and `StokesWeight` (polarized mode) give two separately
  compiled entry points, and the BSDF Mueller computations are in
  `if (W.polarized())` blocks eliminated at compile time. Unpolarized mode is **bit-identical**
  to phase 1 (Cornell, meshed Cornell, showcase, with and without NEE, probe of the
  rough N-SF11 glass: comparison of whole buffers).
- **Normalized Mueller form** of a Fresnel interaction (Mitsuba, `mueller.h`):
  M = m₀₀ [[1, a, 0, 0], [a, 1, 0, 0], [0, 0, c, s], [0, 0, −s, c]], that is 3 numbers per
  λ plus the unpolarized weight m₀₀ (the phase 1 quantity, unchanged). Amplitudes in the
  Verdet convention, δ = arg(a_p) − arg(a_s).
- **Frames** (Mitsuba 3.9.1, `bsdfs/dielectric.cpp`, `conductor.cpp`, `roughconductor.cpp`):
  s axis = n × ω (normal of the plane of incidence: of the surface, or of the microfacet h for
  rough BSDFs), the same on entry and exit; Stokes basis y = ω × x;
  rotation `rotate_stokes_basis` (angle signed by ω · (x × x')). Pixel basis: x = d × up
  (as in `integrators/stokes.cpp`).
- **Interactions**: smooth dielectric (reflection, total reflection with its phase shift,
  transmission with t_p = (1 + r_p)·η); rough dielectric and conductor (Fresnel at the
  sampled or evaluated microfacet, plane of incidence h); ideal mirror (a = 0, c = −1);
  n + ik conductor (complex Fresnel, elliptical polarization); depolarizing Lambert;
  unpolarized lights and background.
- **Polarizer** (`Polarizer(axe)`): ideal sheet crossed without deviation,
  M = ½ [[1,1,0,0],[1,1,0,0],0,0]. Tilted sheet: the absorption axis n × axis extinguishes
  its component, the transmitted field is ⊥ to this axis and to the direction (model of Korger et
  al. 2013, cited by Mitsuba's `bsdfs/polarizer.cpp`, whose model it is).
- **Camera filter** (`analyzer`): linear ½ (1, cos 2θ, sin 2θ, 0), θ counted from
  the image horizontal upward; circular ½ (1, 0, 0, ±1), right = S₃ > 0
  (Chipman et al., table 6.2, cited by `mueller.h`). The 4 analyzers of
  `STOKES_ANALYZERS` give S₀..S₃ (`stokes_from`).
- **Conductors**: `HAS_CONDUCTORS`, a link-time constant like `HAS_SPHERES`:
  with no conductor in the scene, their branch is not compiled (it cost +4.4 % at
  1080p on the Cornell, even when unused).
- **Unpolarized and S₀**: identical as long as each path crosses at most one polarizing
  interaction (Lambert and ideal mirrors do not polarize natural light:
  verified to equality, Cornell without glass). Beyond that, the difference is
  physical: measured at +0.032 % ± 0.004 % on the Cornell image (glass ball;
  up to 1.05 % per 8 × 8 pixel region), and at −0.001 % ± 0.001 % on the showcase
  (up to 1.38 % per region); 8 seeds × 512 spp, paired differences.
- **Limits**: ideal polarizer (no pass-axis transmittance < 1); lights,
  background and Lambert unpolarized; four metals tabulated from 380 to 780 nm only (or
  `Conductor(n=…, k=…)`); the Fresnel rhomb and total reflections require pure specular
  paths (no NEE through a specular, as in phase 1).

### Metal indices (`data/nk/`)

Files read by `metal_nk(nom)` (λ in µm, n, k; header: source, DOI, path in the
database, license, retrieval date), taken from the refractiveindex.info database (public domain,
CC0):

- Au, Ag, Cu: P. B. Johnson, R. W. Christy, "Optical constants of the noble metals",
  *Phys. Rev. B* 6, 4370 (1972), doi:10.1103/PhysRevB.6.4370 — 14 points from 380 to 780 nm.
- Al: K. M. McPeak et al., "Plasmonic films can easily be better: rules and recipes",
  *ACS Photonics* 2, 326 (2015), doi:10.1021/ph5004237 — 81 points (Rakić 1995 has only
  10 in this range).

### Independent reference: Mitsuba 3

`pip install -e .[ref]` installs `mitsuba==3.9.1`. On this machine (Windows, RTX 5060):
`scalar_spectral_polarized` and `cuda_ad_spectral_polarized` work; the
`llvm_*` variants fail ("LLVM API initialization failed": no LLVM library installed),
which does not matter here. `tools/mitsuba_ref.py` renders three simple scenes with the
`stokes` integrator (4096 spp × 8 seeds, ≈ 1 s per scene) and writes `tests/data/mitsuba_ref.json`
(mean and standard error of S₀..S₃ in luminance Y per 8 × 8 pixel region); the test
does not need Mitsuba. Flat spectra (the colorimetry of the two engines
plays no part), "box" filter, `max_depth` + 1 on the Mitsuba side (which counts the direct
view of a light).

| Scene | Content | Result (32 seeds × 128 spp on our side) |
|---|---|---|
| `verre_or` | smooth glass n = 1.5, smooth gold (n, k at 600 nm), diffuse floor, light sphere | max \|z\| 2.6, total S₀ at +0.15 % |
| `rugueux` | rough gold α = 0.3, fictitious conductor n = 1.8, k = 1.2, α = 0.2 (polarized reflection ≈ 50 %) | max \|z\| 2.1, S₀ at −0.01 % |
| `polariseur` | light seen through a tilted polarizer, smooth gold and glass (S₃ ≠ 0) | max \|z\| 2.2, S₀ at +0.06 % |

Two discrepancies found thanks to Mitsuba and fixed: (1) the θ axis of `polarizer.cpp` is
the **absorption** axis (transmission happens along forward × axis): this was a
misreading on the scene description side; (2) the tilted polarizer projected
the transmission axis onto the plane ⊥ to the ray, instead of using Korger's model (13σ off
on S₁; `test_tilted_polarizer` now checks it exactly). Mitsuba's `roughdielectric`
is **not polarized** (its documentation says so; it acts as a depolarizer): our
polarized rough dielectric is verified by quadrature, not by Mitsuba.

## Denoising (phase 3)

### Installation and what exists (checked on 2026-12-08)

- **OIDN 2.5.1** (Intel Open Image Denoise, Apache 2.0): `python tools/get_oidn.py`
  downloads the official archive `oidn-2.5.1.x64.windows.zip`, checks its sha256
  (`f11f91bc…396f`) before extracting, and installs it in `third_party/oidn-2.5.1/` (80 MB;
  other folder: `PATHTRACER_OIDN_DIR`). The archive does contain
  `OpenImageDenoise_device_cuda.dll`; the RTX 5060 (Blackwell, sm_120) is seen as a
  CUDA device, with the same LUID as SlangPy's D3D12 adapter; `fast`,
  `balanced` and `high` run on CUDA (`fast` exists since OIDN 2.3, Blackwell is
  supported since 2.3.3 — CHANGELOG of the RenderKit/oidn repository). Loading sets
  `OIDN_DEVICE_SYCL=0` and `OIDN_DEVICE_HIP=0` (unneeded here, they slow
  startup).
- **Python bindings**: no official ones. `pyoidn` (unofficial) only does CUDA through
  PyTorch tensors and does not import a Win32 handle → in-house `ctypes` wrapper
  (`oidn.py`) of the official C API, with no added dependency.
- Without OIDN, everything else works; `test_denoise.py` is skipped with a clear message.

### Pipeline and switch

`Renderer(denoise=None|"fast"|"balanced"|"high", demodulate=False, working_space="srgb",
aov_rough_threshold=0.0, denoise_path="shared")`.

1. `render`: with `denoise=None`, **the same `render` kernel as in phase 2** (checked bit-identical,
   polarized or not); otherwise `render_aov` (same XYZ accumulation, same bits, plus two
   AOV textures).
2. `resolve`: mean XYZ → **linear HDR RGB** (working space, before exposure and
   tonemap), clipped at 0, demodulated by the albedo if requested; mean albedo and normal.
   Written into **shared** D3D12 buffers.
3. OIDN, `RT` filter, `hdr=True`, `cleanAux=False` (accumulated AOVs are noisy at
   edges and behind glass), `FLOAT3` inputs with a 16-byte stride.
4. `remodulate` (if demodulated), then `tonemap_rgb`: the same exposure and the same sRGB
   encoding as the raw tonemap (shared `encode_srgb`).

The raw rendering stays accessible (`raw_rgb()`, `xyz()`, `tonemap(source="raw")`).
`denoise_now()` is explicit (the viewer chooses when); `save_png` and `tonemap` run it
if the denoised image is out of date.

### AOVs: the OIDN rule

Documentation of the RT filter (OIDN 2.5), quoted: albedo in [0, 1]; "the albedo for
dielectric surfaces (e.g. glass) should be either 1 or, if the surface is perfect
specular, the Fresnel blend of the reflected and transmitted albedos"; shading normals
in world or view space, of any length, in [−1, 1], "for either the
first or a subsequent hit (if the first hit has a perfect specular/delta BSDF)".

Rule adopted (`shaders/aov.slang`): the camera path is followed through specular
vertices (smooth glass, mirror, conductor, polarizer; option: roughness α < threshold)
up to the first non-specular vertex; albedo = product of the RGB tints crossed ×
RGB albedo of that vertex; shading normal **in world space**, turned toward the ray. The
random reflection / transmission choice gives on average the requested Fresnel blend.
Per-material RGB albedos, computed in Python without λ noise (`denoise.material_rgb`):
Lambert ρ, mirror R, conductor F(0°) = ((n−1)² + k²)/((n+1)² + k²), dielectric 1,
polarizer ½; light: normalized emission color (max 1); background: its normalized
color, zero normal. Both AOVs are accumulated with the color, same spp.

The speed cost is reduced by folding the tint into the albedo (a single write
per AOV): see Measurements.

### Interop: measured paths

Showcase, 4 spp per frame, median of 7, on AC power (ms):

| | raw render | AOV render | wait + resolve | OIDN fast | balanced | high | total fast / high |
|---|---|---|---|---|---|---|---|
| 720p, D3D12, no copy | 5.58 | 5.80 | 0.6 | 6.99 | 10.21 | 12.58 | 7.60 / 13.18 |
| 1080p, D3D12, no copy | 11.86 | 11.96 | 1.1 | 15.38 | 23.21 | 29.90 | 16.58 / 30.85 |
| 720p, Vulkan, no copy | 5.23 | 5.96 | 0.4 | 6.98 | 10.21 | 13.04 | 7.43 / 13.45 |
| 1080p, Vulkan, no copy | 10.64 | 12.19 | 0.6 | 15.20 | 23.94 | 29.50 | 15.78 / 30.24 |
| 720p, D3D12, CPU copy | | | | | | | 34.3 / 40.1 (+26 ms) |
| 1080p, D3D12, CPU copy | | | | | | | 75.0 / 91.2 (+57 ms) |

- **No copy** (`denoise_path="shared"`, default): SlangPy buffers
  `BufferUsage.shared` → `shared_handle` → `oidnNewSharedBufferFromWin32Handle`
  (`D3D12_RESOURCE` in D3D12, `OPAQUE_WIN32` in Vulkan). Synchronization by the CPU
  (submit then wait): 0.4 to 1.2 ms, hence no external semaphores.
- **CPU copy** (`denoise_path="copy"`): `to_numpy` → OIDN buffer → back; kept as a
  fallback and for tests (same result bit for bit), but 26 to 57 ms more.
- Real time: `fast` at 720p holds ≈ 75 frames/s with the render (7.6 + 5.8 ms); at 1080p
  ≈ 35 frames/s. `high` only when still.

### Polarization

- **Displayed image** (behind the camera filter): an intensity ≥ 0, denoised
  like an ordinary image.
- **S₀..S₃**: two methods measured ("polarisation" scene, 8 seeds, water region
  near Brewster; RMS error of S₁ relative to the mean S₀):

  | spp | raw | (a) 4 analyzer images denoised, then `stokes_from` | (b) S₁, S₂, S₃ denoised, + and − parts separated |
  |---|---|---|---|
  | 4 | 2.41 | 0.146 (polarization degree: 0.086) | **0.126** (0.077) |
  | 16 | 1.20 | 0.125 (0.076) | **0.094** (0.061) |
  | 64 | 0.60 | 0.155 (0.095) | **0.059** (0.044) |

  (a), proposed in the plan, **stagnates**: S₁ = 2H − S₀ is a small difference of two
  large images, and OIDN's independent biases on H and S₀ do not cancel. (b)
  converges: **adopted** (`Renderer.denoise_signed`, used by `tools/denoise_eval.py`).
  S₂ behaves the same way.
- **Contrast** (I₀ − I₉₀)/(I₀ + I₉₀), mean absolute deviation per region from the reference
  (reference contrast: water 0.32, window pane 0.076):

  | spp | raw (water / pane) | fast | high |
  |---|---|---|---|
  | 4 | 0.237 / 0.087 | 0.029 / 0.040 | 0.024 / 0.033 |
  | 16 | 0.096 / 0.063 | 0.014 / 0.020 | 0.013 / 0.017 |
  | 64 | 0.023 / 0.022 | 0.008 / 0.011 | 0.008 / 0.010 |

  On the pane (low contrast), the denoised image keeps an error of ≈ 0.01 at 64 spp: less
  than half the raw error, but it decreases slowly.

### Measured choices (showcase, 8 seeds unless stated otherwise)

- **Working space**: linear sRGB (white balanced on E, like the tonemap) or
  linear Rec.2020. Pixels with RGB < 0 (clipped) at 1 / 4 / 16 / 64 spp: sRGB 5.4 / 4.7 /
  1.9 / 0.76 %; Rec.2020 5.1 / 2.7 / 0.67 / 0.15 %. Rec.2020: MSE −5 %, |Δxy| +5 %,
  fringes 0.89 instead of 0.87 → small gain; **sRGB by default** (same space as
  the display), Rec.2020 as an option (`working_space="rec2020"`). Mean denoised Y / reference:
  0.992 at 4 spp, 0.995 at 16 spp in both spaces.
- **Albedo demodulation**: no consistent gain (`high` 4 spp: MSE 0.0099 instead
  of 0.0102; `fast` 4 spp 0.0123 instead of 0.0117; 16 spp: worse in both
  modes) → **disabled by default** (`demodulate=True` possible; ε = 1e-3).
- **Roughness threshold** of the AOVs: 0.1 changes nothing on the showcase (its rough materials
  have α = 0.15 and 0.2); 0.3 gives mixed results → **0 by default** (only smooth
  vertices are crossed).

### Known OIDN defects (measured, published)

- **Image edges**: on a constant image, OIDN distorts the 8 edge pixels
  (up to 67 % with AOVs, same on CPU and CUDA). The tests only look at
  the interior.
- **Mean bias**: a noisy constant image comes out at −1.2 %; on the showcase, mean Y
  −0.8 % at 4 spp, −0.5 % at 16 spp. The denoiser is not linear: the per-region bias
  decreases with spp but does not vanish (tables below).
- **Caustic** under the glass ball (Cornell, `high`): spot energy / reference
  0.54 at 1 spp (peak 0.29), 0.83 at 4 spp (peak 0.81), 1.02 at 16 and 64 spp. The raw image is
  unbiased (≈ 0.99) but its peak is noisy (×1.2 to ×2.1).
- **Prism fringes** (showcase): saturation / reference 0.86 to 0.93 at all spp
  (≈ 10 % persistent desaturation), |Δxy| 0.024 to 0.030; the raw image at the same time is
  oversaturated by noise (1.4 to 2.0) with |Δxy| 0.07 to 0.15.
- Images: `renders/phase3_{cornell,vitrine,polarisation}_{ref,brut4,fast4,high4,brut_meme_temps}.png`
  and region masks (`phase3_*_masque.png`).

### Temporal denoising: feasibility study (no implementation)

- **OptiX from Python**: the PyPI package `otk-pyoptix` 9.1.5 (NVIDIA, BSD license,
  github.com/NVIDIA/otk-pyoptix) does bind `optixDenoiser*`. But in `src/main.cpp`
  (lines 2743–2744), `DENOISER_MODEL_KIND_TEMPORAL` and `…_TEMPORAL_AOV` are mapped to
  `OPTIX_DENOISER_MODEL_KIND_AOV` (copy error), and the fields specific to temporal mode
  are not bound (`previousOutputInternalGuideLayer`, `outputInternalGuideLayer`,
  `flowTrustworthiness`, `temporalModeUsePreviousLayers`). Temporal mode is therefore
  **not usable without fixing the bindings**. Reference header `optix_types.h`
  (github.com/NVIDIA/optix-dev, v9.1.0): `TEMPORAL_AOV = 0x2326`; flow = "pixel movement
  from previous to current frame for each pixel in screen space";
  `temporalModeUsePreviousLayers` at 0 on the first frame; world-space normals for
  the AOV models. D3D12 buffers would also have to be imported into CUDA
  (`cuda-bindings`, already installed: `cudaImportExternalMemory`).
- **DLSS Ray Reconstruction** (Streamline, `docs/ProgrammingGuideDLSS_RR.md`,
  github.com/NVIDIA-RTX/Streamline): required inputs: noisy HDR color
  (`colorBuffersHDR`), linear diffuse **and** specular albedos, normalized shading
  normals, linear roughness, motion vectors (RG16F/RG32F), depth, plus
  specular motion vectors or specular hit distance and camera
  matrices; low-resolution input, no dynamic resolution change;
  `slInit` before any D3D call; D3D11/D3D12 examples (Vulkan not confirmed for RR in
  this guide). No official Python binding, nothing on SlangPy: a native extension
  intercepting SlangPy's D3D12 command lists would be needed. Not confirmed: minimum
  GPU, license, application ID for RR.
- **Recommendation** (to be validated): if temporal becomes necessary, OptiX `TEMPORAL_AOV`
  through a corrected copy of `otk-pyoptix` + CUDA external memory import, with a motion
  vector computed from the camera (requires a depth or position AOV);
  DLSS-RR postponed (native extension, many more inputs, license not confirmed).

## Scattering media (phase 4, step 1)

`Dielectric(ior, roughness, medium=Medium(sigma_a, sigma_s, g))`: dielectric filled with a
homogeneous medium (σa(λ), σs(λ) in scene units⁻¹, Henyey-Greenstein, g ∈ ]−1, 1[). A medium
without scattering is rejected (`absorption=` does the same thing, without changing the bits of the
absorbing glass). Link-time constant `HAS_MEDIA`: without a medium, the walk disappears from the
kernel.

- **Walk** (`shaders/medium.slang`, `walk_medium` in `integrator.slang`): distance
  sampled at the hero's σt (analog tracking), **single-sample spectral MIS at the scale of the
  PATH** (Wilkie et al. 2014; pbrt-v4, `VolPathIntegrator`, r_u ratios): β_j ← β_j ·
  f_j / (p₀ · mean r), with r_k = p_k/p₀ accumulated along the path and renormalized to
  mean 1. The approved plan called for an average of densities segment by segment: it is
  biased (the hero does not change along the path), the `mis_par_segment` mutation
  shows it; hence the `float4 r` state added to the path. The secondary λ are dropped after a
  medium (dispersive glass): β ← β / r₀ then ×4.
- **Phase function**: HG, pbrt-v4 convention (g > 0 forward), sampling by
  inversion; normalized `hg_eval` (will serve for NEE or ReSTIR in the volume).
- **Counters**: `max_depth` counts surface vertices (boundary contacts and total
  reflections included); `Renderer(max_volume_events=65536)` counts scattering events
  separately. Roulette in the volume only if max β < 1 (q = max β). No NEE from a
  volume vertex: NEE is done at contacts with a **rough** boundary, on the air side
  (it crosses the face hit by the BTDF, never a second surface).
- **Polarization**: each scattering event **depolarizes** (Stokes covector → (r₀, 0, 0, 0)),
  Fresnel boundaries stay polarizing. HG has no Mueller matrix; a physical polarized
  scattering would require a particle model (Mie: size and index
  of the PLA pigments, unknown). Measurement (`tools/polar_volume.py`, MEASUREMENT variant
  `PHASE_TEST` never compiled into the engine: full Rayleigh scattering, the most
  polarizing case, against the same phase function depolarized):
  - control at 90°: S₁/S₀ = −0.947 ± 0.007 (polarized ⊥ to the scattering plane, expected −1 within
    ±11°);
  - slab of index 1, ϖ = 1, μ = 0.5, transmitted polarization degree (polarized Rayleigh;
    depolarized: 0): τ = 0.1: 0.0003; 0.3: 0.0005; 1: 0.009; 1.6: 0.016; 3: 0.029;
    11: not measurable (standard error 0.16 at 2·10⁶ paths, 0.56 at 2·10⁷: the polarized
    estimator seems to have infinite variance at this thickness);
  - PLA slab (n = 1.46, α = 0.3): polarized against depolarized 0.076 / 0.084 (τ = 0.1),
    0.046 / 0.064 (τ = 1), 0.046 / 0.059 (τ = 1.6), 0.059 / 0.057 (τ = 3): the volume changes
    the polarization degree by 0.01 to 0.02 in absolute terms, at worst (Rayleigh, ϖ = 1);
  - **lithophane** (4000 K tube, 192×144, 8 seeds × 512 spp, 67 lit regions):
    contrast (I₀ − I₉₀)/(I₀ + I₉₀) of the boundaries alone |C| = 0.001 on average; polarized −
    depolarized difference +0.0045 ± 0.0047 (max z 2.3 per region, mean of z² 1.35):
    **below the noise**, but the noise (0.005) exceeds the contrast itself; the criterion
    "< 1 % of the boundary contrast" cannot be resolved at this cost. Choice kept:
    depolarization (the lithophane seen from the front is almost unpolarized in both cases).
    Measurements on the lithophane in this document were made with the original height map (a photo, not published); the procedural relief has the same grid and thickness range, so they are indicative only.
- **Checks**: `tests/test_media.py` (35 tests, ≈ 1.6 s) — HG (published form,
  normalization, χ², ⟨cos θ⟩ = g, arbitrary axis); white furnaces in the volume (n = 1 g = 0.7;
  n = 1.5 g = −0.4; chromatic icosphere; medium in dispersive N-SF11; polarized:
  S₀ = 1, analyzers ½); slab on emitter, unscattered transmission and single scattering
  **exact** (float64 quadrature, `tests/refs.py`); **Chandrasekhar** half-space
  A(μ) = 1 − √(1 − ϖ) H(μ); blue − red contrast of a chromatic medium = probes at fixed λ;
  scattering beyond `max_depth`; depolarization (polarizer under the slab, crossed
  and parallel analyzers); NEE through the rough boundary from the inside unbiased
  and useful (gain > 1.5). The rough-boundary white furnace foreseen in the plan is dropped: single-scattering
  GGX loses energy (0.726 measured), it is not a furnace. **Mitsuba
  3.9.1** (`cuda_ad_spectral`, `volpath`, interior `homogeneous` medium + HG; two scenes,
  smooth boundaries and `roughdielectric` α = 0.15 and 0.3; `tests/data/mitsuba_media_ref.json`):
  8 × 8 regions at 4.5σ, mean of z² < 1.6 (32 seeds × 256 spp: 16 × 128 underestimated
  the standard error on heavy-tailed regions, z = 5.4).
- **Switch**: without a medium, `tools/bench.py --ref-shaders tools/ref_shaders/phase3` and
  `…/phase2`: **bit-identical** (32 and 16 combinations: meshed and analytic Cornell, showcase,
  polarization × polarized × NEE × AOV); speed at 1080p (ns/sample, median of 5, on
  AC power), phase 3 reference / current: meshed Cornell 1.113 / 1.119, analytic 1.312 /
  1.314, + 1 M triangles 1.497 / 1.505 (+0.1 to +0.5 %); against phase 2: +0.2 %, +0.5 %,
  +0.5 %. With the diagnostic hook (`DIAG = 0`): bit-identical.

## Phase 4 scenes (step 2)

- **"lithophanie"** `scenes.lithophane(n_leds=50, layout="dos"|"pourtour",
  colors="blanc"|"arc-en-ciel", step=1, light="leds"|"tube", relief="camera"|"lumiere")`,
  in mm. Height map `data/lithophane_relief.npz`, generated procedurally by
  `tools/make_lithophane_relief.py` on the same grid as the old engine's piece (a photo, not
  published): 99.5 × 74.5 mm, 0.40 to 2.9 mm thick. `heightfield_solid` and `capsule` are
  ported from the old `geometry.py` (**same indices and vertices bit for bit**). PLA `Medium(0.10;
  3.75 mm⁻¹; g = 0)` in `Dielectric(1.46, α = 0.3)` (illustrative values from the old
  scene), `Lambertian(0.85)` housing, camera on the relief side at 175 mm. Full resolution:
  2,013,478 triangles. The layouts are `"dos"` (back) and `"pourtour"` (rim), the `layout` API values.
  - **WS2812B LED** (`pathtracer/leds.py`, sources in header): dominant wavelengths
    and intensities (mcd) typical of the Worldsemi datasheet; full widths at half maximum
    of a comparable RGB datasheet (Würth WL-SFTW 150141M173100: R 15, G 35, B 20 nm); Ohno
    line (*Opt. Eng.* 44(11) 111302, 2005, eq. 5); peak fitted so that the dominant
    wavelength of the model (relative to illuminant E) equals the datasheet: peaks 625.15 /
    520.57 / 470.07 nm. White at full drive: xy = (0.240; 0.244), very bluish — this is
    what the datasheet intensities give (R : G : B = 310 : 780 : 215 mcd).
  - One LED = 5 × 5 × 1.6 mm white housing + 3 square 0.5 mm chips (illustrative
    layout), one-sided Lambertian emission. `"dos"`: LED strip folded into
    rows on the back, chips 17.5 mm from the piece, facing it; `"pourtour"`:
    rings of LEDs on a white collar around the window, facing the back
    (only indirect light; free corners, pitch ≥ 6 mm). Total flux = that of the tube of the
    old scene, whatever N (comparable exposure).
  - **Cross-check with the old engine** (`tools/litho_crosscheck.py`, 4000 K tube, step 3,
    192×144, 8 seeds × 64 spp per engine, max_depth 32; old engine run from
    `backup/` (not published), read-only, both with the original piece; the tool stops if
    either is missing): mean Y 0.35481 (old) / 0.35657 (new), ratio
    1.0050 (z = −1.9); 108 regions 16 × 16: max |z| 2.92, mean of z² 1.01.
  - **Truncation** (`tools/litho_depth.py`, 4 seeds × 64 spp, paired relative difference at
    max_depth = 128): max_depth 8: −12.8 % (tube), −12.1 % (back 50), −22.1 % (rim 50);
    16: −1.1 / −1.1 / −3.2 %; 24: −0.10 / −0.13 / −0.38 %; **32: −0.003 / −0.005 /
    −0.013 %** (viewer default for this scene). Scattering events: at 256 and more, difference
    **exactly zero** (same seeds: no path reaches 256 scattering events); 64: −2 %.
- **"intérieur"** `scenes.interior()` (m): 4 × 5 × 2.7 m living room, window onto a
  **CIE D65** sky (`D65`, CIE table at 5 nm step, `data/cie_d65.txt`; computed xy
  (0.3126; 0.3292) against published (0.3127; 0.3290); same ratios as Mitsuba's
  `d65`) and a 5778 K sun of 0.53°, 8 2700 K lamps under opaque lampshades (one of them
  hidden behind the sofa), 2 WS2812B ribbons of 60 LEDs, varnished floor (parquet under a
  GGX dielectric plate α = 0.3). 739 lights.
- **"verrerie"** `scenes.glassware()` (m): dark room, table, stemmed glass (`lathe`,
  revolution mesh with smoothed normals, sharp edges duplicated) and N-BK7 tumbler,
  N-SF11 prism and ball, 3000 K spot in a black tube.
- Tests: `tests/test_scenes_phase4.py` (13 tests, ≈ 2 s): closed and oriented solid,
  exact volume, triangle count; capsule, `transformed`, `merge`; dominant
  wavelength of fine lines and of the fitted chips; datasheet intensities; flux,
  orientation, spacing and position of the chips for both layouts; tube variant =
  geometry of the old scene; `lathe`; D65; the two other scenes render.

## Diagnostics (phase 4, step 3)

Separate entry point `render_diag` (`shaders/diag.slang`, `pathtracer/diag.py`,
`DiagRenderer`), link-time mask `DIAG`: the engine kernels are compiled with
`DIAG = 0` (same bits as phase 3, checked after each hook). Measurements:
`python tools/diag_eval.py --study parts|nee|flicker|sharpness|timing|others|all`, results
in `renders/phase4_diag.json`.

| Oracle (`DIAG` bit) | What it removes | How |
|---|---|---|
| all lights (`ALL_LIGHTS`) | the light choice | at each NEE vertex, one shadow ray per light, summed; MIS weight of the emission without the pmf |
| dense λ (`lam_passes=4`) | spectral noise | 4 passes of 4 λ shifted by 1/16 that replay the same draws (refused if the geometry depends on λ: `check_lambda_independent`) |
| λ per light (`lam_source`) | part of the spectral noise, at zero cost | λ ∝ (Σ emissions × area) × (x̄ + ȳ + z̄), CDF constant per 1 nm bin, 5 % uniform, weight (1/400)/p(λ) |
| splitting (`SPLIT`, K) | the walk after the 1st scattering | same prefix replayed, re-seeded at the 1st scattering; V(K) = a + b/K extrapolated |
| counters (`COUNT`) | — | shadow rays drawn, visible, Y contributed, per face class |
| caustic class (`CLASS`) | — | emission reached by a draw after diffuse then specular(s) (LS⁺D…) |

All oracles keep the expectation of the ordinary render (`tests/test_diag.py`).

**Noise breakdown on the lithophane** (320×180, 8 seeds; V = relative variance per
sample; ratio to the base, whole image / median of the 16 × 16 regions; efficiency
= gain in V × time ratio):

| | dense λ | λ per light (efficiency) | all lights (efficiency) | volume K = 64 (median of regions) |
|---|---|---|---|---|
| back, N = 10 | 0.54 / 0.58 | 0.65 / 0.74 (×1.60) | 0.062 / 0.083 (×0.74) | 0.026 |
| back, N = 50 | 0.50 / 0.52 | 0.61 / 0.68 (×1.70) | 0.031 / 0.035 (×0.64) | 0.027 |
| back, N = 200 | 0.52 / 0.51 | 0.63 / 0.64 (×1.58) | 0.043 / 0.044 (×0.10) | 0.023 |
| rim, N = 10 | 0.53 / 0.58 | 0.64 / 0.67 (×1.53) | 0.13 / 0.14 (×0.37) | 0.032 |
| rim, N = 50 | 0.51 / 0.54 | 0.64 / 0.67 (×1.54) | 0.11 / 0.12 (×0.20) | 0.031 |
| rim, N = 200 | 0.52 / 0.52 | 0.64 / 0.65 (×1.55) | 0.23 / 0.24 (×0.02) | 0.030 |

Nested sequence (share of V removed, whole image): λ 46 to 50 %; then the choice of
lights 38 to 50 %; then the walk in the volume 1.6 to 13 % (K → ∞, extrapolated from K = 8);
remainder 0.25 to 1.1 %. The volume alone removes 62 to 93 % of V on the whole image but 97 to 98 %
per region (median): the image mean is dominated by a few heavy-tailed regions.
Base cost: ≈ 1.7 ms per spp at 320×180.

**NEE** (counters; per pixel sample, N = 10, 50, 200):
- `"dos"` (back): from the relief (normal −z), 0.046 shadow ray drawn, **none visible**;
  from the edges, 0.072 drawn, none visible; from the flat face turned toward the
  LEDs, 0.094 to 0.104 drawn, **all visible**, 51 to 79 % of the image Y; walls: 0.051 to
  0.056, all visible. 42 to 45 % of the shadow rays drawn are lost. The plan's finding is
  confirmed.
- `"pourtour"` (rim): **no** shadow ray drawn from the piece (all chips are on the
  wrong side of its faces); only NEE from the walls lights it.

**Time per frame** (on AC power, lithophane, ms; raw / + OIDN `fast`):

| | 1 spp | 4 spp |
|---|---|---|
| 720p, back N = 50 | 14.0 / 23.9 | 49.6 / 64.4 |
| 720p, rim N = 200 | 14.2 / 25.0 | 50.0 / 63.1 |
| 1080p, back N = 50 | 29.7 / 48.2 | 106.9 / 135.4 |
| 1080p, rim N = 200 | 33.4 / 54.7 | 107.9 / 136.7 |

**Flicker** (`tools/camera_path.py`, lateral tracking and pan, 60 frames,
640×360, accumulation reset to zero at each frame; F = mean |ΔD − ΔR| / mean R,
reference 1024 spp per frame): back N = 50: raw 2.59 (1 spp) / 2.46 (4 spp), OIDN `fast`
0.73 / 0.74; rim N = 50: raw 2.39 / 2.16, OIDN 0.53 / 0.54. OIDN divides F by 3.5 to
4.5 but 4 spp improve almost nothing: the lithophane variance remains too
large for OIDN.

**Sharpness and energy after OIDN** (640×360; reference 16384 spp in two halves;
cross spectra: signal = Σ Re(F_R1 F_R2*), transfer H = Σ Re(F_D F_R*)/signal):
- camera-side relief: the photo has detail (band 0.05–0.1 cycle/px: 6 % of the
  power of the 0–0.05 band; 0.7 % in the 0.2–0.25 band). H in the 0.05–0.1 band: at
  best 0.39 (`fast`, 16 spp, AOV), 0.19 without AOV; 0.04 to 0.14 at 4 spp; ≤ 0.02 beyond
  0.2 cycle/px whatever the configuration. The normal (AOV) helps: the front face carries
  the relief.
- light-side relief: no detail beyond the first band (≤ 0.4 %); H is meaningless
  there.
- **energy** (back N = 50, 320×180, 6 seeds, mean Y / reference): raw 0.84–1.21 (1 spp),
  OIDN `fast` with AOV **0.40–0.49** (1 spp), 0.69–0.80 (4 spp), 1.01–1.11 (16 spp); without
  AOV 0.32–0.38, 0.48–0.53, 0.63–0.68. On this heavy-tailed scene, OIDN treats
  the energy of rare paths as noise.

**Other scenes** (short version, 320×180, 8 seeds):
- "intérieur": λ per light 0.97 / 1.02 (nothing to gain); all lights
  0.76 / 0.48 (median of regions); flicker (20 frames, reference 256 spp) at 4 spp: raw 0.64, OIDN `fast` 0.155.
- "verrerie": λ per light 0.024 on the whole image (one firefly in the base),
  0.96 per region. **Caustic paths** (diffuse → specular(s) → light; 160×90, 64
  seeds × 4096 spp): 8.0 ± 0.4 % of Y, but **96 % of the variance** of the image
  mean between seeds (53 % of the sum of per-pixel variances at 64 spp). Fringes
  (saturated and bright pixels of the reference, saturation / reference): raw 4 spp 1.68
  (noise saturates), OIDN `fast` 1.02. Polarization contrast (I₀ − I₉₀)/(I₀ + I₉₀) on
  the highlights (mean |C_ref| = 0.29, 1.3 % of pixels), relative to the reference: raw
  4 spp 0.13, OIDN `fast` 0.45 (half lost).

**GRIS** (Lin et al., "Generalized Resampled Importance Sampling", *ACM TOG* 41(4),
art. 75, 2022, DOI 10.1145/3528223.3530158; text read): the target function can be a
luminance p̂ᵢ = |fᵢ| (§6.1); vector-valued f: convergence is only guaranteed in luminance
and the evaluated contribution "may include color noise"; the authors recommend
the explicit mean of the T contributions (§6.5, eq. 46–47). Spectral is only cited
as an application of shift functions [Petitjean et al. 2018] (§2); the idea
"resample between wavelengths or use hero wavelengths" is a perspective
(§10.1), not a method of the paper.

## Temporal mode (iteration 3, step 1)

Goal of iteration 3 (`BUT.md`, goal B): an interactive spectral demo, ≥ 30 frames/s at 720p
denoising included. Until now, the viewer reset accumulation to zero at each
movement. `TemporalFilter` (`temporal.py`, `shaders/temporal.slang`) now reuses
previous frames.

```python
from pathtracer.temporal import TemporalFilter
tf = TemporalFilter(r, n_max=32, spatial="atrous")       # spatial: None | "atrous" | "oidn"; clamp=k
enc = r.device.create_command_encoder()
enc = tf.step(enc, camera, spp=2, moving=True)           # renders a frame, updates the history
tf.compose(enc)                                          # → r.output (view="auto"|"historique"|"filtré"|"exact")
r.device.submit_command_buffer(enc.finish())
```

**Two modes.**
- **In motion:**
  1. Each frame is rendered into `frame` by the same `render` kernel
     (`Renderer.render(target=…)`).
  2. A G-buffer shoots a primary ray at the pixel center: position, normal and
     material of the first hit, plus the RGB albedo for OIDN.
  3. The temporal pass reprojects the world position into the previous camera. The 4
     bilinear neighbors are validated one by one (same material, normals within ≈ 25°,
     plane distance ≤ 2 % of the camera distance), then their weights are
     renormalized.
  4. The history is kept as **sums** (not means), capped at `n_max` frames.
     The moments of Y are also kept for the variance (estimated over the 3 × 3 neighborhood
     while the history has fewer than 4 frames).
  5. Spatial filter of choice:
     - à-trous 5 × 5 (B3), 5 iterations, stops on the normal (σn = 128), the tangent
       plane and the luminance (σl = 4 × standard deviation of the variance smoothed over 3 × 3);
     - OIDN `fast` on the history.
- **When still:**
  - Exact accumulation (`r.accum`) restarts from zero at the first still frame, with a
    new seed. Each frame is added to it with the same operations as
    `Renderer.render`, hence **bit-identical** to the ordinary render of the same seed (tested).
  - The display cross-fades from the filtered image to the exact image between 32 and 128 exact
    spp. If the denoiser is checked, the exact image goes through OIDN `high`.
  - Meanwhile, the history continues without a cap.

Inspiration: SVGF, C. Schied, A. Kaplanyan, C. Wyman, A. Patney, C. R. A. Chaitanya,
J. Burgess, S. Liu, C. Dachsbacher, A. Lefohn, M. Salvi, "Spatiotemporal Variance-Guided
Filtering: Real-Time Reconstruction for Path-Traced Global Illumination", *Proceedings of
High Performance Graphics 2017* (NVIDIA Research page read on 2026-12-10: title, authors,
abstract). The body of the paper could **not** be read: PDF beyond the size limit of the
tool, ACM page refused. The choices above are therefore our own, not a verified
reproduction of the paper:
- values σn = 128 and σl = 4, 5 iterations;
- mean by sample count capped, instead of an exponential mean;
- no albedo demodulation;
- unfiltered history.

`demo` scene (`scenes.demo`, meters): thin light bars (6500 K) in front of a dark wall,
N-SF11 prism apex toward the camera, N-SF11 ball, "jade" sphere (n = 1.61, medium
σs = 12 m⁻¹, g = 0.3, low spectral σa in the green; illustrative values), faint 6500 K
panel. 1.9 ms per spp at 720p. Dispersion is visible **through** the glass: each bar
spreads into a spectrum. A spectrum **projected** onto the wall by a light beam (tried:
6 mm sphere at the bottom of a tube, prism at minimum deviation, Snell trace checked)
is an L S S D E caustic. The path started from the camera almost never finds it:
invisible at 512 spp. That is the caustics step.

### Measurements (`tools/temporal_eval.py` → `renders/iter3_temporal.json`)

Conditions: 720p, 2 spp per frame, `lateral_pan` trajectory (48 frames, 8 warm-up),
reference at 256 spp at each position, 2 seeds, on AC power. F: flicker from
iteration 2. Error: relative RMS on Y. "Glass": pixels whose first hit is a
dielectric (jade included). "Disoccluded": pixels whose history was just rejected
(0.6 % of pixels).

| scene | variant | ms / frame | F | energy | error | per-region bias | disoccluded | glass |
|---|---|---|---|---|---|---|---|---|
| demo | raw (old viewer) | 6.5 | 0.364 | 1.000 | 0.272 | 0.8 % | | |
| | OIDN fast alone (old) | 12.3 | 0.265 | 0.987 | 0.171 | 3.1 % | | |
| | history alone | 15.1 | 0.238 | 1.001 | 0.171 | 0.5 % | 0.52 | 0.76 |
| | **à-trous** | 10.4 | **0.235** | 0.983 | 0.191 | 1.5 % | **0.22** | 0.83 |
| | OIDN fast on history | 17.5 | 0.232 | 1.001 | 0.170 | 0.6 % | 0.40 | 0.75 |
| | à-trous + clamping k = 4 | 10.7 | 0.233 | 0.961 | 0.192 | 2.9 % | 0.22 | 0.86 |
| vitrine | raw | 5.1 | 0.275 | 1.000 | 0.119 | 0.8 % | | |
| | OIDN fast alone | 12.4 | 0.073 | 1.008 | 0.080 | 2.5 % | | |
| | history alone | 8.5 | 0.076 | 1.004 | 0.063 | 0.4 % | 1.04 | 0.65 |
| | **à-trous** | 9.4 | **0.059** | 0.998 | 0.064 | 0.6 % | 0.92 | 0.68 |
| | OIDN fast on history | 15.9 | 0.080 | 1.005 | 0.083 | 0.5 % | 0.80 | 0.63 |
| verrerie | raw | 3.9 | 0.927 | 1.008 | 13.0 | 13.1 % | | |
| | OIDN fast alone | 12.4 | 0.301 | 0.919 | 0.98 | 33.3 % | | |
| | history alone | 11.8 | 0.491 | 1.023 | 1.41 | 8.4 % | 0.90 | 1.51 |
| | **à-trous** | 8.9 | 0.310 | 0.937 | 0.98 | 12.1 % | 0.25 | 1.00 |
| | à-trous + clamping k = 4 | 9.1 | 0.279 | 0.876 | 0.98 | 47.9 % | 0.25 | 1.00 |

(OIDN fast on history without AOV: within 0.01 of the version with AOV everywhere; details
in the JSON.) GPU time per pass in the viewer, 720p: G-buffer 0.2 to 0.4 ms,
temporal pass 0.4 to 0.5 ms, à-trous 2.7 ms. The wall times above include
waiting for the GPU at each frame; they vary by a few ms from one variant to another for no
reason related to the variant (history alone slower than à-trous on `demo`).

Reading:
- **Budget met.** All variants stay under 18 ms per frame at 720p and 2 spp, for
  a target of 33 ms.
- **À-trous adopted by default.**
  - It has the lowest flicker on `demo` and `vitrine` (×1.5 and ×4.7 lower than
    raw) and on disoccluded pixels. It is also the cheapest variant.
  - Its flaw: it **loses energy** when the noise has a heavy tail (−1.7 % on
    `demo`, −6 % on `verrerie`). The luminance filter pulls peaks toward their neighbors
    without returning the favor.
- **OIDN on the history brings almost nothing** compared with history alone (F
  0.232 instead of 0.238 on `demo`, 0.080 instead of 0.076 on `vitrine`). It costs
  ≈ 7 ms more than à-trous.
- **Clamping worsens the bias** (−4 % energy on `demo`, −12 % on `verrerie`) for a
  small flicker gain: off by default.
- **Weak point: glass.** On glass pixels, the error is 0.65 to 0.83 on `demo`
  and `vitrine`, i.e. 4 to 11 times that of the image (on `verrerie`, the whole image is already at
  ≈ 1). Reprojection follows the glass surface, not the refracted image, so
  the history trails. Yet this is where the demo effects live (dispersion, jade).
  Follow-up: next section (step 2).
- **OIDN brightens `demo`.** Even through the classic phase 3 path, it brightens it by
  12 % (light bars 2 to 3 pixels wide; vitrine: ±0.5 %). Measured at 320 × 180
  at 2 and 32 spp, not corrected.

## History through glass (iteration 3, step 2)

In step 1, the history of a glass or mirror pixel follows the glass **surface**. But
the image seen through it (refracted bars, reflections) moves differently. `TemporalFilter(…,
through_glass=True, search_radius=4, search_k=2)` (default; "à travers le verre" checkbox of the
viewer) now follows the **seen** point.

1. **G-buffer.** From a smooth first hit (glass without medium, mirror, conductor,
   polarizer), the G-buffer ray follows the specular chain:
   - at fixed λ = 550 nm, hence without randomness: same sequence from one frame to the next;
   - at each glass interface, the dominant Fresnel lobe (transmission if T ≥ R;
     total reflection → reflection);
   - at most 8 interfaces, then stop at the first non-specular vertex, or on a rough
     dielectric or one filled with a medium (the jade).

   Two extra textures: `vpos` (seen point, path length) and `vnrm` (seen normal,
   key). The key encodes the seen material and the sequence of interfaces (number, transmitted or
   reflected). Without a chain, key = material and seen point = first hit.
2. **Search.** For a pixel with a chain, we search within ± R pixels around the
   reprojection of the surface:
   - the previous pixel with the same key (and same first material) whose seen point is
     closest, within k times the pixel footprint at the seen point (measured on the neighbors);
   - then the **sub-pixel** position, by least squares on the local gradient of the seen point;
   - then a bilinear read, whose neighbors are validated one by one (same key, close
     seen point).
3. **Seen point at infinity** (the background, through the prism): reprojection of the surface, as in
   step 1, requiring the same key. The engine's environment is uniform: the followed lobe
   brings the same luminance everywhere, and what varies comes from the other lobes (reflection
   of the surface).
4. **À-trous filter.** The "normal" and "plane" stops use the seen point; neighbors
   must have the same key.

Pixels whose first hit is not specular keep exactly the step 1 computation:
same bits, tested. Dispersion is only followed at 550 nm: the other λ see
elsewhere, and this is approximate.

Two attempts abandoned along the way, for the record:
- **Nearest read**, without sub-pixel position (first version). From one frame
  to the next, it was less accurate than the surface: rounding to ±0.5 px matters more than
  parallax, which is below the pixel.
- **Seen point at infinity matched by the key alone**, without threshold. This gave false
  matches at the prism edge (black pixels).

### Measurements (`tools/temporal_eval.py`)

**Full pipeline** (`--variants "historique (surface)" historique "à trous (surface)" "à
trous" --out renders/iter3_verre.json`). Same conditions as in step 1: 720p, 2 spp per
frame, `lateral_pan` over 48 frames, reference at 256 spp, 2 seeds, on AC power.
"(surface)" denotes the step 1 reprojection. "Refraction" and "reflection" are the
chain pixels whose first interface transmits or reflects, according to the same masks
for all variants:

| scene | variant | F | energy | error | refraction | reflection |
|---|---|---|---|---|---|---|
| demo (refr. 4.7 % of pixels) | à-trous (surface) | 0.235 | 0.983 | 0.191 | 0.84 | |
| | **à-trous** | **0.231** | 0.981 | **0.187** | **0.68** | |
| | history (surface) | 0.238 | 1.001 | 0.171 | 0.76 | |
| | history | 0.237 | 0.999 | 0.173 | 0.81 | |
| vitrine (refr. 4.0 %, refl. 2.4 %) | à-trous (surface) | 0.059 | 0.998 | 0.064 | 0.74 | 0.67 |
| | **à-trous** | **0.055** | 0.999 | **0.054** | 0.73 | **0.24** |
| | history (surface) | 0.076 | 1.004 | 0.063 | 0.70 | 0.53 |
| | history | 0.073 | 1.005 | 0.058 | 0.85 | 0.23 |
| verrerie (refr. 3.9 %) | à-trous (surface) | 0.310 | 0.937 | 0.98 | 1.00 | |
| | à-trous | 0.300 | 0.923 | 1.06 | 1.00 | |
| | history (surface) | 0.491 | 1.023 | 1.41 | 1.49 | |
| | history | 0.474 | 1.010 | 1.50 | 1.53 | |

(Reflection for `demo` and `verrerie`: 0.03 % of pixels, not significant.)

Cost, measured in the viewer at 720p on `demo`:
- G-buffer: 0.42 ms (0.2 to 0.4 ms in step 1);
- temporal pass: 0.58 ms (0.4 to 0.5 ms).

The wall times of `tools/temporal_eval.py` doubled on `verrerie` for **all**
variants, surface included (22 to 28 ms instead of 9 to 12). The step is therefore not the
cause: the machine was slower that evening (the test suite varied from 58 to 111 s).

**Reprojection alone** (`--reproj 1 8 --variants --seeds 1 --width 320 --height 180
--ref-spp 4096 --out renders/iter3_verre_reprojection.json`). The pipeline error mixes
noise and trail, and the bilinear reprojection of the surface averages 4 neighbors, which
reduces the variance. To isolate the trail:
- the **reference** of position i − n is put into the history;
- n camera steps are chained;
- the result is compared with the reference of position i, on the pixels that keep their history
  with both methods.

Floor: difference between two independent references. The format is reduced so that this
floor stays low.

| scene | pixels | n | surface | chain | floor | no reprojection |
|---|---|---|---|---|---|---|
| demo | refraction | 1 | 0.47 | 0.49 | 0.08 | 1.13 |
| | | 8 | 0.80 | **0.77** | 0.08 | 2.04 |
| vitrine | refraction | 1 | 0.21 | 0.25 | 0.12 | 0.54 |
| | | 8 | 0.54 | **0.44** | 0.12 | 1.23 |
| | reflection | 1 | 0.13 | 0.21 | 0.02 | 1.00 |
| | | 8 | 0.45 | **0.43** | 0.02 | 1.39 |
| verrerie | refraction | 8 | 0.98 | 1.00 | 1.12 | 1.11 |

Reading:
- **Real but modest gain.** With the default filter (à-trous), tracking lowers the error
  on the refraction of `demo` by 19 % and on the reflections of `vitrine` by 64 %. The error of the
  whole `vitrine` image drops by 15 %, and F drops a little on all three scenes.
- **Trail.** From one frame to the next, tracking is no better than the surface: the
  parallax of one step is below the pixel, and resampling dominates. Its advantage
  shows on the **cumulated** trail (8 frames: −19 % on the refraction of `vitrine`).
- **Far from the floor.** Both methods stay 6 to 10 times above the floor on
  `demo`. At 320 × 180, the 2 cm bars are 1 to 2 pixels wide, and any resampling of
  such a fine detail is costly. Dispersion is only followed at 550 nm.
- **History alone.** Without a spatial filter, tracking worsens refraction (a sharper
  read, hence noisier than the bilinear blur of the surface).
- **`verrerie`.** Both methods are at the level of the reference noise; energy loses
  1.4 points with the à-trous filter. No conclusion.

## Thin films (iteration 3, step 3)

```python
from pathtracer import ThinFilm, ThinSheet
soap = ThinFilm(1.33, 650.0, slope_nm=-520.0, axis=(0, 1, 0), swirl=0.45, swirl_freq=5.0)
scene.add(Sphere((0, 1, 0), 0.3), ThinSheet(soap))                         # soap bubble
ar = ThinFilm(1.38, ThinFilm.quarter_wave(1.38, 550.0))                    # MgF2 anti-reflective
scene.add(vitre, Dielectric(GLASSES["N-BK7"], coating=ar))                 # coated smooth glass
scene.add(Sphere((1, 0.2, 0), 0.2), Conductor("Cu", roughness=0.15, coating=ThinFilm(2.0, 140.0)))
```

Demo scene: `python -m pathtracer.viewer --scene irisations` (`scenes.iridescence`).
It contains two draining, swirling bubbles, a bare N-BK7 window pane and an
anti-reflective coated one, a puddle of water under an oil film, and two oxidized copper spheres (smooth and
rough). `iridescence(films=False)` gives the same objects without a film. "ombres à travers
les bulles" checkbox in the viewer.

**Physics.** A single layer, Airy formula in complex amplitudes, per polarization
(`optics.slang`, `film_amplitudes`):
r = (r01 + r12 φ²) / (1 + r01 r12 φ²) and t = t01 t12 φ / (1 + r01 r12 φ²),
with φ = exp(−iβ) and β = 2π d n1 cos θ1 / λ.
- n − ik convention, like the conductor: roots n cos θ with imaginary part ≤ 0, so that
  the wave decays in an absorbing film.
- Fresnel in the Verdet convention: a = n cos θ (s), b = cos θ / n (p).
- Dielectric substrate (total reflection included) or conductor (n2 − ik2).
- Second derivation for the tests: characteristic matrix of one layer (Abeles form,
  `tests/refs_films.py`), after S. J. Byrnes, "Multilayer optical calculations",
  arXiv:1603.02720 (checked on 2026-12-11). The `tmm` package by the same author (MIT, 0.2.0) is
  not used.

**Materials.**
- `ThinFilm(ior, thickness_nm, slope_nm, axis, swirl, swirl_freq)`: transparent film.
  Thickness d = max(0, (d0 + slope · (n_outgoing · axis)) · (1 + swirl · fbm(freq · p))). The
  slope gives the drainage (bubble thinner at the top). The swirls come from a 3D value
  noise (3 octaves) in world position, hence fixed for reprojection. A numpy copy
  (`film_fbm`, `thickness_at`) serves as a reference for the tests.
- `ThinSheet(film)`: free sheet in air (n0 = n2 = 1). It reflects, or lets itself be
  crossed without deviation.
- `Dielectric(…, coating=)`: coated **smooth** glass. The film is on the side the ray comes from
  (n0 and n2 swapped when seen from the inside); the refracted direction is that of the bare interface
  (parallel faces).
- `Conductor(…, coating=)`: oxidized metal, smooth or rough (Airy evaluated at the microfacet).
  `aov_albedo` = Airy R at normal incidence, at thickness d0.
- `FilmData` table (32 bytes) bound in `SceneData`. Its index is stored in the high bits
  of `flags` (`FLAG_FILM`), so `MaterialData` does not change. Link-time constant
  `HAS_FILMS`: without a film, the branch disappears.

**Reflection / transmission choice** (coated glass, sheet). P = mean of R(λk) over the
4 λ; weight R(λk)/P or (1 − R(λk))/(1 − P), always ≤ 4. This choice does not depend on the hero:
the ratios of the media spectral MIS stay unchanged. When the hero is alone, P =
R(hero). Dispersive glass in transmission: secondary λ dropped, like bare glass.
With P = R(hero), the old engine had weights up to 3·10¹³; here, 8 seeds ×
400,000 paths on the bubbles (`tools/films_eval.py`) give:

| point | relative variance, P = mean | P = R(hero) | ratio (range over 8 seeds) | max / mean: mean / hero |
|---|---|---|---|---|
| bubble 0 (center) | 12.1 | 71.7 | ×5.9 (2.0 – 19.7) | 69 / 8,844 |
| bubble 1 (top) | 20.8 | 467 | ×22.5 (10.9 – 47.1) | 29 / 15,608 |
| bubble 2 (small) | 10.8 | 497 | ×46.0 (9.2 – 219) | 47 / 30,276 |

Means compatible (|z| ≤ 1.8). The advantage holds on all seeds, but the range is
wide, because of the heavy tails of the choice by the hero.

**Shadows through bubbles** (`Renderer(sheet_shadows=True)`, default; constant
`SHEET_SHADOWS`). The shadow ray crosses the `ThinSheet`s, at most 8, multiplying by
1 − R(λ, θ). So that NEE and BSDF sampling do not count the same paths twice, a sheet
**crossing** becomes a null interface: `pdf_prev`, `p_prev`,
`count_emission` stay those of the last real vertex, and the crossing does not count in
`max_depth`. A reflection on the sheet remains an ordinary delta vertex. On the floor under the
large bubble (8 seeds × 400,000 paths): relative variance ÷ 4.6 to 5.3 (range 4.0 –
5.7), means compatible (|z| ≤ 1.4). **Polarized mode**: sheets stop the shadow
rays, and the crossing becomes a delta vertex again (no Mueller matrix in NEE).
This is correct, but noisier under the bubbles.

**Polarized mode.** Mueller forms (m00, a, c, sn) drawn from the complex amplitudes: z =
x_p conj(x_s), same conventions as `conductor_mueller`. They serve in reflection (r_s,
r_p) and in transmission (t_s, t_p; the energy factor, common to s and p, disappears from the
normalized form), for coated glass, the sheet and coated metal. A thick metallic film
gives back the bare conductor, which fixes the sign of the phase, hence that of sn.

**Temporal mode.** The sheet and coated glass are specular in the G-buffer chain. The
dominant lobe is decided on the film R at 550 nm; a sheet is crossed without
deviation, with a "transmitted" bit in the key. The AOVs cross the sheet (albedo 1,
like glass).

**Two singular points** (found while rendering the scene: one NaN pixel out of 48 × 256 spp,
1280 × 720). The MgF₂ coated glass was hit from the inside exactly at the film's critical
angle, in float32: a1 = n1 cos θ1 = 0, so r01 = 1, r12 = −1, φ = 1, and the Airy form
gives 0/0 while the physical limit is finite. A NaN on an already dropped secondary λ
is enough to poison the path (0 × NaN). Fix: exact a1 = 0 becomes a barely
evanescent mode, |a1| = 1e-4 (deviation from the limit < 1e-3). Likewise, exactly grazing incidence
on a zero-thickness bubble gives a0 = a2 = 0: cos θ0 is raised to 1e-3. Test:
`test_film_singular_points_are_finite`, which sweeps ±3000 ulp around the critical cos, with
indices that are exact squares in float32; otherwise the residual n1² − s² never falls to 0. Two
mutations.

**Out of scope**:
- **rough** dielectric + film, refused with a message: the GGX
  reflection / transmission sampling would have to change;
- multilayers, absorbing films, `Mirror` + film;
- no coherence length: under broadband light, the integral over λ already erases
  the fringes of thick films. This is reasoning, not a measurement. The price is a color
  noise that grows with thickness.

### Measurements (`tools/temporal_eval.py`, `tools/films_eval.py`)

On AC power, 2026-12-11. Paired measurements in the same session.

**Render alone** (no filter), 1280 × 720, 2 spp per frame, median of 5 alternating passes of
60 frames:

| `irisations` | ms per frame | range |
|---|---|---|
| no film (`films=False`) | 2.20 | 2.18 – 2.45 |
| films, opaque shadows (`sheet_shadows=False`) | 3.50 | 3.48 – 3.71 |
| films, shadows through bubbles (default) | 5.83 | 5.81 – 5.86 |
| films, polarized (opaque shadows imposed) | 5.46 | 5.45 – 5.49 |
| no film, polarized | 2.63 | 2.61 – 2.63 |

The plan estimated less than 0.3 ms for Airy and 0.5 to 1.5 ms for the shadows: the measurement gives
+1.3 ms for the films, then +2.3 ms for the shadows. The films cost more than Airy alone:
bubble crossings do not count in `max_depth`, so paths get longer.
With shadows, **every** shadow ray of the scene goes through a `trace_closest` loop
instead of `visible()`, even if it crosses no bubble.

**Full pipeline** (`tools/temporal_eval.py --scenes irisations irisations-sans-film demo
--variants brut "à trous" "à trous, sans ombres à travers les bulles" "à trous, polarisé" --out
renders/iter3_films_temporal.json`). Same conditions as in steps 1 and 2: 720p, 2 spp per
frame, `lateral_pan` over 48 frames, reference at 256 spp, 2 seeds. Wall times. "Film":
pixels whose first hit carries a thin film (13.4 % of the image).

| scene | variant | ms per frame | F | energy | error | error, film | energy, film |
|---|---|---|---|---|---|---|---|
| irisations | raw | 10.3 | 0.699 | 1.000 | 0.528 | | |
| | **à-trous** (default) | 15.3 | 0.107 | 0.984 | 0.139 | 0.229 | 0.970 |
| | à-trous, opaque shadows | 13.2 | 0.107 | 0.984 | 0.138 | 0.226 | 0.970 |
| | à-trous, polarized | 15.4 | 0.107 | 0.985 | 0.138 | 0.227 | 0.976 |
| irisations-sans-film | raw | 5.4 | 0.669 | 1.000 | 0.425 | | |
| | à-trous | 12.3 | 0.095 | 0.988 | 0.119 | | |
| demo | à-trous | 13.0 | 0.231 | 0.981 | 0.187 | | |

Reading:
- **Budget met.** All variants stay under 16 ms per frame at 720p, far from 33 ms;
  the plan's stop threshold was 25 ms. `demo` does not change: 13.0 ms, against 13.2 ms in step 2
  (`renders/iter3_verre.json`).
- **Shadows through bubbles: no visible gain in temporal mode**, for 2.1 ms.
  F and the error are identical. Their gain (variance ÷ 5) concerns the floor under the bubbles,
  a small region that the à-trous filter already smooths. They stay enabled by default, as
  planned, but this is the first item to cut if the budget tightens. A cheaper lead:
  first test opaque occluders with `visible()` (instance mask), and
  walk the sheets only if the way is clear.
- **Film pixels**: error 0.23 against 0.14 for the whole image, and energy at −3 %. This
  shows on `iter3_films_temporel.png`: in motion, the bubble bands are blurry, and
  the reflections seen through the bubble smear. The oxidized metals and the puddle stay
  sharp. Probable explanation, not measured: through a bubble, the G-buffer sees the wall
  behind it (the sheet is crossed). The "normal" and "plane" stops of the filter
  therefore apply to the wall, which is uniform, and only luminance variations hold back the
  blending of the colored bands. This is the denoiser's next weak point, not a
  physics one.
- **Bit-identical without film**: `tools/bench.py --ref-shaders tools/ref_shaders/iter3_etape2`:
  the 73 bit-for-bit comparisons are identical to the frozen step 2 copy (vitrine,
  Cornell, polarisation, lithophanie, intérieur, verrerie; polarized or not, NEE or not, AOV
  or not; `render_diag`). Speed (same tool, `--no-pt0`, 256 spp, median of 5 passes,
  ns per sample, current / frozen copy): at 1080p, meshed Cornell 1.122 / 1.122,
  analytic 1.318 / 1.320, + 1 M triangles 1.501 / 1.501; at 800 × 600, from −1.9 to −0.6 %,
  with overlapping ranges. Without a film, the branch disappears (`HAS_FILMS`).

Images: `renders/iter3_films_ref.png` (1024 spp), `renders/iter3_films_sans_film.png` (1024
spp), `renders/iter3_films_temporel.png` (temporal mode, à-trous, frame 24 of the
trajectory).

## Glass box scene (iteration 3)

```bat
.venv\Scripts\python.exe -m pathtracer.viewer --scene boîte
rem final images and measurements (on AC power) -> renders\iter3_boite*.png, renders\iter3_boite.json
.venv\Scripts\python.exe tools\boite_render.py [--spp 4096] [--quick]
rem truncation (max_depth, sheet_cross_max) -> renders\iter3_boite_depth.json
.venv\Scripts\python.exe tools\boite_depth.py
```

An IKEA 365+ glass food container (medium size, rectangular), photographed in a
studio. It contains water in which a little dish soap is dissolved: foam on the surface,
a few large iridescent bubbles, air bubbles stuck to the bottom and walls, droplets on the glass
and on the floor. Everything is in **millimeters** (`pathtracer/tupperware.py`, `pathtracer/foam.py`,
`scenes.boite`). Arguments of `tupperware.build`: `level` (water level, 30 mm),
`turbidity_per_m` (3 m⁻¹), `foam`, `bubbles`, `drops`, `backdrop`, `key`, `strips`, `room`.

**What is sourced, what is estimated.** Read on 2026-12-11:
- dimensions published by IKEA (1.0 L, 21 × 15 cm, height 6 or 7 cm depending on the pages, "heat resistant
  glass"). Everything else about the box is **estimated**: thicknesses, radii, draft, and a glass
  body of 52 mm (the 6–7 cm are assumed to include the lid). The cavity is 1.15 L flush with
  the lip, so 1.0 L corresponds to 87 % filling: plausible;
- the glass is **assumed** borosilicate. Indices from the SCHOTT BOROFLOAT 33 datasheet (6 lines,
  435.8–656.3 nm), fitted by a 3-term Cauchy (`spectral.Cauchy` gains a C/λ⁴ term),
  residuals ≤ 2.2·10⁻⁵;
- water at 20 °C: Sellmeier of Daimon & Masumura 2007 (coefficients from refractiveindex.info, CC0);
  absorption from Pope & Fry 1997 from 380 to 727.5 nm, then Kou et al. 1993 up to 780 nm
  (`data/eau_absorption.txt`, sources in header; omlc.org data, no explicit license).
  The Daimon & Masumura paper was not read, only the compilation;
- soap films: common black film ≈ 50 nm (Pugh, *Bubble and Foam Chemistry*, 2016), fresh
  films of 0.5 to 1.5 µm (Seiwert et al., arXiv:1309.2482). The ranges of each film class
  are **illustrative**;
- meniscus: exact profile on a flat wall (Deserno, "The shape of a straight fluid
  meniscus", 2004). γ = 30 mN/m is taken between the two measured surfactant solutions of
  Seiwert et al. (23 and 35 mN/m). No measurement exists for a commercial dish soap;
- AgX tonemap: minimal implementation by B. Wrensch (iolite-engine.com, MIT license).

**Priority-based nested volumes** (Schmidt & Budge, "Simple Nested Dielectrics in Ray Traced
Images", *JGT* 7(2), 2002; cited from memory, paper not re-read).
`Dielectric(..., priority=k)` (1 to 254). If one dielectric in the scene has a priority, all
become volumes (priority 1 by default) and the `HAS_NESTED` constant is enabled. Otherwise the
kernel is unchanged, bit for bit: `tools/bench.py --ref-shaders tools/ref_shaders/iter3_etape3
--bits-only`.

Each path carries a stack of 4 entries. An entry holds the priority (8 bits), a counter
(4 bits) and the material number. The current volume is the entry with the highest priority. An
interface is **false** in three cases:
- we enter a volume of lower priority than the current one, or already present in the stack;
- we leave a volume that is not the current one, or that is still counted;
- the indices are equal on both sides, without a medium.

A false interface updates the stack, and the ray continues without counting in `max_depth`
(at most 64 per segment). Otherwise the relative index is n_material / n_neighbor. The neighbor is the
current volume on entry, or the one below on exit (air if the stack is empty). The path
becomes dispersive if either of the two is. Absorption and medium are those of the current volume.

The scene uses this without coincident surfaces. Glass (4) wins over air (3), which wins over
water (2). The water bites 0.2 mm into the glass: the contact line is exact. Air
bubbles stuck on bite 0.2 r into the glass, and droplets have their center in the glass. The
Plateau borders are overlapping water capsules; they use the same `Dielectric`
object as the water, hence form a single volume. Known limit: the temporal mode G-buffer
still follows the specular chain as if the other side were air.

**Geometry.**
- `geometry.rounded_rect_lathe(profil (s, y), …)`: each profile point gives the outline of the
  rounded rectangle offset by s, which ensures walls of constant thickness. Smoothed
  normals, with sharp edges beyond 30°.
- Box: 5° draft, 4.5 mm walls, 5 mm bottom, 9 and 8 mm fillets, half-round
  lip.
- Water: the cavity is offset into the glass up to the contact line, then comes the meniscus
  x(z) = ℓc [arcosh(2ℓc/z) − √(4 − z²/ℓc²)] − x(h₀), with h₀ = ℓc √(2(1 − sin θ)) and ℓc = 1.75 mm.
  The draft is taken into account through the effective angle θ + δ.
- Foam (`foam.py`, numpy only):
  - placement: sequential deposit of log-normal radii (median 1.5 mm) according to a density, higher
    against the walls and in patches. Water is visible elsewhere. A second layer rests
    on the first, and 5 large bubbles (6–12 mm) are placed first;
  - each bubble is a **Laguerre cell**: its sphere is cut by the radical planes of
    its neighbors, by the water plane, and by planes tangent to the glass wall, at a step of
    0.25 r in the corners;
  - the shared walls are the intersection disks, cut by the other constraints of the
    two cells. Approximation: these walls are flat;
  - the **Plateau borders** are water capsules placed on all wall edges, at the
    foot of the bubbles and at the glass contact; they are thicker near the water;
  - under the water, each bubble extends into an **air pocket** (volume);
  - the films are `ThinSheet`s, whose thickness depends on the **height** above the water
    (drainage, new mode `ThinFilm(gradient="position", origin=…)`), plus swirls;
  - there are 6 foam classes: from 1.3–2.6 µm at the foot to 0.35–1.1 µm at 8 mm height. The large
    bubbles have 2 classes, which thin down to the black film at the top;
  - for the largest bubble, the softbox reflection falls at about 0.75 r height, where the
    film is 200–500 nm: this is where the colors are most vivid.
- Air bubbles under the water, droplets (`submerged_bubbles`, `droplets`): spheres meshed as
  smoothed icospheres (`spheres_mesh`, 1280 triangles each; `build(spheres="analytic")` for
  exact spheres). Droplets are caps with a contact angle of 40° on the glass, 55° on the floor; the whole
  sphere is placed, and the glass, with higher priority, keeps its material. Numbers and angles
  are **illustrative**.
- Studio:
  - dark gray "cyclo" backdrop (0.18; floor, 300 mm cove, wall);
  - 700 × 500 mm softbox above;
  - two 180 × 600 mm strips behind, outside the frame (edge highlights on the glass, reflections
    in the bubbles);
  - white fill card in front;
  - 5500 K blackbody.

**Settings** (`VIEW_DEFAULTS["boîte"]`, measured by `tools/boite_depth.py`): `max_depth` 48,
`sheet_cross_max` 16, `agx` curve. This measurement compares the mean Y of the box rectangle on
screen (320 × 180, 4 seeds, 64 spp, paired differences) with that obtained with `max_depth` 128
and 128 crossings:

| max_depth | 12 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|
| difference | −9.26 % | −4.02 % | −1.05 % | −0.43 % | **−0.14 %** | −0.06 % (± 0.05) |

| sheet_cross_max | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| difference | −1.32 % | −0.10 % | **−0.005 %** | 0 |

The `SHEET_CROSS_MAX` parameter (sheet crossings at most per segment) has become a
link-time constant: 8 by default, as before, and `Renderer(sheet_cross_max=…)`.

**Tonemap.** `Renderer(curve="clip" | "agx")`, attribute `curve`, "courbe d'affichage" menu of the
viewer; temporal mode (`compose`) applies it too. `clip` stays the default:
the clipping and sRGB from before, measurements unchanged. `agx` takes the exposed linear sRGB. The
GLSL matrices of the original are stored column-major, and the final pow 2.2 is removed: the output
is already encoded for display.

**Turbidity.** Soapy water: very weakly scattering HG medium (σs = 3 m⁻¹, g = 0.9;
**illustrative**), chosen on images. At 1 m⁻¹ nothing is visible; at 5 m⁻¹, a slight haze appears
on the open water, and the dark floor seen through the water brightens.

**Gallery and video.**
- `tools/galerie.py`: the best image of each scene at 1080p, curve and exposure
  chosen on a preview, spp fitted to a time budget. Output: `renders/galerie/`, with
  `galerie.json`.
- `tools/boite_video.py`: 10 s tracking shot on the box (300 frames, 1024 spp, OIDN, fixed
  seed), with resume after a stop. Output: `renders/video_boite/boite.mp4`; encoding goes
  through `imageio-ffmpeg`, installed in `.venv` on 2026-12-11. The camera starts at full speed
  (sine) and slows down on arrival. With a softened start (cosine), the first ~30 frames
  moved by 0.01° each and looked identical. `--duty 0.5` throttles the GPU: after each
  16 spp slice, a pause equal to its compute time. The mean load is then halved,
  the duration doubled, and the PC makes less noise. The power limit cannot be
  set on a laptop GPU, hence this work / pause alternation.

Defect found by the video and fixed: `Renderer.reset()` did not invalidate the OIDN
result. A new accumulation reaching the same spp count therefore took back the old
denoised image, and the first 28 frames of the video were identical. Fix:
`reset()` sets `_denoised_at` back to −1. The test `test_reset_invalidates_denoised` and the mutation
`debruite_perime_apres_reset` cover this case, and the video stops if two successive frames
are identical while the camera has moved by more than 0.1 mm.

### Measurements (`tools/boite_render.py` → `renders/iter3_boite.json`, on AC power, 2026-12-11)

RTX 5060 Laptop, D3D12. Scene construction: 6.6 s (numpy); loading: 1.4 s.
2.63 M triangles, of which 2.19 M for the foam: 1325 bubbles, 2014 walls, 21,582 Plateau
borders. To this are added 160 submerged bubbles and 162 droplets.

| | 720p | 1080p |
|---|---|---|
| ms per spp | 19.2 ± 0.1 | 40.5 ± 0.0 |
| images (`renders/`) | close-ups `iter3_boite_paroi`, `iter3_boite_bulle`: 2048 spp, 69 s and 66 s | `iter3_boite`: 4096 spp, 192 s |

Each image also exists in a denoised version (`_oidn`, OIDN `high`). The following differences are
measured at 720p, with equal settings:
- without foam: 7.3 ms;
- with the submerged bubbles and droplets as **analytic** spheres: 32.9 ms, against 19.5 ms
  meshed (−41 %). Over 4 seeds, the image does not change beyond the noise: mean Y +0.03 % ±
  0.02 on the view, +0.01 % ± 0.02 on the wall close-up. Meshed spheres therefore become
  the default;
- turbidity 3 m⁻¹ against clear water: +5 % (32.7 against 31.2 ms, measured with analytic
  spheres).

Relative noise per pixel (Y), in the box rectangle: 0.45 at 540p and 256 spp, estimated
from two seeds. From this we deduce ≈ 0.22 at 1080p and 4096 spp (in 1/√N). The root mean square is
dominated by rare very bright paths (caustics through the glass and the foam); to the
eye, the 1080p view is clean.

Cost of `HAS_NESTED` on the other scenes: zero. The kernel of the scenes without priority is the
same: `bench.py --bits-only` gives bit-identical buffers on all scenes,
against `tools/ref_shaders/iter3_etape3`.

Known defects:
- the iridescence of the large bubbles is only vivid where they reflect a light on a
  dark background. Elsewhere, the foam seen through them brightens them: this is physical, but
  subtle in the overall view, hence the close-up;
- wall close-up at 2048 spp: residual grain in the water (turbidity scattering and
  caustics);
- the ray origin offset tolerance (5·10⁻⁵ (1 + |p|)) is ≈ 0.005 mm
  at 100 mm. That is 1/40 of the radius of the smallest bubbles (0.2 mm): no visible defect;
- in the overlapping slabs test, each crossing shifts the origin (bias
  +7.5·10⁻⁴ over 20 crossings, documented in the test).

## Tests

`python -m pytest -q`: 285 tests (284 + `test_reset_invalidates_denoised`), 65.1 s on the evening of 2026-12-11 (on AC power; an earlier run: 96 s; the 33 tests of the glass box scene — nested volumes, box, foam, tonemap: 21.0 s). Before: 251 tests, 64.5 s on 2026-12-11 (on AC power; the 25 thin film tests: 15.5 s). Before: 226 tests, 58 s on the evening of 2026-12-10. The same day, two runs
took 110 s, for no reason related to the code: the 15 temporal mode tests take 1.4 s,
and in the morning the 222-test suite took 40.9 s on the first run after the changes
of step 1, of which 1.6 s for the 11 temporal mode tests. Earlier
measurements: 188 tests, ≈ 31 s (RTX 5060 Laptop, D3D12, on AC power, shaders
cached; ≈ 47 s when shaders are recompiled); the 130 tests before phase 4:
24.7 s the same day (21.8 s measured at the end of phase 3); the 58 phase 4 tests:
≈ 6 s. Phase 3: the 17 denoising tests, 1.9 s. Phase 2 measurements: 113 tests, 20.9 s (RTX 5060 Laptop, D3D12; 25.9 s on the first
run, the time to compile the shader variants); the 88 phase 1 tests:
16.7 s, those of phase 2: 5.7 s. float64 numpy references or exact solutions;
statistical tolerances at 4σ.

| File | What is checked |
|---|---|
| `test_spectral.py` | CIE, flat spectrum → white, RGB basis, blackbody, Schott nd and Vd of the 5 glasses, normal dispersion, table lookup by the kernel (including 0.3 nm line), hero λ and Weyl at n ~ 10⁹ |
| `test_optics.py` | Fresnel (normal incidence, s/p, Brewster, total reflection), Snell and reciprocity, orthonormal basis, PCG, cosine / cone / triangle sampling (χ²), ray-sphere intersection |
| `test_microfacet.py` | D and G1 against the published form, normalization, f and pdf against Walter 2007, reciprocity, sampled weight = f cos / pdf, χ² over 300,000 directions |
| `test_furnace.py` | white furnaces: diffuse L = ρ, mirror L = R, glasses n = 1.33 / N-BK7 / N-SF11 L = 1, faceted icosphere, Beer-Lambert on the axis, single rough interface = albedo by quadrature, α = 1e-3, rough mirror |
| `test_lights.py` | light sphere → diffuse plane (exact), square → plane (quadrature), with and without NEE; one-sided emitter; direct view; multiple lights A + B = A then B; unbiased NEE (6 cases) and gain > 1.5 |
| `test_spectral_sampling.py` | correct chromaticity from the 1st sample (16 seeds), sodium line within ±2 %, N-SF11 glass white pixel by pixel; **blue − red contrast** behind an N-SF11 sphere (smooth and rough light edge, reflection) = probes at fixed λ |
| `test_render.py` | determinism, instance → material mapping, Cornell = old engine within ±0.3 %, meshed spheres = analytic |
| `test_scene.py` | validations, light pmf ∝ power, material tables, polarization materials (types, polarizer axis, Au at 548.6 nm = Johnson & Christy) and analyzer validation |
| `test_polarization.py` | kernel Mueller forms = float64 complex Fresnel (dielectric with total reflection; Au, Ag, Cu, Al from 400 to 700 nm); covector update = Mitsuba algebra (rotation direction, product order); exact **Malus law**; tilted polarizer (Korger); reflection on glass at 30°, **Brewster** (s-polarized: zero intensity behind a filter ⊥ s) and 70°, rotated plane of incidence, **polarization degree** = \|Rs − Rp\| / (Rs + Rp); **Fresnel rhomb**: two total reflections → circular light; two metallic reflections (Al then Au, rotated planes) → elliptical light = numpy reference; oblique glass plate; Lambert depolarizes; **polarized white furnaces** (N-SF11 glass sphere and icosphere: S₀ = 1, any analyzer ½; gold: Fresnel R(θ)); rough interfaces (glass, gold) = quadrature; **unpolarized = S₀** without a polarizing interaction; crossed filters I(θ) + I(θ + 90°) = S₀ in the Cornell |
| `test_mitsuba_ref.py` | three scenes against Mitsuba 3.9.1 (`cuda_ad_spectral_polarized`): each 8 × 8 region and each component S₀..S₃ at 4.5σ, mean of z² < 1.6, polarization visible in the scene |
| `test_aov.py` (without OIDN) | Lambert albedo = ρ (0.37 exact; RGB (0.2; 0.5; 0.8) within 0.03: round trip through the RGB basis); normals of a tilted plane unit-length, = geometric normal, **in world space** (rotated camera), turned toward the camera; shading normal ≠ geometric; analytic sphere (z per pixel, coverage of pixel corners); smooth mirror: albedo 0.3 × what it reflects, normal of the seen surface; roughness threshold; smooth window pane: Fresnel blend T = (1 − R)/(1 + R); light and background; **switch**: `render` bit-identical with and without AOV, polarized or not |
| `test_media.py` (phase 4, 35 tests) | HG (published form, ∫p = 1, χ², ⟨cos θ⟩ = g); white furnaces in the volume (including dispersive N-SF11 and polarized mode); slab on emitter: unscattered transmission and single scattering exact; Chandrasekhar half-space; blue − red contrast = probes; scattering beyond `max_depth`; depolarization; NEE through the rough boundary from the inside |
| `test_mitsuba_ref.py` (media) | two HG-medium scenes against Mitsuba 3.9.1 (`volpath`, `cuda_ad_spectral`), smooth and rough boundaries |
| `test_scenes_phase4.py` (13 tests) | closed and oriented height field, exact volume; capsule, `transformed`, `merge`, `lathe`; LED: dominant wavelengths, datasheet intensities, flux, orientation, chip spacing; tube variant = geometry of the old scene; D65; "intérieur" and "verrerie" render |
| `test_diag.py` (8 tests) | each oracle keeps the expectation of the ordinary render on the lithophane (dense λ, λ per light, splitting, all lights); MIS of the "all lights" oracle on unequal lights; counters = same draws, no visible ray from the relief; caustic class; guards |
| `test_temporal.py` (iteration 3, 15 tests) | `render(target=accum)` = `render()` bit for bit; fixed camera without cap: history = accumulation **bit for bit**; motion then stop: exact accumulation = ordinary render of the seed after the stop, **bit for bit**; linear field of coordinates reprojected exactly (< 2e-3 px); pure rotation: history valid everywhere except at the incoming edge; rejection if material, normal or plane differ; `n_max` cap (sums and moments); à-trous on a constant image = input (1e-6); G-buffer on the plane, turned toward the camera, each point falls back on its pixel. **Step 2**: seen point in a flat mirror and through a parallel-faced slab = analytic point (2e-3); history found at the position where the previous camera sees the same point (Newton on the analytic seen point; mirror: cross-checked by the mirror image) within < 0.03 px away from the chain edge, < 1 px at the edge, when the surface alone falls at > 2 px; different key → history forgotten; non-specular pixels: history and à-trous (one iteration, same input) identical **bit for bit** with and without tracking |
| `test_films.py` (iteration 3, step 3, 25 tests) | kernel = float64 complex Airy sum **and** characteristic matrix (3000 cases: films from 0 to 3 µm, from air or glass, total reflection and evanescent film; 2000 cases on metal); exact limits (d = 0, n1 = n2, n1 = n0, quarter and half wave, total reflection, reciprocity); **singular points** (film critical angle exact in float32, grazing); Mueller forms = complex reference; thick metallic film = bare conductor; `FilmData` layout; thickness and swirls = numpy; validations; flat sheet R and 1 − R (probes, fixed λ); hero λ under a light with a highly variable spectrum; coated glass seen from the outside and the inside; coated N-SF11 = 200 probes at fixed λ; **white furnaces** (7 cases, including the swirling bubble, the coated scattering medium, the coated copper); bounded weights (one crossing = 1 exactly); polarized mode (furnace, polarization degree); unbiased shadows through bubbles (quadrature) and variance ÷ 3 at least; G-buffer and AOV through a sheet |
| `test_nested.py` (glass box scene, 12 tests) | flag = kernel; glass on water (incidences 0° and 40°) and air bubble in water = exact incoherent Fresnel stack (numpy); 10 overlapping slabs of the same material = one slab of the union (max_depth 2); alternating slabs of two materials of the same index: (1 − R)² at max_depth 2; lower-priority volume inside a higher-priority one invisible; nested white furnaces (dispersive or not), polarized; validations |
| `test_tupperware.py` (11 tests) | rounded prism: exact volume and closed mesh; exact offset; glass and water closed, oriented outward; cavity compatible with 1.0 L; wall thickness; meniscus = RK4 integration of the Laplace equation; water bites into the glass below the contact line; submerged bubbles (sinking into the glass, below the meniscus, no overlap); droplets (center in the glass at r cos θ, sphere that does not cross the wall, above the water inside, floor); icospheres = spheres (radius, normals, closed mesh) |
| `test_foam.py` (6 tests) | each film is on the boundary of a Laguerre cell (cap of the power-winning sphere, within the facet sagitta, or wall on the radical plane of the two winners); no film under the water or in the glass (draft included); each wall edge carries a Plateau border whose inscribed radius covers the polygon / faceted caps gap; air pockets closed under the water; triangle budget, determinism, no stacked towers (the second layer rests on the first); exact clippings |
| `test_tonemap.py` (4 tests) | `tonemap` kernels clipping and AgX = numpy copy of the published code (exposures 1 and 3, HDR range); curve properties (neutral grays within 5·10⁻⁴, increasing, shoulder); unknown curve refused |
| `test_denoise.py` (OIDN, 1 device per module, 64 × 48 images) | constant colored HDR image (RGB 3.0 / 0.5 / 1.2, colored albedo) preserved within 2 % in the interior, with and without demodulation, noise reduced; signed image (+ and − parts) within 6 %; determinism and no-copy path = copy bit for bit; OIDN inputs = accumulated AOVs; **convergence** of the Cornell to the reference as spp grow (decreasing error, < 0.5 × raw, < 1 %) |

### Mutation tests

`python tools/mutations.py [names…]` (outside the suite, ≈ 4 min): each mutation reintroduces an
error in a copy of the package (`pathtracer/`, `tests/`, `pyproject.toml` copied into a
temporary folder; shaders through `PATHTRACER_SHADER_DIR`; the tool checks that the imported
package is indeed the copy), checks that the kernel compiles (all variants: spheres,
conductors, polarized, AOV, denoiser passes), then runs only the targeted test files.
**89/89 mutations detected** on 2026-12-11 (27 from phase 1, 11 from
polarization, 8 from denoising, 10 from media, 3 from diagnostics, 2 from scenes, 7 from the phase 4
tools, 3 from temporal mode, 4 from history through glass, 14 from thin
films). **101/101** on the evening of 2026-12-11 (102 with `debruite_perime_apres_reset`, added afterwards and detected), with the 12 of the glass box scene: 5 from nested
volumes, 2 from drained films, 2 from AgX, 3 from foam. `film_pente_signe` and
`film_tourbillons_sans_frequence` were retargeted, because their line changed with the
"position" mode. On the first run, `imbrication_fausse_comptee` was **not detected**. The
depth test was `depth == max_depth`: an extra counted vertex skipped over the
limit, instead of stopping the path earlier. The test became `depth >= max_depth`; the
other scenes remain bit-identical. The new equal-indices test now detects
the mutation. A foam mutation (8-sided walls) turned out to be equivalent,
since 8 sides suffice almost everywhere; it was replaced by forgetting the closing edge.
Three older mutations were retargeted, because their text had moved
(`nee_sans_visibilite` now targets `nee_visibility`, `secondaires_gardees` and
`verre_lobe_inverse`); they are detected by the same tests as before.

The first run of 2026-12-10 declared 5 of them **invalid** (targeted text not found):
`pmf_ignoree_tirage`, `pmf_ignoree_mis`, `cone_pdf_pi` and `arbre_feuille_uniforme` in
`lights.slang`, `lambda_sources_sans_poids` in `diag.slang`. The defect dates from iteration
2: the files are identical to the archive, and tool 2 had rewritten these lines (pmf
passed in a variable, leaf indexed by `idx`, oracle calling the engine
function) without the mutations following. Their texts were updated, with the same error
reintroduced; all 5 are detected.

| Mutation (iteration 3) | Detected by |
|---|---|
| history kept when the material changes | `test_temporal`: rejection (material) |
| exact accumulation not reset when still | `test_temporal`: motion then stop = ordinary render bit for bit |
| reprojection shifted by half a pixel | `test_temporal`: reprojected linear field |
| glass: search cut (surface only) | `test_temporal`: seen point found (mirror) |
| glass: key not compared in the search | `test_temporal`: different key → history forgotten |
| glass: no sub-pixel position | `test_temporal`: seen point found (mirror) |
| glass: weakest Fresnel lobe followed | `test_temporal`: seen point found (slab) |

| Mutation (thin films, `test_films`) | Detected by |
|---|---|
| sign of r12 in p polarization; phase δ without cos θ1; φ = exp(+iβ) | kernel = Airy and characteristic matrix |
| exact a1 = 0 left at 0/0; grazing incidence without floor | singular points |
| R/T choice by R(hero) instead of the mean | bounded weights |
| transmission weight (1 − R(λk))/(1 − P) replaced by 1 | hero λ under a source with a variable spectrum |
| n0 and n2 not swapped when seen from the inside | coated glass seen from the inside |
| thickness slope with inverted sign; swirls read at p instead of freq · p | thickness = numpy |
| normal turned toward the ray instead of the outgoing normal | flat sheet R and 1 − R |
| shadow transmittance forgotten; sheet crossing counted as a vertex for MIS | shadows through bubbles (quadrature, NEE active = cut) |
| G-buffer: sheet followed in reflection | G-buffer through a sheet |

| Mutation | Detected by |
|---|---|
| Lambert without 1/π (NEE); cos θi forgotten; cosine pdf without 1/π; NEE without MIS; cone density π instead of 2π | `test_lights`: light sphere → plane |
| light pmf ignored in sampling or in the MIS weight | `test_lights`: square → plane |
| NEE without shadow ray | `test_lights`: unbiased NEE (rough glass) |
| emitter on both sides | `test_lights`: one-sided emitter |
| emission MIS-weighted while NEE is cut | `test_lights`: sphere → plane without NEE |
| r_p = r_s | `test_optics`: Fresnel s/p |
| η inverted (smooth glass) | `test_spectral_sampling`: contrast, smooth edge (the furnaces do not see it: energy conserved) |
| secondary λ kept after smooth refraction | `test_spectral_sampling`: contrast, smooth edge |
| secondary λ kept at the rough boundary | `test_spectral_sampling`: contrast, rough edge |
| weight R(λk)/R(hero) forgotten in reflection | `test_spectral_sampling`: contrast, reflection |
| secondaries dropped without ×4; roulette without 1/q | `test_furnace`: glass furnace |
| Beer-Lambert forgotten | `test_furnace`: absorption on the axis |
| rough mirror without R | `test_furnace`: rough mirror |
| hero over ¼ of the spectrum; Weyl in float32 | `test_spectral`: hero λ and Weyl |
| spectral table shifted by one step | `test_spectral`: table lookup |
| D without square; G1 without α | `test_microfacet`: published form |
| VNDF without α; R/T choice at 50 % | `test_microfacet`: χ² of directions |
| transmission Jacobian inverted | `test_microfacet`: f and pdf against Walter |
| *Polarization* (targeted files: `test_polarization`, `test_mitsuba_ref`) | |
| Stokes frame rotation forgotten; sign inverted; Mueller matrix transposed | `test_polarization`: covector against Mitsuba algebra (in transport alone: Malus for the rotations, Fresnel rhomb for the transpose) |
| conductor phase shift forgotten | `test_polarization`: complex Fresnel of metals (in transport: two metallic reflections) |
| s and p swapped (dielectric reflection) | `test_polarization`: complex Fresnel (in transport: reflection on glass at 30°) |
| total reflection phase shift forgotten; t_p without the η factor | `test_polarization`: complex Fresnel (in transport: Fresnel rhomb) |
| camera filter 90° off the right angle | `test_polarization`: Malus law |
| non-depolarizing Lambert | `test_polarization`: Lambert depolarizes |
| rough Fresnel in the macroscopic plane of incidence (instead of the microfacet) | `test_polarization`: rough interface = quadrature |
| tilted polarizer: projected transmission axis (instead of Korger) | `test_polarization`: tilted polarizer |
| *Denoising* (targeted files: `test_aov`, `test_denoise`) | |
| AOV RGB albedos without the white balance (Python code) | `test_aov`: Lambert = ρ |
| albedo seen by a mirror without its reflectance | `test_aov`: smooth mirror |
| geometric normal instead of the shading normal | `test_aov`: shading normal |
| normal in camera space instead of world | `test_aov`: plane normals in world space |
| albedo passed to OIDN: sum instead of mean | `test_denoise`: OIDN inputs = accumulated AOVs (added for it) |
| R and B channels swapped in the color passed to OIDN | `test_denoise`: constant image |
| OIDN applied after exposure, clipping and sRGB encoding | `test_denoise`: constant image |
| color demodulated, never multiplied back by the albedo | `test_denoise`: demodulated constant image |
| *Media* (targeted file: `test_media`) | |
| σt instead of σs at the collision (albedo forgotten) | slab: exact single scattering |
| HG without 1/(4π) | HG: published form and ∫p = 1 |
| HG sampling with inverted sign | HG: χ² and ⟨cos θ⟩ |
| transmittance forgotten between two scatterings; up to the boundary | white furnace n = 1, g = 0.7 |
| spectral MIS reduced to the hero; **segment-by-segment MIS** (the plan's form); scattering capped by `max_depth` | icosphere white furnace with chromatic σs |
| secondary λ dropped after a medium without 1/r₀ | white furnace: medium then dispersive glass |
| depolarization forgotten | depolarization: crossed analyzer |
| *Diagnostics* (`test_diag`) and *scenes* (`test_scenes_phase4`) | |
| "all lights" oracle: MIS with the pmf | unbiased oracle on the lithophane |
| λ per light without 1/p(λ) | unbiased oracle on the lithophane |
| counter: ray counted visible before the occlusion test | counters: no visible ray from the relief |
| chip spectra without luminance normalization | datasheet intensities |
| solid of revolution not reoriented | `lathe`: volume and normals |

Two mutations (secondaries kept at the rough boundary, weight R(λk)/R0 forgotten)
first passed all the tests: white furnaces and luminance see a weighting error
between the λ of a same path poorly. The three cases of the blue −
red contrast test were added for them (z = −116, −53 and −11 under mutation; |z| ≤ 2.6 over
8 seeds with the correct kernel).

Polarization: six requested mutations (rotation forgotten, rotation with inverted sign, transposed
Mueller, conductor phase shift forgotten, s and p swapped, filter at 90°) and four
added (polarizing Lambert, total reflection phase shift forgotten, rough Fresnel in the
wrong plane, t_p without η) are detected without hardening the tests, and also by the
transport tests alone (checked by removing the three kernel unit tests from the list).
The eleventh (projected tilted polarizer) reproduces a discrepancy found by the comparison with
Mitsuba; the exact test `test_tilted_polarizer` was added for it.

Phase 4: the diagnostic hooks duplicated two texts targeted by older
mutations (NEE shadow ray, roulette renormalization) and the medium walk
replaced the dropping of secondaries by `drop_with_mis`: the three mutations
now target the engine text and are detected by the same tests as before.

Denoising: the six requested mutations (wrong albedo, wrong normal, normal in the
wrong frame, swapped channels, denoising after the tonemap, demodulated not remodulated) and
two added are detected. Only one required an extra test: the albedo summed instead
of averaged passed (OIDN tolerates an albedo outside [0, 1] on a constant
image); `test_oidn_inputs_are_the_accumulated_aov` now compares the buffers
passed to OIDN with the accumulated AOVs.

## Measurements

- **Cornell** (96×72, 4096 spp, max_depth 8, 8 seeds): mean Y = 0.35237 ± 0.00006
  (standard deviation between seeds 0.048 %); old engine 0.35240 → −0.008 %. Meshed spheres:
  same value.
- **Speed** (`python tools/bench.py --ref-shaders <copy of the phase 1 kernel>`,
  median of 5 alternating passes, 256 spp, ns per sample; phase 2 measurements):

  | | pt0 | Meshed Cornell (195 k tri) | | | analytic spheres | | | + 1 M triangles | | |
  |---|---|---|---|---|---|---|---|---|---|---|
  | | | phase 1 | phase 2 | polarized | phase 1 | phase 2 | polarized | phase 1 | phase 2 | polarized |
  | 800×600 | 1.097 | 1.379 | 1.387 | 1.961 | 1.780 | 1.798 | 2.359 | 2.293 | 2.270 | 2.681 |
  | 1920×1080 | 0.898 | 1.114 | 1.115 | 1.416 | 1.311 | 1.312 | 1.582 | 1.489 | 1.491 | 1.801 |

  Phase 2 in unpolarized mode against the frozen copy of the phase 1 kernel (same
  `Renderer`, second device): from −1.0 to +1.0 %, overlapping ranges (1080p:
  +0.1 %, +0.1 %, +0.1 %). First draft: +1.7 % (meshed) and +4.4 % (analytic) at 1080p,
  due to the conductor branch alone (variants: without the conductor and
  polarizer branches −0.5 %, without the conductor branch alone +0.1 %, without the polarizer
  branch alone no gain) → `HAS_CONDUCTORS` constant. Polarized mode: +21 to +27 % at
  1080p, +18 to +41 % at 800×600 (4 components per λ, basis rotations).

  Phase 1 costs +21 % at 1080p compared with the prototype (spectral tables, several
  materials and lights, possible procedural spheres). First draft: +63 %. Variants
  measured on the first draft (1080p, 64 spp × 5, ns/sample, base 1.413): 1 nm
  tables when exact to 5e-4 → 1.338; spectrum handles → 1.298; link-time constant
  `HAS_SPHERES` (without spheres, queries skip the procedural part) → 1.131; then
  material spectrum read once per vertex → 1.074 (cumulative). The shadow ray costs
  ≈ 0.29 ns/sample.
- **AOV cost** (phase 3, `tools/bench.py --ref-shaders tools/ref_shaders/phase2`, on
  AC power, 1080p, ns per sample, 1 spp per launch): `denoise=None` against the
  frozen phase 2 copy: meshed Cornell 1.122 / 1.124, analytic 1.319 / 1.316,
  + 1 M triangles 1.494 / 1.495 (identical). AOV variant: 1.370 (+22 %), 1.430 (+8 %),
  1.658 (+11 %); 800×600: +28 %, +10 %, +8 %. At 4 spp per frame (viewer), the relative
  cost drops: showcase 720p 5.80 ms instead of 5.58 (+4 %). First draft (tint
  separate from the albedo): +18 % on the analytic Cornell at 1 spp → +7 % after folding the
  tint into the albedo (tuning measurements, same scene).
- **Quality at equal time** (`tools/denoise_eval.py`, 640×360, 8 seeds, reference
  8192 spp in two independent halves whose difference removes the reference variance;
  relative MSE; Y bias per 16 × 16 region, in % of the reference):

  | Scene | spp | raw same spp | `fast` | `high` | raw at the same time as `high` (spp) | median / p95 bias (`high`) |
  |---|---|---|---|---|---|---|
  | Cornell | 1 | 4.38 | 0.0134 | 0.0100 | 0.324 (13) | 4.3 / 17.7 % |
  | | 4 | 1.09 | 0.0073 | 0.0048 | 0.266 (16) | 2.0 / 11.8 % |
  | | 16 | 0.272 | 0.0036 | 0.0023 | 0.152 (28) | 1.2 / 5.4 % |
  | | 64 | 0.066 | 0.0021 | 0.0014 | 0.056 (76) | 0.8 / 3.2 % |
  | vitrine | 1 | 4.84 | 0.0245 | 0.0225 | 0.410 (12) | 2.8 / 17.4 % |
  | | 4 | 1.29 | 0.0117 | 0.0102 | 0.325 (15) | 1.5 / 11.1 % |
  | | 16 | 0.313 | 0.0053 | 0.0049 | 0.181 (27) | 0.8 / 7.5 % |
  | | 64 | 0.081 | 0.0033 | 0.0029 | 0.066 (75) | 0.5 / 4.2 % |
  | polarisation | 1 | 0.132 | 0.0023 | 0.0016 | 0.0133 (9) | 2.5 / 19.6 % |
  | | 4 | 0.030 | 0.0009 | 0.0006 | 0.0100 (12) | 0.5 / 4.6 % |
  | | 16 | 0.0077 | 0.0004 | 0.0003 | 0.0050 (24) | 0.3 / 1.9 % |
  | | 64 | 0.0019 | 0.0002 | 0.0002 | 0.00165 (72) | 0.2 / 1.3 % |

  MSE gain at equal time: ×8 to ×67. But the denoised image is **biased**: bias = |mean
  deviation over the 8 seeds| / reference, per region; 25 to 80 % of regions deviate by
  more than 3 standard errors (between seeds) from the reference, even at 64 spp. `balanced` ≈ `high` in error (Cornell 1 spp: 0.0100 in both cases) for
  ≈ 80 % of the time of `high`. Denoising alone at 640×360: 2.4 (`fast`) to 4.1 ms (`high`).
- Viewer 1280×720, 4 spp per frame: showcase 5.8 ms, Cornell 5.2 ms per frame
  (measured before the last phase 1 optimizations). "polarisation" scene,
  960×540, polarized mode, linear filter: 3.1 ms per frame (automatic test).
- Demonstration (`renders/phase2_polarisation_*.png`, 960×540, 1024 spp, ≈ 1 s each):
  without filter, filter at 0° (the s-polarized reflection of the sky and the facade on the water passes)
  and at 90° (it almost vanishes; the pool bottom appears).
- Reference quadrature of the rough interface: 1000 × 240 grid, deviation ≤ 5.5e-4 from
  a 3000 × 720 grid (measured), 6 s → < 2 s per test.
