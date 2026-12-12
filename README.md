# path_tracing — an interactive spectral path tracer

A GPU path tracer that renders **light by wavelength**, so that effects an RGB renderer
cannot show appear on their own: dispersion in prisms, iridescent soap films, coloured metals,
polarized reflections. It is written in **Python + [Slang](https://shader-slang.org)** through
[SlangPy](https://github.com/shader-slang/slangpy), with hardware ray tracing (D3D12 or
Vulkan), and comes with an interactive viewer.

> This is a personal research demo, not a production renderer. Code identifiers and comments
> are in French; the documentation is in English.

![Glass box with soapy water, foam and iridescent bubbles](docs/images/glass_box.jpg)

*Glass box with soapy water, Laguerre-cell foam and iridescent soap films (`boîte` scene,
1080p, 4096 spp). Video: [docs/images/glass_box.mp4](docs/images/glass_box.mp4).*

| | |
|---|---|
| ![Foam close-up](docs/images/glass_box_foam_closeup.jpg) | ![Thin films](docs/images/thin_films.jpg) |
| Foam close-up: thin-film interference on the bubble walls | `irisations`: soap bubbles, coated glass and metals |
| ![Prism and jade](docs/images/prism_demo.jpg) | ![Showcase](docs/images/showcase.jpg) |
| `demo`: dispersion in an N-SF11 prism, jade-like scattering medium | `vitrine`: 3000 K and 6500 K lights, glass, rough gold, prism |

## Features

- **Spectral core**: 4 wavelengths per path (hero wavelength sampling, Wilkie et al. 2014),
  CIE 1931 colour matching, blackbody, D65, tabulated and Sellmeier/Cauchy spectra, SCHOTT
  glasses (N-BK7, N-SF11, …).
- **Polarization**: full Stokes–Mueller transport (Fresnel for dielectrics and conductors
  n + ik, total internal reflection phase, polarizers, camera analyzers).
- **Thin films**: one-layer Airy interference with complex amplitudes, on smooth glass, on
  metal (smooth or rough), and as free-standing sheets (soap bubbles), with drained thickness
  and swirls.
- **Participating media**: homogeneous Henyey–Greenstein media inside dielectrics, with
  path-level spectral MIS.
- **Priority-based nested volumes** (Schmidt & Budge 2002): glass, water and air sharing
  interfaces.
- **Microfacets**: GGX with visible normal sampling (Heitz 2018) for rough glass and metals.
- **Denoising**: Intel Open Image Denoise 2.5 through a small `ctypes` wrapper, with
  zero-copy D3D12/Vulkan buffer sharing.
- **Interactive viewer with two modes**: exact (unbiased) accumulation when the camera is
  still; temporal reprojection + à-trous filtering in motion, including history that follows
  refraction through glass.
- **Scenes**: prism and jade (`demo`), soap bubbles and coated metals (`irisations`), a glass
  food box with soapy water, Laguerre-cell foam and iridescent bubbles (`boîte`), glassware,
  polarization demo, lithophane lit by LEDs, Cornell box, …

## How it is verified

Correctness matters even in a demo, so every building block is checked once against an
exact or independent reference:

- **285 tests** (`pytest`): closed-form formulas (Fresnel, Airy, Malus, Chandrasekhar's
  H-function for a semi-infinite medium), float64 quadratures, white furnaces, χ² tests of
  the sampling routines, comparisons against fixed-wavelength probes.
- **Mutation tests** (`tools/mutations.py`): about 100 known bugs are re-injected into a copy
  of the package; the test suite must catch every one of them.
- **Independent reference**: polarized and volumetric scenes are compared with
  [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) (`*_spectral_polarized` variants),
  region by region, with standard errors over many seeds.
- **Measurements are published**, including known weaknesses (denoiser bias, temporal
  trails, costs): see [`pathtracer/README.md`](pathtracer/README.md).

## Requirements

- A GPU with **hardware ray tracing** (DXR / Vulkan ray query). Developed and tested on
  **Windows 11** with an NVIDIA RTX 5060 laptop GPU, D3D12. Vulkan was checked to give the
  same image as D3D12 on the Cornell box. Other platforms are untested.
- Python ≥ 3.12 (developed with 3.13).
- Optional: Intel Open Image Denoise 2.5.1 (downloaded by a script, Windows x64 archive).

## Install

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .[dev]

rem optional denoiser: official OIDN 2.5.1 archive, sha256 checked -> third_party\oidn-2.5.1
.venv\Scripts\python.exe tools\get_oidn.py
```

## Usage

Interactive viewer (temporal mode by default; `--no-temporal` for plain accumulation):

```bat
.venv\Scripts\python.exe -m pathtracer.viewer --scene demo
.venv\Scripts\python.exe -m pathtracer.viewer --scene irisations
.venv\Scripts\python.exe -m pathtracer.viewer --scene boîte
.venv\Scripts\python.exe -m pathtracer.viewer --scene vitrine --denoise
.venv\Scripts\python.exe -m pathtracer.viewer --scene polarisation --polarized
```

From Python:

```python
from pathtracer import GLASSES, Camera, Dielectric, Lambertian, Light, Renderer, Scene, Sphere, quad

scene = Scene(background=0.0)
scene.add(quad((-2, -1, -2), (4, 0, 0), (0, 0, 4)), Lambertian(0.7))
scene.add(Sphere((0, 0, 0), 0.5), Dielectric(GLASSES["N-SF11"], roughness=0.1))
scene.add(Sphere((0, 3, 0), 0.3), Light(10.0))
r = Renderer(scene, Camera((0, 1, -4), (0, 0, 0)), 640, 360, max_depth=8)
r.render(256)
r.save_png("render.png")
```

Tests:

```bat
.venv\Scripts\python.exe -m pytest -q          rem about 1 min; OIDN tests are skipped without OIDN
.venv\Scripts\python.exe tools\mutations.py     rem mutation tests
```

## Performance (RTX 5060 laptop, on AC power)

| Scene | Setting | Time |
|---|---|---|
| `demo` (prism, jade) | 720p, 2 spp per frame, temporal mode + à-trous | < 18 ms per frame |
| `irisations` (thin films) | 720p, 2 spp per frame, temporal mode + à-trous | 15.3 ms per frame |
| `boîte` (glass box, foam) | 1080p, still image | 40.5 ms per spp; clean image (4096 spp) in 192 s |

## Status and limitations

- Interactive goal: ≥ 30 frames/s at 720p with denoising, reached on the demo scenes; the
  glass box scene targets still-image quality.
- Caustics seen through diffuse surfaces (light → glass → wall → camera) are rendered but
  noisy: there is no light tracing or photon mapping yet.
- No scene file format or mesh loader: scenes are built in Python (`pathtracer/scenes.py`).
- The API is not stable.
- Planned next: caustics, subsurface scattering, better denoising of thin films in motion.

## Repository layout

| Path | Content |
|---|---|
| `pathtracer/` | the engine: Python host code, Slang shaders (`shaders/`), data tables (`data/`), scenes, viewer |
| `pathtracer/README.md` | engine reference: conventions, every design decision and measurement |
| `tests/` | test suite and reference data (`tests/data/`: Mitsuba results) |
| `tools/` | measurement scripts, mutation tests, renders, OIDN download, frozen shader copies used as bit-exact references (`tools/ref_shaders/`) |
| [`GOALS.md`](GOALS.md) | goals of the current iteration and success criteria |

## Licence

Code: [MIT](LICENSE). Data tables keep their own terms (CC0, CC BY-SA 4.0 for CIE D65, cited
measurement data): see [`THIRD_PARTY.md`](THIRD_PARTY.md).

## References

The main methods and sources are cited where they are used, in
[`pathtracer/README.md`](pathtracer/README.md) and in the code. A few of them: A. Wilkie et
al., *Hero Wavelength Spectral Sampling* (EGSR 2014); C. Wyman, P.-P. Sloan, P. Shirley,
*Simple Analytic Approximations to the CIE XYZ Color Matching Functions* (JCGT 2013);
E. Heitz, *Sampling the GGX Distribution of Visible Normals* (JCGT 2018); C. M. Schmidt,
B. Budge, *Simple Nested Dielectrics in Ray Traced Images* (JGT 2002); M. Pharr, W. Jakob,
G. Humphreys, *Physically Based Rendering*, 4th ed.; C. Schied et al., *Spatiotemporal
Variance-Guided Filtering* (HPG 2017).
