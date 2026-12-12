# Goals (iteration 3)

> Written on 2026-12-10. Iteration 3 follows two earlier iterations (not published): a
> Python + Numba engine, then the current Slang engine (phases 0 to 4), whose tested core is
> kept and pruned here rather than rewritten.

## What must be true at the end

**An interactive spectral demo that is a pleasure to watch: I move through a scene and see,
live, effects that only spectral rendering shows (dispersion, thin films, polarization…).**

Beauty and fluidity come before the exactness of every frame. Approximations are allowed:
they are measured once, not forbidden.

## What changes compared with iteration 2

- **Images are the judge.** A step is done when the effect is visible and stays fluid, not
  when a numeric bound is met.
- **Each building block is checked once** (exact test when a formula exists: Fresnel,
  dispersion, Malus, thin film against the Airy formula). Individual images are not checked,
  and bit-identical output is no longer required after every change.
- **Biased denoising in motion is accepted**: temporal accumulation with reprojection, plus a
  spatial filter (SVGF-like à-trous, or OIDN). OIDN `fast` costs ≈ 7 ms at 720p (showcase
  scene, phase 3): it fits the budget. It is only too slow at 1080p on the lithophane
  (+15 to +150 ms, measured).
- **Scenes are chosen for the effect**, and for their cost: few lights, little thick volume.

## Success criteria

| What | Target |
|---|---|
| Fluidity in motion | ≥ 30 frames/s at 720p (≤ 33 ms per frame, denoising included) |
| When still | clean image within a few seconds (unbiased accumulation) |
| Stability | no visible flicker and no disturbing trails during slow motion |
| Effects | each chosen effect is clearly visible in at least one scene |

## Effects

**Priorities (chosen on 2026-12-10): dispersion + caustics, subsurface scattering, thin
films.** Polarization (already done) remains available but is not a priority.

| Effect | Status |
|---|---|
| Dispersion (prisms, rainbows inside glass) | done (iteration 2) |
| Coloured caustics | rendered, but very noisy (96 % of the variance of the glassware scene) |
| Polarization (rotating polarizer, reflections; birefringence later) | done (Stokes–Mueller), costs +21 to +27 % |
| Thin films (soap bubbles, oil, iridescent coatings) | done (iteration 3, step 3): Airy film on smooth glass and on metal, bubbles with drainage and swirls, polarized mode, shadows through bubbles; `irisations` scene |
| Foam, water in glass (glass box scene, 2026-12-11) | done: priority-based nested volumes (glass, water, air), Laguerre-cell foam with Plateau borders, height-dependent drained films, iridescent bubbles, droplets; AgX tone mapping; still-image quality (clean 1080p in 192 s, 40.5 ms per spp); 30 frames/s not targeted for this scene |
| Subsurface scattering (jade, amber, opal) | Henyey–Greenstein media done; expensive when the medium is thick |
| Coloured conductors (gold, copper) | done |
| Lithophane lit by LEDs | done, but ≈ 33 ms per spp at 1080p; one demo scene among others |

## Out of scope (for now)

Validation against photographs, ReSTIR, radiance cache (SHaRC), light tree, the "interior"
scene with 739 lights.
