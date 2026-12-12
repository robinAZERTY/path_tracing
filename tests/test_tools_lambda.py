"""Phase 4, outil 1 : λ tirées selon les spectres des sources (`Renderer(lam_sampling="sources")`,
shaders/spectrum.slang `source_wavelengths`, kernels.slang LAM_SOURCE).

Le tirage uniforme reste le défaut (mêmes bits : tools/bench.py --ref-shaders …/phase4). Ici :
même estimateur que l'oracle du diagnostic (déjà vérifié sans biais par test_diag), éclairement
exact sous un spectre très creusé (poids 1/p(λ)), et verre dispersif contre des sondes à λ
fixée (λ secondaires : rotation dans l'espace de la CDF)."""
import numpy as np
import pytest

from pathtracer import GLASSES, Camera, Dielectric, Lambertian, Light, Renderer, Scene, Sphere, quad, scenes
from pathtracer.diag import DiagRenderer
from pathtracer.spectral import (CMF_SCALE, LAMBDA_GRID, Blackbody, GaussianLine, Tabulated, cie_xyz_bar,
                                 spectrum_to_xyz)


def _spiky():
    """Spectre d'émission très creusé (corps noir faible + trois raies de type LED) : la
    densité des λ est loin de l'uniforme, donc une erreur de poids 1/p(λ) se voit."""
    v = (0.05 * Blackbody(2700.0).bake() + GaussianLine(458.0, 9.0, 3.0).bake()
         + GaussianLine(527.0, 14.0, 2.0).bake() + GaussianLine(622.0, 7.0, 4.0).bake())
    return Tabulated(LAMBDA_GRID, v)


def test_engine_equals_diag_oracle():
    """Même tirage, mêmes nombres aléatoires que l'oracle `lam_source` de render_diag (vérifié
    sans biais contre le tirage uniforme sur la lithophanie, test_diag) : mêmes images aux
    arrondis près (deux programmes compilés à part : le compilateur peut fusionner autrement
    les opérations, 1 ULP constaté) ; le noyau AOV (OIDN) accumule les mêmes bits que `render`."""
    s, cam = scenes.lithophane(n_leds=10, step=20, sigma_s=1.0)
    a = Renderer(s, cam, 32, 24, max_depth=32, seed=11, lam_sampling="sources")
    a.render(8)
    d = DiagRenderer(s, cam, 32, 24, max_depth=32, seed=11)
    d.render_diag(8, lam_source=True)
    assert np.allclose(a.xyz(), d.xyz(), rtol=1e-6, atol=1e-6 * a.xyz().max())
    b = Renderer(s, cam, 32, 24, max_depth=32, seed=11, lam_sampling="sources", denoise="fast")
    b.render(8)
    assert a.accum.to_numpy().tobytes() == b.accum.to_numpy().tobytes()
    u = Renderer(s, cam, 32, 24, max_depth=32, seed=11)
    u.render(8)
    assert u.accum.to_numpy().tobytes() != a.accum.to_numpy().tobytes()     # l'option agit


@pytest.mark.parametrize("polarized", [False, True])
def test_exact_irradiance_under_spiky_spectrum(polarized):
    """Sol lambertien ρ sous une sphère émissive (rayon R, hauteur D), vu au point à la
    verticale : L(λ) = ρ Le(λ) (R/D)² exactement, donc XYZ = ρ (R/D)² XYZ(Le). Les trois
    composantes, pas seulement Y : une erreur de pondération entre λ change la couleur."""
    rho, R, D = 0.5, 0.5, 2.0
    le = _spiky()
    s = Scene(background=0.0).add(quad((-50, -50, 0), (100, 0, 0), (0, 100, 0)), Lambertian(rho))
    s.add(Sphere((0, 0, D), R), Light(le))
    exact = rho * (R / D) ** 2 * spectrum_to_xyz(le.bake())
    cam = Camera((3.0, 0.0, 1.0), (0.0, 0.0, 0.0), fov_y_deg=0.05)
    r = Renderer(s, cam, 16, 16, max_depth=4, polarized=polarized, lam_sampling="sources")
    per_seed = []
    for seed in range(8):
        r.reset(seed=seed)
        r.render(64)
        per_seed.append(r.xyz().reshape(-1, 3).mean(axis=0))
    per_seed = np.array(per_seed)
    m, se = per_seed.mean(0), per_seed.std(0, ddof=1) / np.sqrt(len(per_seed))
    assert np.all(np.abs(m - exact) <= 4 * se + 2e-4 * exact), (m, se, exact)


def test_dispersive_edge_against_fixed_wavelength_probes():
    """Bord d'une source vu à travers une sphère N-SF11 lisse (la sortie dépend de λ : seules
    les λ < ≈ 645 nm voient la source), source au spectre creusé. XYZ rendu (λ selon les
    sources) = ∫ L(λ) cmf(λ) dλ reconstitué par des sondes à λ FIXÉE (tranches de 2 nm).
    Détecte un poids 1/p(λ) faux pour les λ secondaires ou des secondaires mal placées."""
    s = Scene(background=0.0).add(Sphere((0, 0, 0), 1.0), Dielectric(GLASSES["N-SF11"]))
    s.add(quad((-6.0, -5, 4), (0, 10, 0), (4.0, 0, 0)), Light(_spiky()))   # x ∈ [−6, −2], normale −z
    origin = (0.6, 0.0, -5.0)
    r = Renderer(s, Camera(origin, (0.6, 0.0, 0.0), fov_y_deg=1e-3), 64, 64, max_depth=16,
                 lam_sampling="sources")
    r.render(256)
    px = r.xyz().reshape(-1, 3)
    m, se = px.mean(0), px.std(0, ddof=1) / np.sqrt(len(px))
    lams = 381.0 + 2.0 * np.arange(200)
    Ls = np.array([r.probe(origin, (0, 0, 1), 1000, seed=k, wavelength=float(l)).per_path().mean()
                   for k, l in enumerate(lams)])
    cmf = cie_xyz_bar(lams)
    ref = CMF_SCALE / 400.0 * (Ls[:, None] * cmf).sum(0) * 2.0
    # tranche contenant la discontinuité en λ du bord : une tranche de 2 nm au plus
    margin = CMF_SCALE / 400.0 * 2.0 * (Ls[:, None] * cmf).max(0)
    assert ref[1] > 0.01 and ref[2] > 0.01                               # bleu et vert présents
    assert np.all(np.abs(m - ref) <= 4 * se + margin), (m, se, ref, margin)
