"""Rendu de diagnostic (phase 4, étape 3, pathtracer/diag.py) : chaque oracle garde la même
espérance que le rendu ordinaire ; compteurs de NEE ; garde-fous."""
import numpy as np
import pytest

from pathtracer import GLASSES, Camera, Dielectric, Lambertian, Light, Scene, Sphere, quad, scenes
from pathtracer.diag import DiagRenderer, check_lambda_independent, source_density
from pathtracer.spectral import Blackbody, GaussianLine


def region_means(scene, cam, w, h, spp, seeds, block, seed0=1000, **kw):
    out = []
    r = DiagRenderer(scene, cam, w, h, max_depth=32)       # un seul rendu : la scène n'est compilée qu'une fois
    for s in range(seeds):
        r.reset(seed=seed0 + s)
        r.render_diag(spp, **kw)
        y = r.xyz()[..., 1]
        out.append(y.reshape(h // block, block, w // block, block).mean(axis=(1, 3)))
    return np.array(out)


def assert_same_mean(a, b, zmax=4.5):
    # 12 régions : sous l'hypothèse nulle, moyenne des z² ≈ χ²₁₂/12 ; P(> 2,5) ≈ 0,3 % (2,0
    # donnait ≈ 2 % d'échecs à tort, constaté sur des jeux de graines différents)
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    z = (a.mean(0) - b.mean(0)) / np.maximum(se, 1e-30)
    assert np.abs(z).max() < zmax, np.round(z, 2)
    assert (z ** 2).mean() < 2.5, (z ** 2).mean()


@pytest.fixture(scope="module")
def litho():
    # σs = 1 mm⁻¹ au lieu de 3,75 : marches 2 à 3 fois plus courtes, mêmes chemins de code
    return scenes.lithophane(n_leds=10, step=20, sigma_s=1.0)


@pytest.fixture(scope="module")
def litho_base(litho):
    # référence à 256 spp par graine, 24 graines : le rendu ordinaire a une queue lourde (max/
    # médiane ≈ 3 par région à 64 spp) et 12 graines × 64 spp sous-estimaient son erreur-type
    # (z ≈ −3,6 sur une même région pour deux oracles différents) ; réglage vérifié sur 8 jeux
    # de graines : |z| max ≤ 3,6, moyenne des z² ≤ 2,2
    return region_means(*litho, 32, 24, 256, 24, 8)


@pytest.mark.parametrize("kw", [dict(lam_passes=4), dict(lam_source=True), dict(split=4), dict(all_lights=True)],
                         ids=["lam16", "lam_sources", "dedoublement", "toutes_sources"])
def test_oracles_are_unbiased_on_lithophane(litho, litho_base, kw):
    assert_same_mean(litho_base, region_means(*litho, 32, 24, 32, 24, 8, seed0=5000, **kw))


def test_all_lights_mis_on_unequal_sources():
    """Sources de puissances très différentes (pmf inégales) vues par un sol diffus et
    atteintes aussi par tirage de la BSDF : le poids MIS doit prendre la densité sans pmf."""
    s = Scene()
    s.add(quad((-2, 0, -2), (0, 0, 4), (4, 0, 0)), Lambertian(0.7))
    s.add(quad((-0.5, 1.0, -0.5), (1.0, 0, 0), (0, 0, 1.0)), Light(Blackbody(3000, luminance=1.0)))   # normale −y
    s.add(Sphere((1.2, 0.6, 0.3), 0.15), Light(GaussianLine(520, 15, 40.0)))
    s.add(Sphere((-1.0, 0.3, 0.8), 0.05), Light(Blackbody(6500, luminance=300.0)))
    cam = Camera((0, 2.5, -2.5), (0, 0, 0), fov_y_deg=50)
    a = region_means(s, cam, 32, 24, 64, 10, 8)
    b = region_means(s, cam, 32, 24, 64, 10, 8, all_lights=True)
    assert_same_mean(a, b)
    assert b.var(0).mean() < a.var(0).mean()                 # l'oracle retire du bruit


def test_count_mode_same_draws_and_relief_never_sees_leds(litho):
    s, cam = litho
    a = DiagRenderer(s, cam, 32, 24, max_depth=32, seed=3)
    a.render_diag(16)
    b = DiagRenderer(s, cam, 32, 24, max_depth=32, seed=3)
    b.render_diag(16, count=True)
    # mêmes tirages : écarts d'arrondi seulement (le code ajouté change l'ordre des opérations)
    assert np.allclose(a.xyz(), b.xyz(), rtol=1e-6, atol=1e-6 * a.xyz().max())
    c = b.nee_counts()
    relief, plan, edges, other = c.values()
    assert relief["tires"] > 0 and relief["visibles"] == 0.0     # rayons perdus (pièce opaque)
    assert edges["visibles"] == 0.0
    assert plan["visibles"] > 0 and plan["Y"] > 0
    # la NEE comptée est la seule source d'éclairage direct : son Y ≤ Y de l'image
    assert plan["Y"] + other["Y"] <= 1.05 * b.xyz()[..., 1].mean()


def test_guards():
    s, cam = scenes.lithophane(n_leds=10, step=40)
    g = Scene()
    g.add(Sphere((0, 0, 0), 1.0), Dielectric(GLASSES["N-SF11"]))
    g.add(quad((-1, 2, -1), (2, 0, 0), (0, 0, 2)), Light(1.0))
    with pytest.raises(ValueError):
        check_lambda_independent(g)
    check_lambda_independent(s)
    p = source_density(s)
    assert p.sum() * 1.0 == pytest.approx(1.0, rel=1e-6) and p.min() > 0
    with pytest.raises(ValueError):
        DiagRenderer(g, Camera((0, 0, -4), (0, 0, 0)), 8, 8).render_diag(1, lam_passes=4)


def test_caustic_class():
    """Part caustique (diffus → spéculaire(s) → source) : nulle sans surface spéculaire ;
    sous une boule de verre lisse, la tache focalisée est presque entièrement caustique ;
    l'image totale est celle du rendu ordinaire (mêmes tirages)."""
    def scene(glass):
        s = Scene()
        s.add(quad((-2, 0, -2), (0, 0, 4), (4, 0, 0)), Lambertian(0.7))
        s.add(Sphere((0, 0.6, 0), 0.3), Dielectric(1.5) if glass else Lambertian(0.5))
        s.add(Sphere((0, 2.0, 0), 0.08), Light(Blackbody(4000, luminance=200.0)))
        return s
    cam = Camera((0, 2.5, -2.0), (0, 0, 0), fov_y_deg=40)
    r = DiagRenderer(scene(False), cam, 32, 24, max_depth=8, seed=5)
    r.render_diag(16, caustics=True)
    assert r.caustic_xyz().max() == 0.0
    a = DiagRenderer(scene(True), cam, 32, 24, max_depth=8, seed=5)
    a.render_diag(64, caustics=True)
    b = DiagRenderer(scene(True), cam, 32, 24, max_depth=8, seed=5)
    b.render_diag(64)
    assert np.allclose(a.xyz(), b.xyz(), rtol=1e-5, atol=1e-6 * a.xyz().max())
    Y, C = a.xyz()[..., 1], a.caustic_xyz()[..., 1]
    assert (C <= Y + 1e-6 * Y.max()).all() and C.sum() > 0
    spot = C > 0.5 * Y
    assert spot.any() and Y[spot].mean() > Y.mean()          # tache focalisée, plus lumineuse
