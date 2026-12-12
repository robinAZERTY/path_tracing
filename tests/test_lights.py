"""Éclairage direct analytique, sources multiples, NEE + MIS sans biais."""
import math

import numpy as np
import pytest

from conftest import assert_close
from pathtracer import (Blackbody, Dielectric, Lambertian, Light, Mirror, Renderer, Scene, Sphere,
                        quad)


def probe(scene, o, d, n=200_000, seed=1, use_nee=True, depth=64):
    return Renderer(scene, max_depth=depth, use_nee=use_nee).probe(o, d, n, seed=seed).mean()


def floor(rho):
    return quad((-50, -50, 0), (100, 0, 0), (0, 100, 0)), Lambertian(rho)        # normale +z


@pytest.mark.parametrize("use_nee", [True, False])
def test_sphere_light_irradiance_on_diffuse_plane(use_nee):
    """Plan lambertien (normale +z) sous une sphère émissive de rayon R à hauteur D :
    E = π Le (R/D)², L = ρ/π · E (fond noir, source non réfléchissante)."""
    rho, Le, R, D = 0.5, 3.0, 0.5, 2.0
    s = Scene(background=0.0).add(*floor(rho)).add(Sphere((0, 0, D), R), Light(Le))
    o = np.array([3.0, 0.0, 1.0])
    assert_close(*probe(s, o, -o, n=200_000 if use_nee else 1_000_000, use_nee=use_nee), rho * Le * (R / D) ** 2)


def _irradiance_from_square(h, a, n=600):
    """Quadrature indépendante : E/Le = ∫ cosθ cosθ' / r² dA (carré 2a × 2a à hauteur h)."""
    x = (np.arange(n) + 0.5) / n * 2 * a - a
    X, Y = np.meshgrid(x, x)
    r2 = X ** 2 + Y ** 2 + h ** 2
    return float(np.sum(h * h / r2 ** 2) * (2 * a / n) ** 2)


@pytest.mark.parametrize("use_nee", [True, False])
def test_quad_light_irradiance_on_diffuse_plane(use_nee):
    rho, Le, h, a = 0.8, 2.0, 1.5, 0.75
    s = Scene(background=0.0).add(*floor(rho))
    s.add(quad((-a, -a, h), (0, 2 * a, 0), (2 * a, 0, 0)), Light(Le))       # normale −z
    o = np.array([2.5, 0.3, 0.8])
    assert_close(*probe(s, o, -o, n=200_000 if use_nee else 1_000_000, use_nee=use_nee),
                 rho / math.pi * Le * _irradiance_from_square(h, a), tol=1e-4)


def test_emitter_is_one_sided():
    s = Scene(background=0.0).add(quad((-1, -1, 0), (2, 0, 0), (0, 2, 0)), Light(1.0))   # normale +z
    front, _ = probe(s, (0, 0, 3), (0, 0, -1), n=2000)
    back, _ = probe(s, (0, 0, -3), (0, 0, 1), n=2000)
    assert front == pytest.approx(1.0) and back == 0.0


def test_direct_view_of_lights():
    """Sphère et carré émissifs vus directement : luminance Y = celle du corps noir."""
    s = Scene(background=0.0).add(Sphere((0, 0, 0), 0.5), Light(Blackbody(4000, luminance=3.0)))
    s.add(quad((2, -1, 0), (0, 2, 0), (2, 0, 0)), Light(Blackbody(6500, luminance=0.7)))     # normale −z
    r = Renderer(s)
    for o, d, Y in (((0, 0, -4), (0.05, 0.02, 1), 3.0), ((3, 0, -4), (0.1, 0.1, 1), 0.7)):
        p = r.probe(o, d, 200_000)
        assert_close(*p.mean_se(p.luminance()), Y, tol=3e-3 * Y)     # 3e-3 : table à 0,1 nm


def two_lights(which: str, rho=0.6):
    """Plan diffus + sphère source (puissante) et/ou carré source (faible) : pmf ∝ puissance
    très inégales, le choix des sources compte dans chaque estimation."""
    s = Scene(background=0.0).add(*floor(rho))
    if "A" in which:
        s.add(Sphere((1.0, 0.5, 2.0), 0.3), Light(Blackbody(3000, luminance=40.0)))
    if "B" in which:
        s.add(quad((-1.5, -1.0, 1.2), (0, 1.0, 0), (1.0, 0, 0)), Light(Blackbody(6500, luminance=1.5)))
    return s


@pytest.mark.parametrize("use_nee", [True, False])
def test_multiple_lights_add_up(use_nee):
    """Linéarité : image(A + B) = image(A) + image(B), points de vue variés."""
    n = 300_000 if use_nee else 1_000_000
    for o, t in (((3.0, 0.0, 1.0), (0, 0, 0)), ((-2.0, 1.0, 2.0), (-0.5, -0.2, 0)), ((0.5, -2.5, 1.5), (0.8, 0.4, 0))):
        d = np.subtract(t, o)
        mab, eab = probe(two_lights("AB"), o, d, n=n, seed=11, use_nee=use_nee)
        ma, ea = probe(two_lights("A"), o, d, n=n, seed=12, use_nee=use_nee)
        mb, eb = probe(two_lights("B"), o, d, n=n, seed=13, use_nee=use_nee)
        assert abs(mab - (ma + mb)) < 4 * math.sqrt(eab ** 2 + ea ** 2 + eb ** 2), (o, mab, ma, mb)


def glass_scene(material, big_light=False):
    """Boule (matériau donné) posée sur un sol diffus ; petite sphère source ou grand panneau
    (pdf de la lampe ~ pdf de la BSDF : c'est là qu'une erreur de poids MIS se voit)."""
    s = Scene(background=0.0)
    s.add(Sphere((0, 1, 0), 1.0), material)
    s.add(quad((-10, 0, -10), (0, 0, 20), (20, 0, 0)), Lambertian(0.6))
    if big_light:
        s.add(quad((-2, 4, -3), (4, 0, 0), (0, 0, 4)), Light(Blackbody(4000, luminance=2.0)))
    else:
        s.add(Sphere((2.5, 4.0, -1.0), 0.4), Light(Blackbody(4000, luminance=20.0)))
    return s


RAYS = [((0, 1.3, -4), (0, 1.0, 0)),          # boule : reflet et transmission
        ((0, 3.0, -4), (-0.2, 0.0, 1.8)),     # sol derrière la boule (caustique, ombre)
        ((0.6, 1.0, -4), (0.6, 1.0, 0))]      # bord de la boule


@pytest.mark.parametrize("case", ["verre_rugueux", "verre_rugueux_grande_source", "miroir_rugueux",
                                  "miroir_rugueux_grande_source", "verre_lisse", "diffus_grande_source"])
def test_nee_is_unbiased(case):
    """Même moyenne avec et sans NEE (α = 0,3 ; verre N-BK7 dispersif pour le verre rugueux)."""
    from pathtracer import GLASSES
    mat = {"verre_rugueux": Dielectric(GLASSES["N-BK7"], roughness=0.3),
           "miroir_rugueux": Mirror(0.9, roughness=0.3),
           "verre_lisse": Dielectric(1.5),
           "diffus": Lambertian(0.5)}[case.replace("_grande_source", "")]
    s = glass_scene(mat, case.endswith("grande_source"))
    gain = []
    for o, t in RAYS:
        d = np.subtract(t, o)
        m1, e1 = probe(s, o, d, n=400_000, seed=7, use_nee=True)
        m0, e0 = probe(s, o, d, n=1_000_000, seed=8, use_nee=False)
        assert abs(m0 - m1) <= 4 * math.hypot(e0, e1) + 1e-9, (o, m0, m1, e0, e1)
        if e1 > 0:
            gain.append((e0 / e1) ** 2 * 0.4)        # rapport des variances à nombre de chemins égal
    if case in ("verre_rugueux", "miroir_rugueux"):
        assert max(gain) > 1.5                       # petite source : la NEE réduit bien l'erreur
