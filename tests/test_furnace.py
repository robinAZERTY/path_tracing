"""Fours blancs (environnement uniforme de radiance 1) : solutions exactes.
Chaque test vérifie |estimation − exact| < 4 erreurs-types (+ marge numérique)."""
import math

import numpy as np
import pytest

from conftest import assert_close
from pathtracer import GLASSES, Dielectric, Lambertian, Mirror, Renderer, Scene, Sphere, icosphere, quad
from refs import ref_albedo, ref_mirror_albedo


def probe(scene, o, d, n=200_000, seed=1, **kw):
    r = Renderer(scene, max_depth=kw.pop("max_depth", 64))
    return r.probe(o, d, n, seed=seed, **kw).mean()


def test_furnace_diffuse_sphere():
    s = Scene(background=1.0).add(Sphere((0, 0, 0), 1), Lambertian(0.6))
    assert_close(*probe(s, (0, 0, -5), (0, 0, 1)), 0.6)


def test_furnace_mirror_sphere():
    s = Scene(background=1.0).add(Sphere((0, 0, 0), 1), Mirror(0.7))
    assert_close(*probe(s, (0, 0, -5), (0.05, 0.1, 1)), 0.7)


@pytest.mark.parametrize("ior", [1.33, GLASSES["N-BK7"], GLASSES["N-SF11"]], ids=["1.33", "N-BK7", "N-SF11"])
def test_furnace_clear_glass_conserves_energy(ior):
    """Un diélectrique non absorbant ne crée ni ne détruit d'énergie : L = 1 (réflexions
    internes comprises), au centre, à mi-rayon et presque rasant."""
    s = Scene(background=1.0).add(Sphere((0, 0, 0), 1), Dielectric(ior=ior))
    for d in [(0, 0, 1), (0.12, 0.05, 1), (0.19, 0.0, 1)]:
        assert_close(*probe(s, (0, 0, -5), d), 1.0, tol=2e-5)


def test_furnace_faceted_glass_mesh():
    """Même conservation à travers un maillage fermé à facettes (BLAS de triangles)."""
    s = Scene(background=1.0).add(icosphere((0, 0, 0), 1.0, 2), Dielectric(GLASSES["N-SF11"]))
    for d in [(0, 0, 1), (0.1, 0.07, 1)]:
        assert_close(*probe(s, (0, 0, -5), d), 1.0, tol=2e-5)


def test_absorbing_glass_follows_beer_lambert_on_axis():
    """Rayon axial, sphère n = 1,5 : R + (1−R)² a / (1 − R² a²) + (1−R)² R a² / (1 − R² a²),
    a = e^{−2σr} (transmission et chemins renvoyés vers l'arrière)."""
    sigma, r, n = 0.3, 1.0, 1.5
    s = Scene(background=1.0).add(Sphere((0, 0, 0), r), Dielectric(ior=n, absorption=sigma))
    R = ((n - 1) / (n + 1)) ** 2
    a = math.exp(-sigma * 2 * r)
    T = (1 - R) ** 2 * a / (1 - R ** 2 * a ** 2)
    back = R + (1 - R) ** 2 * R * a ** 2 / (1 - R ** 2 * a ** 2)
    assert_close(*probe(s, (0, 0, -5), (0, 0, 1), n=400_000), T + back, tol=2e-5)


def rough_plane(material):
    return Scene(background=1.0).add(quad((-50, 0, -50), (0, 0, 100), (100, 0, 0)), material)   # normale +y


@pytest.mark.parametrize("a", [0.1, 0.4, 0.8])
def test_rough_dielectric_single_interface_energy_loss(a):
    """Une seule interaction avec un plan rugueux n = 1,5 : L = albédo directionnel du modèle
    (perte d'énergie de la diffusion simple), vu de l'air et du verre, à 3 incidences.
    Référence : quadrature indépendante des formules publiées (grille 1000 × 240 : écart
    ≤ 6·10⁻⁴ avec 3000 × 720, mesuré)."""
    s = rough_plane(Dielectric(1.5, roughness=a))
    worst = 0.0
    for side in (1, -1):
        for cos_o in (0.9, 0.5, 0.2):
            th = math.acos(cos_o)
            o = np.array([-3 * math.sin(th), side * 3 * cos_o, 0.0])
            m, e = probe(s, o, -o, seed=3)
            ref = ref_albedo(cos_o, 1.0, 1.5, a, 1000, 240) if side == 1 else ref_albedo(cos_o, 1.5, 1.0, a, 1000, 240)
            assert m == pytest.approx(ref, abs=max(4 * e, 2e-3)), (side, cos_o, m, ref, e)
            worst = max(worst, 1 - ref)
    if a >= 0.4:
        assert worst > 0.02            # le test voit bien la perte d'énergie du modèle


def test_small_roughness_no_energy_loss():
    s = rough_plane(Dielectric(1.5, roughness=1e-3))
    for side in (1, -1):
        o = np.array([-1.5, side * 2.6, 0.0])
        m, _ = probe(s, o, -o, n=50_000)
        assert m == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("a", [0.2, 0.7])
def test_rough_mirror_single_interface(a):
    """Plan métallique rugueux de réflectance 0,8 : L = 0,8 × albédo directionnel GGX."""
    s = rough_plane(Mirror(0.8, roughness=a))
    for cos_o in (0.9, 0.4):
        th = math.acos(cos_o)
        o = np.array([-3 * math.sin(th), 3 * cos_o, 0.0])
        m, e = probe(s, o, -o, seed=4)
        ref = 0.8 * ref_mirror_albedo(cos_o, a, 1000, 240)
        assert m == pytest.approx(ref, abs=max(4 * e, 2e-3)), (cos_o, m, ref, e)
