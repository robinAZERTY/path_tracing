"""Rendu complet : déterminisme, instances/matériaux, boîte de Cornell contre l'ancien moteur."""
import numpy as np
import pytest

from pathtracer import (GLASSES, Camera, Dielectric, Lambertian, Light, Mirror, Renderer, Scene,
                        Sphere, icosphere, quad, uv_sphere)
from pathtracer.scenes import cornell_box, showcase

#: Luminance moyenne de la boîte de Cornell (96×72, max_depth 8) par l'ANCIEN moteur (CPU
#: float64, sphères analytiques), 8 graines × 4096 spp : prototypes/phase0/README.md.
OLD_ENGINE_CORNELL_Y = 0.35240


def test_render_is_deterministic_and_finite():
    s = Scene(background=0.1).add(Sphere((0, 0, 0), 1), Dielectric(GLASSES["N-BK7"], roughness=0.2))
    s.add(Sphere((2, 2, -1), 0.5), Light(5.0))
    r = Renderer(s, Camera((0, 0, -5), (0, 0, 0)), 24, 16, seed=7)
    r.render(16)
    a = r.xyz()
    r.reset()
    r.render(16)
    assert np.isfinite(a).all() and np.array_equal(a, r.xyz())
    r.reset(seed=8)
    r.render(16)
    assert not np.array_equal(a, r.xyz())


def test_each_instance_gets_its_material():
    """Plusieurs BLAS (maillages) + la BLAS des sphères dans un four blanc : miroirs vus de
    face (rayon renvoyé vers le fond, aucun objet ne voit les autres) ; chaque objet renvoie
    exactement sa réflectance (correspondance InstanceID → objet → matériau)."""
    albedos = [0.2, 0.5, 0.8]
    s = Scene(background=1.0)
    for k, a in enumerate(albedos):
        s.add(quad((3 * k - 1, -1, 0), (0, 2, 0), (2, 0, 0)), Mirror(a))          # normale −z
    s.add(Sphere((0, 4, 0), 1.0), Mirror(0.35))
    s.add(icosphere((3, 4, 0), 1.0, 2), Mirror(0.65))
    s.add(Sphere((6, 4, 0), 1.0), Mirror(0.95))
    r = Renderer(s, max_depth=4)
    targets = [(0, 0, 0, 0.2), (3, 0, 0, 0.5), (6, 0, 0, 0.8), (0, 4, 0, 0.35), (3, 4, 0, 0.65), (6, 4, 0, 0.95)]
    for x, y, z, a in targets:
        m, e = r.probe((x + 0.01, y + 0.02, -5), (0, 0, 1), 1000).mean()
        assert m == pytest.approx(a, abs=1e-6), (x, y, m, a)


def test_cornell_box_matches_old_engine():
    """Même boîte de Cornell que l'ancien moteur : luminance moyenne à ±0,3 % (bruit de chaque
    côté ≈ 0,05 %)."""
    scene, cam = cornell_box()
    r = Renderer(scene, cam, 96, 72, max_depth=8, seed=1)
    r.render(4096)
    Y = r.xyz()[..., 1].mean()
    assert Y == pytest.approx(OLD_ENGINE_CORNELL_Y, rel=3e-3)


def test_meshed_cornell_close_to_analytic():
    """Sphères maillées (256 × 128, normales lissées, comme le prototype de phase 0) : même
    luminance moyenne que les sphères analytiques à 0,3 % près (phase 0 : −0,05 %)."""
    a, cam = cornell_box()
    b, _ = cornell_box(meshed_spheres=256)
    Y = []
    for s in (a, b):
        r = Renderer(s, cam, 64, 48, max_depth=8, seed=2)
        r.render(2048)
        Y.append(r.xyz()[..., 1].mean())
    assert Y[1] == pytest.approx(Y[0], rel=3e-3)


def test_showcase_renders():
    """Vitrine (deux sources, GGX, prisme dispersif, maillage lissé) : image finie, non noire."""
    s, cam = showcase()
    r = Renderer(s, cam, 48, 32, max_depth=12)
    r.render(32)
    x = r.xyz()
    assert np.isfinite(x).all() and x[..., 1].mean() > 0.01 and x.min() >= 0
