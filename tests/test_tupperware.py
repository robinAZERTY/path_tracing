"""Géométrie de la scène « boîte » (pathtracer/tupperware.py, geometry.rounded_rect_lathe).

- `rounded_rect_lathe` : prisme droit = aire du rectangle arrondi × hauteur ; décalage exact
  (distance au contour de base = |s|) ; maillages fermés et orientés ;
- boîte : volume de la cavité au ras de la lèvre compatible avec 1,0 L (rempli à 75–95 %) ;
- ménisque : profil analytique contre l'intégration numérique (RK4) de l'équation de Laplace
  2D z'' = z (1 + z'²)^{3/2} / ℓc² depuis la paroi, avec la pente imposée par l'angle de contact ;
- eau : mord de `bite` dans le verre sous la ligne de contact, ménisque posé sur la paroi.
"""
import math

import numpy as np
import pytest

from pathtracer.geometry import rounded_rect_frame, rounded_rect_lathe
from pathtracer.tupperware import (BoxDims, Meniscus, cavity_volume, glass_mesh, glass_profile,
                                   inner_profile, water_mesh, water_profile)


def signed_volume(m):
    t = m.triangles()
    return np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0


def edge_counts(m):
    """Arêtes par POSITION (les sommets dédoublés aux arêtes vives comptent une fois)."""
    key = np.round(m.positions, 9)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    idx = vid.ravel()[m.indices]
    e = np.sort(np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return c


def test_rounded_prism_volume_and_closure():
    a, b, r, h = 50.0, 30.0, 12.0, 7.0
    m = rounded_rect_lathe([(0.0, 0.0), (0.0, h)], a, b, r, corner_segments=512)
    exact = (4 * a * b - (4 - math.pi) * r * r) * h
    assert signed_volume(m) == pytest.approx(exact, rel=2e-5)
    assert (edge_counts(m) == 2).all()
    # sens de parcours inversé : même solide, toujours orienté vers l'extérieur
    m2 = rounded_rect_lathe([(0.0, h), (0.0, 0.0)], a, b, r, corner_segments=512)
    assert signed_volume(m2) == pytest.approx(exact, rel=2e-5)


def test_offset_is_exact():
    C, N = rounded_rect_frame(50.0, 30.0, 12.0, corner_segments=16)
    np.testing.assert_allclose(np.linalg.norm(N, axis=1), 1.0, atol=1e-12)
    for s in (-5.0, 0.0, 3.0):
        m = rounded_rect_lathe([(s, 0.0), (s, 1.0)], 50.0, 30.0, 12.0, corner_segments=16, smooth=False)
        p = m.positions[1:1 + len(C)][:, [0, 2]]
        np.testing.assert_allclose(np.linalg.norm(p - C, axis=1), 12.0 + s, atol=1e-9)


def test_glass_and_water_closed_and_outward():
    d = BoxDims()
    for m in (glass_mesh(d), water_mesh(d, 30.0)):
        assert (edge_counts(m) == 2).all()
        assert signed_volume(m) > 0
    lo, hi = glass_mesh(d).bounds()
    assert hi[0] - lo[0] == pytest.approx(d.length, abs=0.5)
    assert hi[2] - lo[2] == pytest.approx(d.width, abs=0.5)
    assert hi[1] == pytest.approx(d.height, abs=0.01) and lo[1] == 0.0          # lèvre : arc à segments


def test_cavity_volume_matches_one_litre():
    v = cavity_volume(BoxDims()) / 1e6          # L
    assert 1.0 / 0.95 <= v <= 1.0 / 0.75, v     # 1,0 L nominal = 75–95 % du ras de la lèvre


def test_glass_wall_thickness():
    d = BoxDims()
    p = glass_profile(d)
    # paroi : la distance (s, y) entre les droites extérieure et intérieure vaut l'épaisseur
    y = 30.0
    assert (d.s_out(y) - d.s_in(y)) * d.cos_d == pytest.approx(d.wall, rel=1e-12)
    assert p[:, 1].min() == 0.0 and p[:, 1].max() == pytest.approx(d.height, abs=0.01)


def rk4_meniscus(lc, slope0, h0, x_end, n=20000):
    def f(state):
        z, zp = state
        return np.array([zp, z * (1 + zp * zp) ** 1.5 / (lc * lc)])
    h = x_end / n
    st = np.array([h0, slope0])
    xs, zs = [0.0], [h0]
    for i in range(n):
        k1 = f(st)
        k2 = f(st + 0.5 * h * k1)
        k3 = f(st + 0.5 * h * k2)
        k4 = f(st + h * k3)
        st = st + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        xs.append((i + 1) * h)
        zs.append(st[0])
    return np.array(xs), np.array(zs)


@pytest.mark.parametrize("gamma,theta", [(0.030, 10.0), (0.0728, 30.0)])
def test_meniscus_matches_laplace_equation(gamma, theta):
    men = Meniscus(gamma=gamma, contact_deg=theta)
    lc, h0 = men.lc, men.h0()
    slope0 = -1.0 / math.tan(math.radians(theta))          # paroi verticale, angle θ côté liquide
    xs, zs = rk4_meniscus(lc, slope0, h0, 4.5 * lc)
    z = np.geomspace(h0, h0 * 0.03, 60)
    x = men.x_of_z(z, h0)
    z_num = np.interp(x, xs, zs)
    np.testing.assert_allclose(z_num, z, rtol=2e-3, atol=2e-5 * lc)
    assert x[0] == 0.0 and np.all(np.diff(x) > 0)


def test_water_bites_into_glass_and_meets_wall():
    d = BoxDims()
    men = Meniscus()
    prof, y_c = water_profile(d, 30.0, men, bite=0.2)
    assert y_c == pytest.approx(30.0 + men.h0(d.draft_deg))
    cav = inner_profile(d, offset=0.0, y_top=y_c)
    below = prof[:len(cav)]
    # sous la ligne de contact : à 0,2 mm de la surface intérieure, du côté du verre
    s, y = below[-1]                                            # paroi
    assert (s - d.s_in(y)) * d.cos_d == pytest.approx(0.2, abs=1e-9)
    R = d.fillet_in                                             # congé : même centre, rayon R + 0,2
    yc = d.bottom + R
    sc = d.s_in(yc) - R / d.cos_d
    np.testing.assert_allclose(np.hypot(below[:-1, 0] - sc, below[:-1, 1] - yc), R + 0.2, atol=1e-9)
    np.testing.assert_allclose(np.hypot(cav[:-1, 0] - sc, cav[:-1, 1] - yc), R, atol=1e-9)
    # le ménisque part de la paroi, à la ligne de contact, puis descend vers le niveau libre
    men_pts = prof[len(cav):]
    assert men_pts[0] == pytest.approx((d.s_in(y_c), y_c))
    assert np.all(np.diff(men_pts[:, 1]) < 0) and men_pts[-1, 1] == pytest.approx(30.0, abs=3e-3)


def _perp(d, y, p, outer):
    """Distance signée perpendiculaire à la paroi (< 0 du côté de l'eau / de l'intérieur du contour)."""
    from pathtracer.tupperware import _wall_at
    w = _wall_at(d, y, outer)
    sd, _, _ = w.sd(p[0], p[2])
    return float(sd) * d.cos_d


def test_submerged_bubbles_bite_glass_and_stay_under_water():
    from pathtracer.tupperware import submerged_bubbles
    d, level, sink = BoxDims(), 30.0, 0.2
    bub = submerged_bubbles(d, level, sink=sink)
    assert len(bub) > 100
    for b in bub:
        c, r = b.center, b.radius
        assert c[1] + r < level - 1.0                            # sous le ménisque
        if abs(c[1] - (d.bottom + (1 - sink) * r)) < 1e-9:       # fond
            assert _perp(d, d.bottom, c, False) < -(d.fillet_in + r)
        else:                                                    # paroi : centre à (1 − sink) r du verre
            assert _perp(d, c[1], c, False) == pytest.approx(-(1 - sink) * r, abs=0.02 * r + 1e-3)
    # pas de chevauchement
    C = np.array([b.center for b in bub]); R = np.array([b.radius for b in bub])
    D = np.linalg.norm(C[:, None] - C[None], axis=-1) + np.eye(len(R)) * 1e9
    assert (D > R[:, None] + R[None]).all()


def test_droplets_sit_on_glass_and_floor():
    from pathtracer.tupperware import droplets
    d, level, th = BoxDims(), 30.0, 40.0
    drops = droplets(d, level, contact_deg=th, floor_contact_deg=55.0)
    ct = math.cos(math.radians(th))
    n_out = n_in = n_floor = 0
    for s in drops:
        c, r = s.center, s.radius
        if c[1] < 0:                                             # sol : centre à r cos θ sous le plan
            n_floor += 1
            assert c[1] == pytest.approx(-r * math.cos(math.radians(55.0)))
            assert _perp(d, 0.0, c, True) > r                    # hors de la boîte
            continue
        po = _perp(d, c[1], c, True)
        if abs(po + r * ct) < 0.02 * r + 1e-3:                   # paroi extérieure, centre dans le verre
            n_out += 1
        else:                                                    # paroi intérieure, au-dessus de l'eau
            n_in += 1
            assert _perp(d, c[1], c, False) == pytest.approx(r * ct, abs=0.02 * r + 1e-3)
            assert c[1] - r > level
        # la sphère ne traverse pas le verre : l'autre face est hors d'atteinte
        assert r * (1 + ct) < d.wall
    assert n_out > 50 and n_in > 20 and n_floor > 3


def test_spheres_mesh_matches_spheres():
    from pathtracer.geometry import Sphere
    from pathtracer.tupperware import spheres_mesh
    sph = [Sphere((1.0, 2.0, 3.0), 0.5), Sphere((-4.0, 0.0, 1.0), 2.0)]
    m = spheres_mesh(sph, subdivisions=2)
    assert m.triangle_count == 2 * 320
    nv = len(m.positions) // 2
    for k, s in enumerate(sph):
        p = m.positions[k * nv:(k + 1) * nv]
        np.testing.assert_allclose(np.linalg.norm(p - s.center, axis=1), s.radius, rtol=1e-12)
        np.testing.assert_allclose(m.normals[k * nv:(k + 1) * nv], (p - s.center) / s.radius, atol=1e-12)
    assert (edge_counts(m) == 2).all() and signed_volume(m) > 0
