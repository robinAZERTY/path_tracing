"""Mousse de la scène « boîte » (pathtracer/foam.py) : cellules de Laguerre, bords de Plateau.

- chaque film est sur la frontière d'une cellule de Laguerre : calotte (sur la sphère de la
  cellule qui l'emporte en puissance |x − c|² − r²) ou paroi (sur le plan radical des DEUX
  cellules qui l'emportent, à l'intérieur des deux sphères) ; aucun film dans une autre cellule ;
- aucun film sous l'eau ni hors de la paroi de verre ;
- chaque arête de paroi porte un bord de Plateau assez épais pour boucher la fente entre la
  paroi (polygone inscrit) et les calottes (sphères facettées) ;
- poches d'air fermées, sous le plan d'eau ; découpages exacts ; même graine → même mousse.
"""
import numpy as np
import pytest

from pathtracer.foam import (CAPSULE_INSCRIBED, FoamParams, build_foam, clip_polygon, clip_triangles,
                             sphere_level, sphere_sagitta, unit_sphere)
from pathtracer.tupperware import BoxDims, inner_wall

LEVEL = 30.0


@pytest.fixture(scope="module")
def foam():
    wall = inner_wall(BoxDims(), LEVEL)
    return build_foam(LEVEL, wall), wall


def film_points(fg, n=40000, seed=0):
    """Centres de triangles de films tirés au hasard (toutes classes)."""
    T = np.concatenate([m.triangles() for m, _ in fg.films])
    idx = np.random.default_rng(seed).choice(len(T), size=min(n, len(T)), replace=False)
    return T[idx].mean(1)


def powers(x, C, R):
    """Puissance de chaque point par rapport à chaque sphère, par paquets : (n, N)."""
    out = []
    for k in range(0, len(x), 4000):
        q = x[k:k + 4000]
        out.append(((q[:, None, :] - C[None]) ** 2).sum(-1) - R[None] ** 2)
    return np.concatenate(out)


def test_films_on_laguerre_cell_boundaries(foam):
    fg, _ = foam
    x = film_points(fg)
    P = powers(x, fg.centers, fg.radii)
    order = np.argsort(P, axis=1)
    i1, i2 = order[:, 0], order[:, 1]
    p1 = np.take_along_axis(P, i1[:, None], 1)[:, 0]
    p2 = np.take_along_axis(P, i2[:, None], 1)[:, 0]
    r1 = fg.radii[i1]
    # calotte : sur la sphère gagnante ; un centre de facette est en retrait de la flèche f du
    # niveau de subdivision (|x − c| = r (1 − f) : puissance ≈ −2 f r²)
    sag = {lvl: float(1.0 - np.linalg.norm(unit_sphere(lvl).mean(1), axis=1).min()) for lvl in (2, 3, 4, 5)}
    f = np.array([sag[sphere_level(r, l == 2)] for r, l in zip(fg.radii, fg.layer)])[i1]
    cap = (p1 <= 1e-9 * r1 ** 2) & (p1 >= -2.05 * f * r1 ** 2)
    # paroi : sur le plan radical des deux gagnantes, dedans les deux sphères
    wall = (np.abs(p1 - p2) <= 1e-6 * (1.0 + np.abs(p1))) & (p1 <= 1e-6)
    bad = ~(cap | wall)
    assert bad.mean() == 0.0, f"{bad.sum()} points hors des frontières de cellules, ex. {x[bad][:3]}"
    # les deux familles sont présentes
    assert cap.mean() > 0.3 and wall.mean() > 0.005      # parois : peu de grands triangles


def test_no_film_under_water_or_in_glass(foam):
    fg, wall = foam
    for m, _ in fg.films:
        p = m.positions
        assert p[:, 1].min() >= LEVEL - 1e-9
        # paroi intérieure avec dépouille : le contour s'élargit de tan δ par mm
        sd, _, _ = wall.sd(p[:, 0], p[:, 2])
        assert (sd - (p[:, 1] - LEVEL) * wall.tan_draft).max() <= 0.0


def test_plateau_borders_cover_wall_edges(foam):
    """Toute arête de paroi porte un bord de Plateau ; sur le cercle d'intersection des deux
    sphères, la fente entre l'arête (corde, flèche ρ (1 − cos π/k)) et les calottes facettées
    (flèche de la subdivision) reste sous le rayon inscrit de la capsule à 5 côtés."""
    fg, _ = foam
    A, B, rad = fg.border_axes
    key = lambda a, b: tuple(sorted((tuple(np.round(a, 4)), tuple(np.round(b, 4)))))
    radius = {key(a, b): r for a, b, r in zip(A, B, rad)}
    sag = np.array([sphere_sagitta(sphere_level(r, l == 2)) * r for r, l in zip(fg.radii, fg.layer)])
    missing, thin, on_circle = 0, 0, 0
    for P, (i, j, ctr, rho, k) in zip(fg.wall_polygons, fg.wall_info):
        on = np.abs(np.linalg.norm(P - ctr, axis=1) - rho) < 1e-7 * (1.0 + rho)
        for q, (a, b) in enumerate(zip(P, np.roll(P, -1, 0))):
            r = radius.get(key(a, b))
            if r is None:
                missing += np.linalg.norm(b - a) > 1e-4
                continue
            if on[q] and on[(q + 1) % len(P)]:           # arête sur le cercle (pas une ligne triple)
                on_circle += 1
                if CAPSULE_INSCRIBED * r < rho * (1.0 - np.cos(np.pi / k)) + max(sag[i], sag[j]):
                    thin += 1
    assert missing == 0
    assert on_circle > 1000
    assert thin == 0


def test_pockets_closed_and_under_water(foam):
    fg, _ = foam
    assert fg.pockets
    for m in fg.pockets[:200]:
        assert m.positions[:, 1].max() <= LEVEL + 0.02 + 1e-9
        key = np.round(m.positions, 9)
        _, vid = np.unique(key, axis=0, return_inverse=True)
        idx = vid.ravel()[m.indices]
        e = np.sort(np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]]), axis=1)
        _, c = np.unique(e, axis=0, return_counts=True)
        assert (c == 2).all()


def test_budget_and_determinism(foam):
    fg, wall = foam
    assert 800 < len(fg.radii) < 3000
    assert fg.triangle_count < 4_000_000         # publié au README
    again = build_foam(LEVEL, wall, FoamParams(), )
    np.testing.assert_array_equal(again.centers, fg.centers)
    assert again.triangle_count == fg.triangle_count
    # pas de tours : la 2e couche repose sur la 1re
    top = fg.centers[:, 1] + fg.radii
    assert top[fg.layer != 2].max() < LEVEL + 3 * FoamParams().r_max


def test_clipping_is_exact():
    rng = np.random.default_rng(1)
    T = rng.normal(size=(500, 3, 3))
    n, d = np.array([0.3, -0.5, 0.8]), 0.2
    n = n / np.linalg.norm(n)
    out = clip_triangles(T, n, d)
    assert (out @ n).max() <= d + 1e-12
    area = lambda t: 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    # aire gardée + aire coupée = aire totale (coupe par le demi-espace opposé)
    assert area(out) + area(clip_triangles(T, -n, -d)) == pytest.approx(area(T), rel=1e-12)
    sq = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    half = clip_polygon(sq, np.array([1.0, 0, 0]), 0.25)
    assert len(half) == 4 and half[:, 0].max() == pytest.approx(0.25)
