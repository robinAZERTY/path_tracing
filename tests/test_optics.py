"""Lois de l'interface, repères, aléa et tirages élémentaires du noyau (float32 GPU contre
formules fermées en float64)."""
import math

import numpy as np
import pytest

from conftest import chi2_z, unit
from refs import ref_fresnel_sp


@pytest.mark.parametrize("n", [1.33, 1.5, 1.78])
def test_fresnel_normal_incidence(kmod, n):
    R, rs2, rp2, cos_t = kmod.t_fresnel(1.0, 1.0 / n, _result="numpy")
    assert R == pytest.approx(((n - 1) / (n + 1)) ** 2, rel=1e-5)
    assert rs2 == pytest.approx(rp2, rel=1e-5) and cos_t == pytest.approx(1.0)


def test_fresnel_s_and_p_match_textbook_both_sides(kmod):
    """|rs|², |rp|² séparés (place de la polarisation) = formules de Fresnel, depuis l'air et
    depuis le verre, réflexion totale comprise."""
    c = np.linspace(0.001, 1.0, 2000).astype(np.float32)
    for n_i, n_t in ((1.0, 1.5), (1.5, 1.0), (1.0, 1.78)):
        out = kmod.t_fresnel(c, np.float32(n_i / n_t) * np.ones_like(c), _result="numpy")
        rs2, rp2 = ref_fresnel_sp(c.astype(float), n_i, n_t)
        assert np.allclose(out[:, 1], rs2, atol=2e-6, rtol=1e-4)
        assert np.allclose(out[:, 2], rp2, atol=2e-6, rtol=1e-4)
        assert np.allclose(out[:, 0], 0.5 * (rs2 + rp2), atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize("n", [1.33, 1.5])
def test_brewster_angle_cancels_p(kmod, n):
    th = math.atan(n)
    R, rs2, rp2, _ = kmod.t_fresnel(math.cos(th), 1.0 / n, _result="numpy")
    assert rp2 < 1e-9 and rs2 > 0.01


def test_total_internal_reflection_beyond_critical_angle(kmod):
    n = 1.5
    theta_c = math.asin(1 / n)
    R, _, _, cos_t = kmod.t_fresnel(math.cos(theta_c + 0.01), n, _result="numpy")
    assert R == 1.0 and cos_t == 0.0
    R, _, _, _ = kmod.t_fresnel(math.cos(theta_c - 0.01), n, _result="numpy")
    assert R < 1.0


def test_snell_law_and_reciprocity(kmod):
    n = 1.5
    th = np.linspace(0.05, 1.5, 50)
    out1 = kmod.t_fresnel(np.cos(th).astype(np.float32), np.full(50, 1 / n, np.float32), _result="numpy")
    th_t = np.arccos(np.clip(out1[:, 3].astype(float), -1, 1))
    assert np.allclose(np.sin(th), n * np.sin(th_t), rtol=2e-4)
    out2 = kmod.t_fresnel(np.ascontiguousarray(out1[:, 3]), np.full(50, n, np.float32), _result="numpy")   # sens inverse
    assert np.allclose(out1[:, 0], out2[:, 0], rtol=2e-3, atol=1e-6)


def test_refraction_direction(kmod):
    rng = np.random.default_rng(4)
    n = np.tile([0.0, 0.0, 1.0], (500, 1))
    d = unit(np.column_stack([rng.normal(size=(500, 2)), -np.abs(rng.normal(size=500)) - 0.2]))
    eta = 1 / 1.5
    t = kmod.t_refract(d.astype(np.float32), n.astype(np.float32), float(eta), _result="numpy")
    assert np.allclose(np.linalg.norm(t, axis=1), 1.0, atol=1e-5)
    # Snell vectoriel : composante tangentielle × η, même plan
    assert np.allclose(t[:, :2], eta * d[:, :2], atol=2e-5)
    assert np.all(t[:, 2] < 0)


def test_onb_is_orthonormal(kmod):
    rng = np.random.default_rng(0)
    n = unit(rng.normal(size=(5000, 3)))
    n[:4] = [[0, 0, 1], [0, 0, -1], [0, 0, -0.99999994], [1, 0, 0]]
    n = unit(n).astype(np.float32)
    t = kmod.t_onb_t(n, _result="numpy").astype(float)
    b = kmod.t_onb_b(n, _result="numpy").astype(float)
    M = np.stack([t, b, n.astype(float)], axis=1)
    assert np.allclose(M @ M.transpose(0, 2, 1), np.eye(3), atol=2e-6)
    assert np.allclose(np.einsum("ij,ij->i", np.cross(t, b), n), 1.0, atol=2e-6)   # repère direct


def test_rng_uniformity_and_independence(kmod):
    u = kmod.t_rnd4(7, np.arange(100_000, dtype=np.uint32), _result="numpy").astype(float)
    x = u.ravel()
    assert x.min() >= 0.0 and x.max() < 1.0
    assert x.mean() == pytest.approx(0.5, abs=3e-3)
    assert x.var() == pytest.approx(1 / 12, abs=2e-3)
    hist, _ = np.histogram(x, bins=20)
    chi2 = ((hist - len(x) / 20) ** 2 / (len(x) / 20)).sum()
    assert chi2 < 45                                 # χ² à 19 ddl, seuil ≈ 0,1 %
    c = np.corrcoef(u.T)                             # tirages successifs non corrélés
    assert np.abs(c - np.eye(4)).max() < 0.02
    h2, _, _ = np.histogram2d(u[:, 0], u[:, 1], bins=10)
    assert ((h2 - 1000) ** 2 / 1000).sum() < 160     # χ² à 99 ddl


def test_cosine_hemisphere_distribution(kmod):
    """cosθ² uniforme (densité cosθ/π) et φ uniforme."""
    u = np.random.default_rng(1).random((200_000, 2)).astype(np.float32)
    d = kmod.t_cosine(u, _result="numpy").astype(float)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-5) and d[:, 2].min() >= 0
    for x in (d[:, 2] ** 2, np.mod(np.arctan2(d[:, 1], d[:, 0]), 2 * np.pi) / (2 * np.pi)):
        obs, _ = np.histogram(x, bins=50, range=(0, 1))
        assert chi2_z(obs.astype(float), np.full(50, len(x) / 50)) < 4


def test_cone_sampling_is_uniform_in_solid_angle(kmod):
    axis = unit([0.3, -0.5, 0.8])
    omc = 0.2
    u = np.random.default_rng(2).random((200_000, 2)).astype(np.float32)
    d = kmod.t_cone(axis.astype(np.float32), float(omc), u, _result="numpy").astype(float)
    c = d @ axis
    assert c.min() >= 1 - omc - 1e-5
    obs, _ = np.histogram((1 - c) / omc, bins=50, range=(0, 1))
    assert chi2_z(obs.astype(float), np.full(50, len(c) / 50)) < 4


def test_sphere_cone_stable_for_tiny_angles(kmod):
    r2 = np.array([1e-6, 0.25, 0.81, 1e-2], np.float32)
    d2 = np.array([1e6, 1.0, 1.0, 1e4], np.float32)
    got = kmod.t_sphere_omc(r2, d2, _result="numpy")
    s2 = r2.astype(float) / d2.astype(float)
    ref = s2 / (1 + np.sqrt(1 - s2))                  # = 1 − √(1 − s²)
    assert np.allclose(got, ref, rtol=1e-5)


def test_triangle_sampling_is_uniform(kmod):
    """Les 4 sous-triangles des milieux reçoivent chacun 1/4 des points."""
    p0, e1, e2 = np.array([0.2, 0.1, 0.0]), np.array([1.0, 0.3, 0.0]), np.array([0.1, 0.9, 0.0])
    u = np.random.default_rng(3).random((100_000, 2)).astype(np.float32)
    x = kmod.t_triangle(*(v.astype(np.float32) for v in (p0, e1, e2)), u, _result="numpy").astype(float)
    B = np.linalg.solve(np.column_stack([e1[:2], e2[:2]]), (x[:, :2] - p0[:2]).T).T   # (β1, β2)
    b1, b2 = B[:, 0], B[:, 1]
    assert b1.min() > -1e-5 and b2.min() > -1e-5 and (b1 + b2).max() < 1 + 1e-5
    cls = np.where(b1 > 0.5, 0, np.where(b2 > 0.5, 1, np.where(b1 + b2 < 0.5, 2, 3)))
    obs = np.bincount(cls, minlength=4).astype(float)
    assert chi2_z(obs, np.full(4, len(u) / 4)) < 4


def test_sphere_intersection_matches_float64(kmod):
    rng = np.random.default_rng(5)
    n = 20_000
    sph = np.array([0.3, -0.2, 0.5, 0.7])
    o = rng.uniform(-6, 6, (n, 3))
    o[: n // 4] = sph[:3] + unit(rng.normal(size=(n // 4, 3))) * 0.5     # origines intérieures
    d = unit(sph[:3] + rng.normal(scale=0.5, size=(n, 3)) - o)
    got = kmod.t_intersect_sphere(o.astype(np.float32), d.astype(np.float32),
                                  sph.astype(np.float32), _result="numpy").astype(float)
    oc = o - sph[:3]
    b = np.einsum("ij,ij->i", oc, d)
    c = np.einsum("ij,ij->i", oc, oc) - sph[3] ** 2
    disc = b * b - c
    sq = np.sqrt(np.clip(disc, 0, None))
    t0, t1 = -b - sq, -b + sq
    ref = np.where(disc < 0, -1.0, np.where(t0 > 0, t0, np.where(t1 > 0, t1, -1.0)))
    clear = np.abs(disc) > 1e-4                       # loin des tangences
    assert np.allclose(got[clear], ref[clear], rtol=1e-4, atol=1e-5)
