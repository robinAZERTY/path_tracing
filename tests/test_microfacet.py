"""Microfacettes GGX du noyau (diélectrique et miroir rugueux) contre les formes publiées
(Walter et al. 2007 ; Heitz 2018), réécrites en numpy dans refs.py."""
import numpy as np
import pytest

from conftest import chi2_z
from refs import (expected_histogram, local_dir, ref_bsdf, ref_D, ref_G1, ref_mirror,
                  sphere_histogram)

F32 = np.float32


def rand_dirs(rng, n, th_max=np.pi):
    th = rng.uniform(0, th_max, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)


def test_ggx_D_G1_match_published_form(kmod):
    rng = np.random.default_rng(1)
    for a in (0.05, 0.3, 0.9):
        h = rand_dirs(rng, 2000, 1.55)
        D = kmod.t_ggx_D(h.astype(F32), float(a), _result="numpy")
        assert np.allclose(D, ref_D(h[:, 2], a), rtol=2e-4)
        G = kmod.t_ggx_G1((h * [1, 1, -1]).astype(F32), float(a), _result="numpy")
        assert np.allclose(G, ref_G1(h[:, 2], a), rtol=2e-4)


@pytest.mark.parametrize("a", [0.05, 0.3, 0.9])
def test_ggx_D_is_normalised(kmod, a):
    """∫ D(h) cosθh dω = 1, quadrature sur la D du noyau."""
    n = 200_000
    c = (np.arange(n) + 0.5) / n
    h = np.stack([np.sqrt(1 - c * c), np.zeros(n), c], -1).astype(F32)
    D = kmod.t_ggx_D(h, float(a), _result="numpy").astype(float)
    assert np.sum(D * c) * 2 * np.pi / n == pytest.approx(1.0, rel=2e-3)


def test_dielectric_f_pdf_match_walter(kmod):
    """f et pdf = forme publiée (réflexion et transmission, des deux côtés, au-delà de
    l'angle critique depuis le verre)."""
    rng = np.random.default_rng(2)
    for n_o, n_t in ((1.0, 1.5), (1.5, 1.0), (1.0, 1.33)):
        for a in (0.1, 0.4):
            wo = rand_dirs(rng, 3000, 1.5)
            wi = rand_dirs(rng, 3000)
            out = kmod.t_rough_dielectric_f_pdf(wo.astype(F32), wi.astype(F32), float(n_t / n_o), float(a),
                                                _result="numpy").astype(float)
            fr, pr = ref_bsdf(wo, wi, n_o, n_t, a)
            bad = ~(np.isclose(out[:, 0], fr, rtol=2e-3, atol=1e-7) & np.isclose(out[:, 1], pr, rtol=2e-3, atol=1e-7))
            assert bad.sum() <= 3, (n_o, n_t, a, bad.sum())      # float32 : cas dégénérés rarissimes


def test_dielectric_reciprocity(kmod):
    """f_R(wo, wi) = f_R(wi, wo) ; f_T(wo, wi)/n_wi² = f_T(wi, wo)/n_wo² (Walter §4.2)."""
    rng = np.random.default_rng(3)
    flip = np.array([1.0, 1.0, -1.0])
    for n_o, n_t in ((1.0, 1.5), (1.5, 1.0)):
        a = rng.uniform(0.05, 0.8, 1000).astype(F32)
        wo, wr = rand_dirs(rng, 1000, 1.4), rand_dirs(rng, 1000, 1.4)
        f1 = kmod.t_rough_dielectric_f_pdf(wo.astype(F32), wr.astype(F32), float(n_t / n_o), a, _result="numpy")[:, 0]
        f2 = kmod.t_rough_dielectric_f_pdf(wr.astype(F32), wo.astype(F32), float(n_t / n_o), a, _result="numpy")[:, 0]
        assert np.allclose(f1, f2, rtol=2e-3, atol=1e-9)
        wt = wr * flip
        g1 = kmod.t_rough_dielectric_f_pdf(wo.astype(F32), wt.astype(F32), float(n_t / n_o), a, _result="numpy")[:, 0]
        g2 = kmod.t_rough_dielectric_f_pdf((wt * flip).astype(F32), (wo * flip).astype(F32), float(n_o / n_t), a,
                                           _result="numpy")[:, 0]
        assert np.allclose(g1 / n_t ** 2, g2 / n_o ** 2, rtol=2e-2, atol=1e-7)   # float32 (ancien test : 2e-2)


def draws_dielectric(kmod, wo, eta, a, n, seed):
    u = np.random.default_rng(seed).random((n, 3)).astype(F32)
    return kmod.t_rough_dielectric_sample(wo.astype(F32), float(eta), float(a), u, _result="numpy").astype(float)


def draws_mirror(kmod, wo, a, n, seed):
    u = np.random.default_rng(seed).random((n, 2)).astype(F32)
    return kmod.t_rough_mirror_sample(wo.astype(F32), float(a), u, _result="numpy").astype(float)


@pytest.mark.parametrize("n_o,n_t,a,th", [(1.0, 1.5, 0.3, 0.4), (1.5, 1.0, 0.2, 0.3), (1.5, 1.0, 0.5, 1.0),
                                          (1.0, 1.33, 0.05, 1.2)])
def test_dielectric_sample_weight_equals_f_cos_over_pdf(kmod, n_o, n_t, a, th):
    wo = local_dir(th, 0.3)
    d = draws_dielectric(kmod, wo, n_t / n_o, a, 20_000, 5)
    d = d[d[:, 3] > 0]
    f, p = ref_bsdf(np.broadcast_to(wo, d[:, :3].shape), d[:, :3], n_o, n_t, a)
    assert np.all(p > 0)
    ref = f * np.abs(d[:, 2]) / p
    assert np.quantile(np.abs(d[:, 3] - ref) / ref, 0.999) < 0.02


@pytest.mark.parametrize("n_o,n_t,a,th", [(1.0, 1.5, 0.3, 0.5), (1.5, 1.0, 0.4, 0.6), (1.0, 1.5, 0.6, 1.2),
                                          (1.5, 1.0, 0.3, 1.0)])
def test_dielectric_sampling_chi2_against_pdf(kmod, n_o, n_t, a, th):
    """Histogramme de 300 000 directions tirées (40 × 24 cases d'angle solide égal) contre
    N ∫_case pdf dω (pdf publiée) ; masse de la pdf = fraction de tirages valides."""
    wo = local_dir(th, 0.0)
    N = 300_000
    d = draws_dielectric(kmod, wo, n_t / n_o, a, N, 11)
    ok = d[:, 3] > 0
    obs = sphere_histogram(d[ok, :3])
    exp = expected_histogram(lambda wi: ref_bsdf(np.broadcast_to(wo, wi.shape), wi, n_o, n_t, a)[1], N)
    assert exp.sum() / N == pytest.approx(ok.mean(), abs=3e-3)
    assert chi2_z(obs.ravel(), exp.ravel()) < 4.0


def test_mirror_f_pdf_and_sampling(kmod):
    rng = np.random.default_rng(6)
    for a in (0.05, 0.3, 0.7):
        wo, wi = rand_dirs(rng, 3000, 1.5), rand_dirs(rng, 3000)
        out = kmod.t_rough_mirror_f_pdf(wo.astype(F32), wi.astype(F32), float(a), _result="numpy").astype(float)
        fr, pr = ref_mirror(wo, wi, a)
        assert np.allclose(out[:, 0], fr, rtol=2e-3, atol=1e-7)
        assert np.allclose(out[:, 1], pr, rtol=2e-3, atol=1e-7)
    for a, th in ((0.3, 0.5), (0.6, 1.2)):
        wo = local_dir(th, 0.0)
        N = 300_000
        d = draws_mirror(kmod, wo, a, N, 12)
        ok = d[:, 3] > 0
        f, p = ref_mirror(np.broadcast_to(wo, d[ok, :3].shape), d[ok, :3], a)
        assert np.quantile(np.abs(d[ok, 3] - f * d[ok, 2] / p) / (f * d[ok, 2] / p), 0.999) < 0.02
        exp = expected_histogram(lambda wi: ref_mirror(np.broadcast_to(wo, wi.shape), wi, a)[1], N)
        assert exp.sum() / N == pytest.approx(ok.mean(), abs=3e-3)
        assert chi2_z(sphere_histogram(d[ok, :3]).ravel(), exp.ravel()) < 4.0
