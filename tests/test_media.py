"""Milieux homogènes dans un diélectrique (phase 4). Références exactes ou indépendantes :
- Henyey-Greenstein : forme publiée, normalisation par quadrature, χ² des directions
  tirées, cos moyen = g ;
- fours blancs : sphère remplie d'un milieu sans absorption dans un fond uniforme → L = 1
  (avec ou sans Fresnel, σs variant avec λ, verre dispersif ; frontière lisse) ;
  en mode polarisé : S₀ = 1 et tout analyseur ½ ;
- lame d'indice 1 sur un émetteur plan : transmission directe e^{−τ/μ} (aucune diffusion
  admise) et diffusion simple exacte (une diffusion au plus), quadrature de tests/refs.py ;
- milieu semi-infini isotrope : A(μ) = 1 − √(1 − ϖ) H(μ) (Chandrasekhar 1950) ;
- σa, σs très chromatiques : moyenne sur λ de A(ϖ(λ)), et contraste bleu − rouge (poids
  entre les λ d'un même chemin, leçon de la phase 1) ;
- compteurs : max_depth n'arrête pas les diffusions ;
- NEE à travers la frontière rugueuse, depuis l'intérieur : sans biais, et utile.
"""
import math

import numpy as np
import pytest
from conftest import assert_close, chi2_z
from refs import (expected_histogram, ref_hg, semi_infinite_albedo, slab_transmitted_radiance,
                  sphere_histogram)

from pathtracer import (GLASSES, Dielectric, Light, Medium, Polarizer, Renderer, Scene, Sphere,
                        Tabulated, box, icosphere, quad)
from pathtracer import polarization as P
from pathtracer.materials import FLAG_MEDIUM

G_VALUES = (-0.6, 0.0, 0.3, 0.84)


def probe(scene, o, d, n=200_000, seed=1, **kw):
    r = Renderer(scene, max_depth=kw.pop("max_depth", 64), polarized=kw.pop("polarized", False),
                 analyzer=kw.pop("analyzer", None))
    up = (0.0, 0.0, 1.0) if abs(np.asarray(d, float)[1]) > 0.99 * np.linalg.norm(d) else (0.0, 1.0, 0.0)
    return r.probe(o, d, n, seed=seed, up=up, **kw)


def ramp(a, b):
    """Spectre linéaire de a (380 nm) à b (780 nm)."""
    return Tabulated(np.array([380.0, 780.0]), np.array([a, b]))


# ---------------------------------------------------------------------------
# Henyey-Greenstein
# ---------------------------------------------------------------------------
def test_flag_matches_kernel(kmod):
    assert int(kmod.t_flag_medium()) == FLAG_MEDIUM


@pytest.mark.parametrize("g", G_VALUES)
def test_hg_eval_is_published_form_and_normalized(kmod, g):
    c = np.linspace(-1, 1, 2001)
    got = kmod.t_hg_eval(c.astype(np.float32), np.full_like(c, g, np.float32), _result="numpy").astype(float)
    np.testing.assert_allclose(got, ref_hg(c, g), rtol=2e-5)
    x, w = np.polynomial.legendre.leggauss(400)
    p = kmod.t_hg_eval(x.astype(np.float32), np.full_like(x, g, np.float32), _result="numpy").astype(float)
    assert 2 * math.pi * np.sum(w * p) == pytest.approx(1.0, abs=2e-5)       # ∫ p dω = 1


@pytest.mark.parametrize("g", G_VALUES)
def test_hg_sampling_distribution(kmod, g):
    n = 300_000
    u = np.random.default_rng(3).random((n, 2)).astype(np.float32)
    d = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (n, 1))
    wi = kmod.t_hg_sample(d, np.full(n, g, np.float32), np.ascontiguousarray(u[:, 0]),
                          np.ascontiguousarray(u[:, 1]), _result="numpy").astype(float)
    np.testing.assert_allclose(np.linalg.norm(wi, axis=1), 1.0, atol=1e-5)
    c = wi[:, 2]
    assert_close(c.mean(), c.std() / math.sqrt(n), g, tol=1e-4)               # ⟨cos θ⟩ = g
    obs = sphere_histogram(wi)
    exp = expected_histogram(lambda w: ref_hg(w[..., 2], g), n)
    assert abs(chi2_z(obs.ravel(), exp.ravel())) < 4.0


def test_hg_sampling_follows_propagation_direction(kmod):
    """Axe = direction incidente quelconque (pas seulement +z) ; g > 0 : vers l'avant."""
    n = 100_000
    rng = np.random.default_rng(5)
    d = rng.normal(size=(n, 3))
    d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
    u = rng.random((n, 2)).astype(np.float32)
    wi = kmod.t_hg_sample(d, np.full(n, 0.7, np.float32), np.ascontiguousarray(u[:, 0]),
                          np.ascontiguousarray(u[:, 1]), _result="numpy").astype(float)
    c = np.sum(wi * d, axis=1)
    assert_close(c.mean(), c.std() / math.sqrt(n), 0.7, tol=1e-4)


# ---------------------------------------------------------------------------
# Fours blancs
# ---------------------------------------------------------------------------
FURNACE = {
    "n=1, g=0,7": (lambda: Sphere((0, 0, 0), 1.0), lambda: Dielectric(1.0, medium=Medium(0.0, 2.0, 0.7))),
    "n=1,5, g=−0,4": (lambda: Sphere((0, 0, 0), 1.0), lambda: Dielectric(1.5, medium=Medium(0.0, 2.0, -0.4))),
    "icosphère n=1,4, σs chromatique": (lambda: icosphere((0, 0, 0), 1.0, 3),
                                        lambda: Dielectric(1.4, medium=Medium(0.0, ramp(6.0, 0.5), 0.84))),
    "N-SF11 dispersif": (lambda: Sphere((0, 0, 0), 1.0),
                         lambda: Dielectric(GLASSES["N-SF11"], medium=Medium(0.0, ramp(0.3, 3.0), 0.5))),
}
# Pas de frontière rugueuse ici : le GGX à diffusion simple perd de l'énergie à chaque
# contact (phase 1 : albédo d'une interface rugueuse < 1, vérifié par quadrature), et la
# lumière touche la frontière de nombreuses fois (0,73 au lieu de 1 avec α = 0,3) ; la
# frontière rugueuse est vérifiée contre Mitsuba 3 (test_mitsuba_ref.py).


@pytest.mark.parametrize("case", list(FURNACE))
def test_furnace_scattering_medium(case):
    shape, mat = FURNACE[case]
    s = Scene(background=1.0).add(shape(), mat())
    p = probe(s, (0.3, 0.2, -3), (0, 0, 1), n=200_000)
    m, se = p.mean()
    assert_close(m, se, 1.0, tol=2e-4)
    if "dispersif" not in case:         # héros seul après la réfraction dispersive : 4 f0/p0, non borné
        assert np.abs(p.L).max() < 50.0                   # MIS spectrale : poids bornés


def test_furnace_medium_then_dispersive_glass():
    """Milieu chromatique (r_k ≠ 1 après la marche) PUIS verre N-SF11 : l'abandon des λ
    secondaires à la réfraction dispersive doit tenir compte de la MIS du milieu (4 β₀/r₀)."""
    s = Scene(background=1.0)
    s.add(Sphere((-1.05, 0, 0), 1.0), Dielectric(1.0, medium=Medium(0.0, ramp(0.3, 6.0), 0.6)))
    s.add(Sphere((1.05, 0, 0), 1.0), Dielectric(GLASSES["N-SF11"]))
    p = probe(s, (-4.0, 0.3, 0.0), (1, 0, 0), n=300_000)
    m, se = p.mean()
    assert_close(m, se, 1.0, tol=2e-4)


@pytest.mark.parametrize("analyzer", [P.NO_FILTER, P.linear(30.0), P.circular(1)])
def test_polarized_furnace_scattering_medium(analyzer):
    """Lumière naturelle à l'équilibre : S₀ = 1, et ½ derrière tout analyseur idéal (les
    frontières de Fresnel polarisent, les diffusions dépolarisent)."""
    s = Scene(background=1.0).add(Sphere((0, 0, 0), 1.0), Dielectric(1.5, medium=Medium(0.0, 1.0, 0.5)))
    p = probe(s, (0.6, 0.0, -3), (0, 0, 1), n=200_000, polarized=True, analyzer=analyzer)
    m, se = p.mean()
    exact = 1.0 if analyzer is P.NO_FILTER else 0.5
    assert_close(m, se, exact, tol=2e-4)


# ---------------------------------------------------------------------------
# Lame mince : transmission directe et diffusion simple, exactes
# ---------------------------------------------------------------------------
def slab_on_emitter(medium, half=400.0):
    """Lame d'indice 1, d'épaisseur 1 (−1 ≤ y ≤ 0), posée sur un émetteur plan de radiance 1
    tourné vers le haut ; fond noir."""
    s = Scene(background=0.0)
    s.add(box((-half, -1.0, -half), (half, 0.0, half)), Dielectric(1.0, medium=medium))
    s.add(quad((-half, -1.001, -half), (0, 0, 2 * half), (2 * half, 0, 0)), Light(1.0))   # normale +y
    return s


@pytest.mark.parametrize("sigma_t,albedo,g,mu", [(0.5, 0.9, 0.0, 1.0), (0.5, 0.9, 0.7, 0.5),
                                                 (2.0, 0.95, 0.7, 1.0), (2.0, 0.95, -0.3, 0.5)])
@pytest.mark.parametrize("order", [0, 1])
def test_slab_direct_and_single_scattering_exact(sigma_t, albedo, g, mu, order):
    """max_volume_events = 0 : seuls les chemins non diffusés comptent ; = 1 : diffusion
    simple. Vérifie aussi que le plafond porte sur les diffusions seules."""
    ss = sigma_t * albedo
    s = slab_on_emitter(Medium(sigma_t - ss, ss, g))
    d = np.array([math.sqrt(1 - mu * mu), -mu, 0.0])
    p = probe(s, -2 * d, d, n=200_000, max_volume_events=order, max_depth=4)
    m, se = p.mean()
    assert_close(m, se, slab_transmitted_radiance(sigma_t, ss, g, mu, order), tol=2e-5)


@pytest.mark.parametrize("theta,exact", [(90.0, "croisé"), (0.0, "parallèle")])
def test_scattering_depolarizes_polarized_light(theta, exact):
    """Choix du moteur (README, phase 4) : chaque diffusion dépolarise. Polariseur (axe x)
    entre la lame d'indice 1 et l'émetteur, une diffusion au plus, visée verticale :
    analyseur croisé → seule la lumière diffusée passe, ½ · ½ · L₁ ; parallèle → ½ L₀ + ¼ L₁
    (L₀ direct, L₁ diffusion simple d'un émetteur non polarisé de radiance 1)."""
    st, ss, g = 0.8, 0.7, 0.5
    s = slab_on_emitter(Medium(st - ss, ss, g))
    s.add(quad((-400, -1.0005, -400), (0, 0, 800), (800, 0, 0)), Polarizer((1.0, 0.0, 0.0)))
    L0 = slab_transmitted_radiance(st, ss, g, 1.0, 0)
    L1 = slab_transmitted_radiance(st, ss, g, 1.0, 1) - L0
    ref = 0.25 * L1 if exact == "croisé" else 0.5 * L0 + 0.25 * L1
    p = probe(s, (0, 2.0, 0), (0, -1.0, 0), n=300_000, polarized=True, analyzer=P.linear(theta),
              max_volume_events=1, max_depth=6)
    m, se = p.mean()
    assert_close(m, se, ref, tol=2e-5)


# ---------------------------------------------------------------------------
# Milieu semi-infini (Chandrasekhar) et pondération entre les λ
# ---------------------------------------------------------------------------
def thick_slab(medium, thickness=80.0, half=400.0):
    """Lame très épaisse et très large d'indice 1, face supérieure y = 0, ciel uniforme."""
    return Scene(background=1.0).add(box((-half, -thickness, -half), (half, 0.0, half)),
                                     Dielectric(1.0, medium=medium))


@pytest.mark.parametrize("omega,mu0", [(0.5, 1.0), (0.9, 0.5), (0.99, 1.0), (0.99, 0.3)])
def test_semi_infinite_albedo_matches_chandrasekhar(omega, mu0):
    d = np.array([math.sqrt(1 - mu0 ** 2), -mu0, 0.0])
    p = probe(thick_slab(Medium(1 - omega, omega, 0.0)), -2 * d, d, n=200_000)
    m, se = p.mean()
    assert_close(m, se, semi_infinite_albedo(omega, mu0), tol=5e-4)


def test_chromatic_medium_mean_and_blue_red_contrast():
    """σa (0,3 → 0,06) et σs (0,2 → 6) en sens contraires : ϖ de 0,4 à 0,99. Avec 4 λ par
    chemin (distance tirée au héros, MIS spectrale), la moyenne sur λ vaut ∫ A(ϖ(λ)) dλ / 400
    et le contraste C = ∫ w(λ) A dλ / 400 (w = +1 sous 480 nm, −1 au-dessus de 640 nm) aussi :
    C ne dépend que du poids relatif des λ d'un même chemin."""
    sa, ss = ramp(0.3, 0.06), ramp(0.2, 6.0)
    lam = np.linspace(380, 780, 161)
    om = ss.bake()[::25] / (ss.bake()[::25] + sa.bake()[::25])
    ref = np.array([semi_infinite_albedo(o, 1.0) for o in om])
    w = np.where(lam < 480, 1.0, np.where(lam > 640, -1.0, 0.0))
    s = thick_slab(Medium(sa, ss, 0.0))
    p = probe(s, (0, 2.0, 0), (0, -1.0, 0), n=600_000, seed=3)
    m, se = p.mean()
    assert_close(m, se, np.trapezoid(ref, lam) / 400, tol=5e-4)
    per_path = 0.25 * np.sum(np.where(p.lam < 480, 1.0, np.where(p.lam > 640, -1.0, 0.0)) * p.L, axis=1)
    c_ref = np.trapezoid(w * ref, lam) / 400
    assert_close(per_path.mean(), per_path.std() / math.sqrt(len(per_path)), c_ref, tol=5e-4)
    for l0 in (450.0, 650.0):                                  # sondes à λ fixée
        q = probe(s, (0, 2.0, 0), (0, -1.0, 0), n=100_000, wavelength=l0)
        m, se = q.mean()
        assert_close(m, se, np.interp(l0, lam, ref), tol=5e-4)


# ---------------------------------------------------------------------------
# Compteurs et NEE
# ---------------------------------------------------------------------------
def test_volume_events_not_counted_in_max_depth():
    """max_depth = 3 : entrée, sortie (2 sommets de surface) ; les dizaines de diffusions ne
    comptent pas → four blanc toujours à 1. Le plafond de diffusions, lui, coupe."""
    s = Scene(background=1.0).add(Sphere((0, 0, 0), 1.0), Dielectric(1.0, medium=Medium(0.0, 10.0, 0.0)))
    p = probe(s, (0, 0, -3), (0, 0, 1), n=100_000, max_depth=3)
    m, se = p.mean()
    assert_close(m, se, 1.0, tol=2e-4)
    p = probe(s, (0, 0, -3), (0, 0, 1), n=100_000, max_depth=3, max_volume_events=0)
    assert p.mean()[0] == pytest.approx(math.exp(-20.0), abs=1e-6)        # non diffusé : e^{−σ·2r}


def test_nee_through_rough_boundary_from_inside_is_unbiased_and_useful():
    """Lame de PLA rugueuse (α = 0,3), petite source derrière : avec NEE (aux contacts de la
    face arrière, côté air) = sans NEE, et variance réduite."""
    s = Scene(background=0.0)
    s.add(box((-20, -1.5, -20), (20, 0.0, 20)), Dielectric(1.46, roughness=0.3, medium=Medium(0.1, 3.75, 0.0)))
    s.add(Sphere((0, -4.0, 0), 0.4), Light(20.0))
    out = {}
    for nee in (True, False):
        r = Renderer(s, max_depth=32, use_nee=nee)
        x = r.probe((0, 3.0, 0), (0, -1.0, 0), 400_000, seed=11, up=(0, 0, 1)).per_path()
        out[nee] = (x.mean(), x.std(ddof=1) / math.sqrt(len(x)), x.var())
    (m1, s1, v1), (m0, s0, v0) = out[True], out[False]
    assert abs(m1 - m0) <= 4 * math.hypot(s1, s0)
    assert v0 / v1 > 1.5
