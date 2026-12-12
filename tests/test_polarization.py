"""Polarisation (phase 2) : solutions exactes et référence numpy indépendante (refs_polar :
vecteur de Stokes propagé depuis la source avec des matrices complètes, alors que le noyau
remonte un covecteur depuis la caméra)."""
import math

import numpy as np
import pytest

from conftest import assert_close
from pathtracer import (GLASSES, Conductor, Dielectric, Lambertian, Light, Mesh, Mirror, Polarizer,
                        Renderer, Scene, Sphere, icosphere, quad)
from pathtracer import polarization as P
from pathtracer.materials import metal_nk
from pathtracer.scenes import cornell_box
from refs_polar import (Chain, mueller_reflection, mueller_transmission, reflect_dir, reflection_shape_vec,
                        refract_dir, rotate_stokes_basis, shape, stokes_angle_vec, tir_retardance, unit)

F32 = np.float32
ANGLES = np.radians([0.0, 30.0, 75.0, 120.0, 155.0])


def plate(center, normal, size=1.0):
    """Carré de côté `size` centré en `center`, de normale `normal` (= u × v)."""
    n = unit(normal)
    u = unit(np.cross(n, [0.3, 0.7, 0.2]))
    v = np.cross(n, u)
    c = np.asarray(center, dtype=float)
    return quad(c - 0.5 * size * (u + v), size * u, size * v)


def stokes_probe(r, o, d, n, up=(0.0, 1.0, 0.0), seed=1, wavelength=550.0, **kw):
    """(S moyen, erreur-type) par les 4 analyseurs de STOKES_ANALYZERS, mêmes chemins (graine)."""
    m = {k: r.probe(o, d, n, seed=seed, wavelength=wavelength, analyzer=a, up=up, **kw).per_path()
         for k, a in P.STOKES_ANALYZERS.items()}
    S = P.stokes_from(m)
    return np.array([s.mean() for s in S]), np.array([s.std(ddof=1) / math.sqrt(n) for s in S])


# ---------------------------------------------------------------------------
# Matrices de Mueller du noyau contre les formules complexes (float64)
# ---------------------------------------------------------------------------
def test_mueller_dielectric_matches_complex_fresnel(kmod):
    """Réflexion (réflexion totale et ses phases comprises) et transmission : (m00, a, c, sn)
    du noyau = matrices de Mitsuba (mueller.h) recalculées en complexes float64."""
    c = np.linspace(0.02, 1.0, 120)
    for eta in (1 / 1.5, 1 / 1.33, 1 / 2.4, 1.5, 1.33, 2.0):       # n_i / n_t (noyau)
        out = kmod.t_mueller_reflection(c.astype(F32), F32(eta) * np.ones_like(c, F32), _result="numpy")
        ref = np.array([shape(mueller_reflection(ci, 1 / eta)) for ci in c])
        assert np.abs(out - ref).max() < 3e-5, eta
        tir = eta * eta * (1 - c * c) >= 1
        outt = kmod.t_mueller_transmission(c.astype(F32), F32(eta) * np.ones_like(c, F32), _result="numpy")
        reft = np.array([shape(mueller_transmission(ci, 1 / eta)) if not t else [0, 0, 1, 0] for ci, t in zip(c, tir)])
        assert np.abs(outt - reft)[~tir].max() < 3e-5, eta
        if tir.any():                                               # réflexion totale : déphasage seul
            assert np.allclose(out[tir, 0], 1) and np.allclose(out[tir, 1], 0, atol=1e-6)
            assert np.allclose(out[tir, 2] ** 2 + out[tir, 3] ** 2, 1, atol=1e-5)
            assert np.abs(out[tir, 3]).max() > 0.3
    # Brewster : r_p = 0, réflexion totalement polarisée s (a = 1) ; incidence normale : c = −1
    R, a, cc, sn = kmod.t_mueller_reflection(math.cos(math.atan(1.5)), 1 / 1.5, _result="numpy")
    assert a == pytest.approx(1.0, abs=1e-6)
    assert kmod.t_mueller_reflection(1.0, 1 / 1.5, _result="numpy")[2] == pytest.approx(-1.0, abs=1e-6)


@pytest.mark.parametrize("metal", ["Au", "Ag", "Cu", "Al"])
def test_mueller_conductor_matches_complex_fresnel(kmod, metal):
    """Conducteur n + ik (données du paquet) aux λ 400–700 nm : noyau = Fresnel complexe ;
    le déphasage (sn ≠ 0) est bien présent (polarisation elliptique)."""
    n_s, k_s = metal_nk(metal)
    c = np.linspace(0.02, 1.0, 100)
    worst_sn = 0.0
    for lam in (400.0, 500.0, 600.0, 700.0):
        n, k = float(n_s(lam)), float(k_s(lam))
        out = kmod.t_mueller_conductor(c.astype(F32), F32(n) * np.ones_like(c, F32), F32(k) * np.ones_like(c, F32),
                                       _result="numpy").astype(float)
        ref = np.array([shape(mueller_reflection(ci, complex(n, k))) for ci in c])
        assert np.abs(out - ref).max() < 3e-5, (metal, lam)
        worst_sn = max(worst_sn, np.abs(out[:, 3]).max())
    assert worst_sn > 0.2


def test_covector_update_matches_mueller_algebra(kmod):
    """Une interaction appliquée au covecteur (rotation de base puis r·M) = r_x · R(s→x) · M
    écrit avec les matrices de Mitsuba : vérifie sens de rotation et ordre du produit."""
    rng = np.random.default_rng(3)
    for _ in range(40):
        wo = unit(rng.normal(size=3))
        x = unit(np.cross(wo, rng.normal(size=3)))
        s = unit(np.cross(wo, rng.normal(size=3)))
        r = np.array([1.0, *(0.5 * unit(rng.normal(size=3)) * rng.uniform())])
        eta = rng.choice([1.5, 1 / 1.5, complex(0.3, 3.0)])
        M = mueller_reflection(rng.uniform(0.05, 1), eta)
        out = kmod.t_stokes_apply(r.astype(F32), x.astype(F32), wo.astype(F32), s.astype(F32),
                                  shape(M).astype(F32), _result="numpy")
        ref = r @ rotate_stokes_basis(wo, s, x) @ M
        assert np.abs(out - ref).max() < 2e-5


# ---------------------------------------------------------------------------
# Transport : solutions exactes
# ---------------------------------------------------------------------------
def test_malus_law_through_ideal_polarizer():
    """Source → feuille polarisante d'axe α → caméra avec un polariseur à θ :
    I = ½ Le cos²(θ − α) exactement (chemin déterministe)."""
    d = np.array([0.0, 0.0, 1.0])
    xb, yb = np.cross(d, [0, 1, 0]), np.array([0.0, 1.0, 0.0])
    for al in np.radians([0.0, 30.0, 110.0]):
        s = Scene().add(plate((0, 0, 1), -d, 2.0), Polarizer(math.cos(al) * xb + math.sin(al) * yb))
        s.add(Sphere((0, 0, 3), 0.5), Light(2.0))
        r = Renderer(s, polarized=True, max_depth=4)
        for th in ANGLES:
            m = r.probe((0, 0, -2), d, 256, analyzer=P.linear(math.degrees(th)), use_nee=False).per_path()
            assert np.allclose(m, 2.0 * 0.5 * math.cos(th - al) ** 2, atol=2e-6), (al, th)
        # polariseurs croisés : noir ; sans filtre : ½ Le
        assert np.allclose(r.probe((0, 0, -2), d, 64).per_path(), 1.0, atol=1e-6)


def test_tilted_polarizer():
    """Feuille inclinée de 55° sur la visée, axe à 30° dans son plan : champ transmis ⊥ à
    l'axe d'absorption n × axe et à d (Korger 2013, modèle de Mitsuba) ; S = référence
    numpy, qui diffère nettement de la projection de l'axe de transmission sur le plan ⊥ d."""
    d = np.array([0.0, 0.0, 1.0])
    tilt = math.radians(55.0)
    nrm = unit([math.sin(tilt) * math.cos(0.4), math.sin(tilt) * math.sin(0.4), -math.cos(tilt)])
    u = unit(np.cross(nrm, [0.0, 1.0, 0.0]))
    v = np.cross(nrm, u)
    axis = math.cos(math.radians(30.0)) * u + math.sin(math.radians(30.0)) * v
    s = Scene().add(plate((0, 0, 1), nrm, 3.0), Polarizer(axis)).add(Sphere((0, 0, 3), 0.5), Light(1.0))
    r = Renderer(s, polarized=True, max_depth=4)
    o = np.array([0.0, 0.0, -2.0])
    S, _ = stokes_probe(r, o, d, 256, use_nee=False)
    ref = Chain(np.array([0.0, 0.0, 3.0])).polarizer(np.array([0.0, 0.0, 1.0]), axis, nrm).stokes(o, (0, 1, 0))
    naive = Chain(np.array([0.0, 0.0, 3.0])).polarizer(np.array([0.0, 0.0, 1.0]), axis).stokes(o, (0, 1, 0))
    assert np.abs(S - ref).max() < 2e-6, (S, ref)
    assert np.abs(ref - naive).max() > 0.05


@pytest.mark.parametrize("theta_deg", [30.0, "brewster", 70.0])
def test_dielectric_reflection_polarization(theta_deg):
    """Reflet d'une source sur un plan de verre N-BK7 (λ = 550 nm), plan d'incidence tourné
    de 25° autour de la visée : S = référence numpy ; taux de polarisation
    |Rs − Rp| / (Rs + Rp) ; à l'angle de Brewster, polariseur ⊥ s : intensité nulle."""
    n = float(GLASSES["N-BK7"](550.0))
    th = math.atan(n) if theta_deg == "brewster" else math.radians(theta_deg)
    d0 = np.array([0.0, 0.0, 1.0])
    psi = math.radians(25.0)
    e = np.array([math.cos(psi), math.sin(psi), 0.0])
    nrm = -math.cos(th) * d0 + math.sin(th) * e
    d1 = reflect_dir(d0, nrm)
    s = Scene().add(plate((0, 0, 0), nrm, 4.0), Dielectric(GLASSES["N-BK7"]))
    s.add(Sphere(3 * d1, 0.5), Light(1.0))
    r = Renderer(s, polarized=True, max_depth=4)
    o, up = -3 * d0, np.array([0.0, 1.0, 0.0])
    S, se = stokes_probe(r, o, d0, 400_000, up=up, use_nee=False)
    ref = Chain(6 * d1).reflect(np.zeros(3), nrm, n).stokes(o, up)
    for i in range(4):
        assert_close(S[i], se[i], ref[i], tol=1e-6)
    rs, rp = abs(mueller_reflection(math.cos(th), n)[0, 1]), mueller_reflection(math.cos(th), n)[0, 0]
    dop = rs / rp                                     # |Rs − Rp| / (Rs + Rp)
    assert P.degree_of_polarization(*S) == pytest.approx(dop, abs=6 * se[0] / S[0] + 1e-4)
    if theta_deg == "brewster":
        sax = np.cross(nrm, -d0)                      # axe s dans la base de la caméra
        x = np.cross(d0, up)
        phi = math.degrees(math.atan2(np.dot(sax, up), np.dot(sax, x)))
        m = r.probe(o, d0, 20_000, wavelength=550.0, analyzer=P.linear(phi + 90.0), use_nee=False).per_path()
        assert np.abs(m).max() < 1e-6 * ref[0] * 20


def rhomb(n_rel=1.51):
    """Losange de Fresnel : parallélépipède dont les grandes faces (y = 0, y = 1) donnent deux
    réflexions totales à l'angle θ où chacune déphase de 45° (θ ≈ 54,6° pour n = 1,51)."""
    lo, hi = math.radians(52.0), math.radians(70.0)
    for _ in range(60):                                # bissection de |δ(θ)| = π/4
        mid = 0.5 * (lo + hi)
        if abs(tir_retardance(math.cos(mid), 1 / n_rel)) > math.pi / 4:
            lo = mid
        else:
            hi = mid
    th = 0.5 * (lo + hi)
    h, L, cot = 1.0, 2.0 * math.tan(th), 1 / math.tan(th)
    xy = [(0, 0), (L, 0), (L + h * cot, h), (h * cot, h)]
    p = np.array([(x, y, z) for z in (-0.5, 0.5) for (x, y) in xy])
    f = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
         [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]]
    mesh = Mesh(p, np.array(f)).orient_outward(p.mean(axis=0))
    return mesh, th, L, cot


def test_fresnel_rhomb_gives_circular_polarization():
    """Lumière polarisée à 45° du plan d'incidence → deux réflexions totales (λ/4 au total) :
    sortie circulaire (|S3| = S0, S1 = S2 = 0), S0 = ½ Le T² (deux faces en incidence
    normale) ; sens de rotation = référence numpy."""
    n = 1.51
    mesh, th, L, cot = rhomb(n)
    v1 = np.array([math.sin(th), -math.cos(th), 0.0])
    t = np.array([math.cos(th), math.sin(th), 0.0])
    p_in, p_out = np.array([0.5 * cot, 0.5, 0.0]), np.array([L + 0.5 * cot, 0.5, 0.0])
    axis = unit(np.array([0, 0, 1.0]) + t)            # 45° entre s (= z) et p
    s = Scene().add(mesh, Dielectric(n)).add(plate(p_out + 1.0 * v1, v1, 0.6), Polarizer(axis))
    s.add(Sphere(p_out + 3.0 * v1, 0.3), Light(1.0))
    r = Renderer(s, polarized=True, max_depth=8)
    o, up = p_in - 2.0 * v1, np.array([0.0, 0.0, 1.0])
    S, se = stokes_probe(r, o, v1, 400_000, up=up, use_nee=False)
    x1 = 0.5 * cot + 0.5 * math.tan(th)
    p1, p2 = np.array([x1, 0.0, 0.0]), np.array([x1 + math.tan(th), 1.0, 0.0])
    ref = (Chain(p_out + 3.0 * v1).polarizer(p_out + 1.0 * v1, axis).transmit(p_out, v1, n)
           .reflect(p2, (0, 1, 0), 1 / n).reflect(p1, (0, 1, 0), 1 / n).transmit(p_in, v1, 1 / n).stokes(o, up))
    T = 1 - ((n - 1) / (n + 1)) ** 2
    assert ref[0] == pytest.approx(0.5 * T * T) and abs(ref[3]) == pytest.approx(ref[0], rel=1e-9)
    for i in range(4):
        assert_close(S[i], se[i], ref[i], tol=1e-6)
    assert abs(S[3]) > 0.97 * S[0]


def test_two_metal_reflections_give_elliptical_light():
    """Source → polariseur → aluminium (50°) → or (65°, plan d'incidence tourné de 40°) →
    caméra : chemin déterministe, les 4 composantes de Stokes = référence numpy à 2·10⁻⁵
    (S3 ≠ 0 : déphasage des conducteurs et rotations de repère)."""
    lam = 600.0
    au, al = (complex(float(a(lam)), float(b(lam))) for a, b in (metal_nk("Au"), metal_nk("Al")))
    d0 = np.array([0.0, 0.0, 1.0])
    nA = -math.cos(math.radians(50)) * d0 + math.sin(math.radians(50)) * np.array([1.0, 0, 0])
    d1 = reflect_dir(d0, nA)
    u = unit(np.cross(d1, [0, 1, 0]))
    e2 = math.cos(math.radians(40)) * np.array([0, 1.0, 0]) + math.sin(math.radians(40)) * u
    p2 = 2 * d1
    nB = -math.cos(math.radians(65)) * d1 + math.sin(math.radians(65)) * e2
    d2 = reflect_dir(d1, nB)
    axis = unit([1.0, 2.0, 0.5])
    s = Scene().add(plate((0, 0, 0), nA, 0.8), Conductor(n=al.real, k=al.imag))
    s.add(plate(p2, nB, 0.8), Conductor(n=au.real, k=au.imag))
    s.add(plate(p2 + 2 * d2, d2, 0.6), Polarizer(axis)).add(Sphere(p2 + 4 * d2, 0.4), Light(1.0))
    r = Renderer(s, polarized=True, max_depth=6)
    o, up = -3 * d0, np.array([0.0, 1.0, 0.0])
    S, _ = stokes_probe(r, o, d0, 256, up=up, wavelength=lam, use_nee=False)
    ref = (Chain(p2 + 4 * d2).polarizer(p2 + 2 * d2, axis).reflect(p2, nB, au)
           .reflect(np.zeros(3), nA, al).stokes(o, up))
    assert abs(ref[3]) > 0.05 * ref[0]
    assert np.abs(S - ref).max() < 2e-5 * ref[0] + 1e-7, (S, ref)
    # données spectrales : même résultat avec Conductor("Au") à λ fixée
    s2 = Scene().add(plate((0, 0, 0), nA, 0.8), Conductor("Al")).add(plate(p2, nB, 0.8), Conductor("Au"))
    s2.add(plate(p2 + 2 * d2, d2, 0.6), Polarizer(axis)).add(Sphere(p2 + 4 * d2, 0.4), Light(1.0))
    S2, _ = stokes_probe(Renderer(s2, polarized=True, max_depth=6), o, d0, 64, up=up, wavelength=lam, use_nee=False)
    assert np.abs(S2 - ref).max() < 2e-4 * ref[0]


def test_oblique_glass_plate_transmission():
    """Lame de verre inclinée à 60° entre un polariseur et la caméra (deux transmissions
    obliques : « pile de glaces ») : S = référence numpy."""
    n, t = 1.5, 0.2
    d0 = np.array([0.0, 0.0, 1.0])
    nS = -math.cos(math.radians(60)) * d0 + math.sin(math.radians(60)) * np.array([1.0, 0, 0])
    d_in = refract_dir(d0, nS, n)
    p2 = -t / np.dot(d_in, nS) * d_in
    glass = Dielectric(n)
    s = Scene().add(plate((0, 0, 0), nS, 1.5), glass).add(plate(-t * nS, -nS, 1.5), glass)
    axis = unit([0.4, 1.0, 0.0])
    s.add(plate(p2 + d0, d0, 0.4), Polarizer(axis)).add(Sphere(p2 + 3 * d0, 0.05), Light(1.0))
    r = Renderer(s, polarized=True, max_depth=8)
    o, up = -3 * d0, np.array([0.0, 1.0, 0.0])
    S, se = stokes_probe(r, o, d0, 400_000, up=up, use_nee=False)
    ref = (Chain(p2 + 3 * d0).polarizer(p2 + d0, axis).transmit(p2, nS, n).transmit(np.zeros(3), nS, 1 / n)
           .stokes(o, up))
    for i in range(4):
        assert_close(S[i], se[i], ref[i], tol=1e-6)


def test_lambert_depolarizes():
    """Panneau émissif → feuille polarisante → plan diffus → caméra : la lumière diffusée
    n'est plus polarisée (polariseurs à 0° et 90° : même mesure, = S0 / 2)."""
    s = Scene()
    s.add(quad((-20, 0, -20), (0, 0, 40), (40, 0, 0)), Lambertian(0.8))            # sol, normale +y
    s.add(quad((-20, 1, -20), (40, 0, 0), (0, 0, 40)), Polarizer((1.0, 0.0, 0.0)))  # feuille y = 1
    s.add(quad((-20, 2, -20), (40, 0, 0), (0, 0, 40)), Light(1.0))                  # normale −y
    r = Renderer(s, polarized=True, max_depth=3)
    o, d = (0, 0.5, -1), unit([0, -0.5, 1])
    m = {k: r.probe(o, d, 400_000, seed=2, analyzer=a).per_path()
         for k, a in (("S0", P.NO_FILTER), ("H", P.linear(0)), ("V", P.linear(90)))}
    diff = m["H"] - m["V"]
    assert_close(diff.mean(), diff.std(ddof=1) / math.sqrt(len(diff)), 0.0)
    half = m["H"] - 0.5 * m["S0"]
    assert_close(half.mean(), half.std(ddof=1) / math.sqrt(len(half)), 0.0)
    assert m["S0"].mean() > 0.05


@pytest.mark.parametrize("shape_", ["sphere", "icosphere"])
def test_polarized_furnace_glass(shape_):
    """Four blanc non polarisé, verre N-SF11 (réflexions internes, dispersion) : à l'équilibre
    la lumière reste non polarisée ; S0 = 1 et tout analyseur mesure ½. (Icosphère : mêmes
    directions que test_furnace ; en visée rasante, la lumière piégée par réflexion totale
    entre facettes dépasse 64 rebonds, dans les deux modes : 0,909 mesuré, 0,997 à 256.)"""
    if shape_ == "sphere":
        geo, dirs = Sphere((0, 0, 0), 1), [(0, 0, 1), (0.12, 0.05, 1), (0.19, 0.0, 1)]
    else:
        geo, dirs = icosphere((0, 0, 0), 1.0, 2), [(0, 0, 1), (0.1, 0.07, 1)]
    s = Scene(background=1.0).add(geo, Dielectric(GLASSES["N-SF11"]))
    r = Renderer(s, polarized=True, max_depth=64)
    for d in dirs:
        for a, exact in ((P.NO_FILTER, 1.0), (P.linear(20.0), 0.5), (P.linear(65.0), 0.5), (P.circular(1), 0.5)):
            assert_close(*r.probe((0, 0, -5), d, 200_000, seed=1, analyzer=a).mean(), exact, tol=2e-5)


def test_conductor_furnace_unpolarized_reflectance():
    """Sphère d'or dans un four blanc : une seule réflexion, L = R(θ) non polarisé de Fresnel
    complexe (mode non polarisé et S0 du mode polarisé)."""
    lam = 550.0
    n, k = (float(f(lam)) for f in metal_nk("Au"))
    s = Scene(background=1.0).add(Sphere((0, 0, 0), 1), Conductor("Au"))
    for pol in (False, True):
        r = Renderer(s, polarized=pol, max_depth=4)
        for b in (0.0, 0.5, 0.9):                     # paramètre d'impact : cos θ = √(1 − b²)
            m = r.probe((b, 0, -5), (0, 0, 1), 64, wavelength=lam).per_path()
            R = mueller_reflection(math.sqrt(1 - b * b), complex(n, k))[0, 0]
            assert np.allclose(m, R, rtol=3e-5), (pol, b)


def rough_reflection_stokes(cos_o, alpha, eta, height=5.0, half=200.0, nu=600, nphi=180):
    """Stokes (base de la caméra, haut = +y) du reflet d'un panneau émissif (Le = 1, plan
    y = height, demi-côté `half`) sur un plan rugueux y = 0 (GGX), visé depuis wo = (so, co, 0).
    Quadrature : ∫ D G1(wo) G1(wi) / (4 cos_o) · R_cam(s_h) M_F(wo·h) (1, 0, 0, 0) dω_i, Fresnel
    dans le plan de la microfacette h (axe s_h = h × (−wi), comme roughconductor.cpp de Mitsuba),
    grille polaire centrée sur la direction spéculaire (ψ = π u²)."""
    from refs import ref_D, ref_G1
    so = math.sqrt(1 - cos_o * cos_o)
    wo = np.array([so, cos_o, 0.0])
    c = np.array([-so, cos_o, 0.0])
    u = (np.arange(nu) + 0.5) / nu
    psi, dpsi = np.pi * u * u, 2 * np.pi * u / nu
    phi = (np.arange(nphi) + 0.5) / nphi * 2 * np.pi
    Pg, PH = np.meshgrid(psi, phi, indexing="ij")
    W = (np.sin(Pg) * dpsi[:, None]) * (2 * np.pi / nphi)
    t = unit(np.cross(c, [0.0, 0.0, 1.0]))
    b = np.cross(c, t)
    wi = (np.cos(Pg)[..., None] * c + (np.sin(Pg) * np.cos(PH))[..., None] * t
          + (np.sin(Pg) * np.sin(PH))[..., None] * b).reshape(-1, 3)
    W = W.reshape(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lit = (wi[:, 1] > 0) & (np.abs(wi[:, 0]) * height < half * wi[:, 1]) & (np.abs(wi[:, 2]) * height < half * wi[:, 1])
    wi, W = wi[lit], W[lit]
    h = wi + wo
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    fcos = ref_D(h[:, 1], alpha) * ref_G1(cos_o, alpha) * ref_G1(wi[:, 1], alpha) / (4 * cos_o)
    x_cam = unit(np.cross(-wo, [0.0, 1.0, 0.0]))
    m00, a, _, _ = reflection_shape_vec(h @ wo, eta)
    s_h = np.cross(h, -wi)
    s_h /= np.linalg.norm(s_h, axis=1, keepdims=True)
    th = stokes_angle_vec(wo, s_h, np.broadcast_to(x_cam, s_h.shape))
    # rotator(θ) @ (1, a, 0, 0) = (1, a cos 2θ, −a sin 2θ, 0)
    w = fcos * W * m00
    return np.array([w.sum(), np.sum(w * a * np.cos(2 * th)), -np.sum(w * a * np.sin(2 * th)), 0.0])


@pytest.mark.parametrize("material", ["dielectric", "gold"])
def test_rough_interface_polarization_matches_quadrature(material):
    """Plan rugueux (α = 0,3) sous un grand panneau émissif non polarisé : S0, S1, S2 du reflet
    = quadrature indépendante (Fresnel dans le repère de chaque microfacette ; pris dans le
    plan d'incidence macroscopique, S1 change). NEE + MIS, 4 analyseurs, mêmes chemins."""
    alpha, lam = 0.3, 600.0
    if material == "dielectric":
        mat, eta = Dielectric(1.5, roughness=alpha), 1.5
    else:
        n, k = (float(f(lam)) for f in metal_nk("Au"))
        mat, eta = Conductor(n=n, k=k, roughness=alpha), complex(n, k)
    s = Scene().add(quad((-50, 0, -50), (0, 0, 100), (100, 0, 0)), mat)        # normale +y
    s.add(quad((-200, 5, -200), (400, 0, 0), (0, 0, 400)), Light(1.0))         # émet vers −y
    r = Renderer(s, polarized=True, max_depth=1)
    for cos_o in (0.6, 0.25):
        wo = np.array([math.sqrt(1 - cos_o * cos_o), cos_o, 0.0])
        S, se = stokes_probe(r, 3 * wo, -wo, 300_000, up=(0, 1, 0), wavelength=lam, seed=6)
        ref = rough_reflection_stokes(cos_o, alpha, eta)
        assert abs(ref[1]) > 0.02 * ref[0]
        for i in range(3):
            assert abs(S[i] - ref[i]) <= 4 * se[i] + 2e-3 * ref[0], (material, cos_o, i, S, ref, se)


def _cornell_without_glass():
    s, cam = cornell_box()
    s.objects = [(g, m) for g, m in s.objects if not isinstance(m, Dielectric)]
    return s, cam


def test_unpolarized_equals_S0_without_polarizing_interactions():
    """Lambert et miroirs idéaux ne créent pas de polarisation à partir de lumière naturelle :
    S0 du mode polarisé = mode non polarisé, image identique à l'arrondi près (mêmes chemins)."""
    s, cam = _cornell_without_glass()
    img = []
    for pol in (False, True):
        r = Renderer(s, cam, 48, 36, seed=5, polarized=pol)
        r.render(16)
        img.append(r.xyz())
    assert np.allclose(img[0], img[1], rtol=1e-5, atol=1e-7)


def test_crossed_filters_sum_to_S0_in_cornell():
    """Cornell (boule de verre : plusieurs interactions polarisantes) : I(θ) + I(θ + 90°)
    = S0 pour chaque chemin apparié (estimation à 4σ)."""
    s, _ = cornell_box()
    r = Renderer(s, polarized=True, max_depth=8)
    o, d = (0, 1, -3.9), unit([-0.42, 0.40 - 1.0, 3.75])          # vers la boule de verre
    m0 = r.probe(o, d, 300_000, seed=4).per_path()
    for th in (10.0, 70.0):
        a = r.probe(o, d, 300_000, seed=4, analyzer=P.linear(th)).per_path()
        b = r.probe(o, d, 300_000, seed=4, analyzer=P.linear(th + 90.0)).per_path()
        x = a + b - m0
        assert_close(x.mean(), x.std(ddof=1) / math.sqrt(len(x)), 0.0)
