"""Couches minces (itération 3, étape 3).

Références indépendantes du noyau (tests/refs_films.py) : somme d'Airy en complexe numpy
float64, et matrice caractéristique d'une couche (forme d'Abeles) pour |r_s|², |r_p|².
Limites exactes : d = 0 et n1 = n2 (interface nue), n1 = n0, quart d'onde, demi-onde,
réflexion totale, réciprocité ; film métallique épais = conducteur nu (fixe le signe de la
phase, donc de sn en mode polarisé).
"""
import math

import numpy as np
import pytest

from refs_films import airy, airy_R, shape, tmm_rs_rp

F32 = np.float32


def k_film(kmod, cos0, n0, n1, n2, d, lam, k1=0.0, k2=0.0, transmission=False):
    cos0, n0, n1, n2, d, lam, k1, k2 = np.broadcast_arrays(*(np.asarray(v, float) for v in (cos0, n0, n1, n2, d, lam, k1, k2)))
    g = np.stack([cos0, n0, d, lam], -1).astype(F32).reshape(-1, 4)
    nn = np.stack([n1, k1, n2, k2], -1).astype(F32).reshape(-1, 4)
    f = kmod.t_film_transmission if transmission else kmod.t_film_reflection
    return f(g, nn, _result="numpy").astype(float).reshape(cos0.shape + (4,))


def random_cases(rng, n):
    """Films de 0 à 3 µm, incidence depuis l'air ou depuis le verre (réflexion totale et film
    évanescent compris)."""
    n1 = rng.uniform(1.2, 2.4, n)
    ng = rng.uniform(1.0, 1.9, n)
    inside = rng.random(n) < 0.5
    n0, n2 = np.where(inside, ng, 1.0), np.where(inside, 1.0, ng)
    d, lam = rng.uniform(0, 3000, n), rng.uniform(380, 780, n)
    c = np.cos(np.radians(rng.uniform(0, 89, n)))
    return c, n0, n1, n2, d, lam


def test_film_reflectance_matches_airy_and_tmm(kmod):
    rng = np.random.default_rng(7)
    c, n0, n1, n2, d, lam = random_cases(rng, 3000)
    out = k_film(kmod, c, n0, n1, n2, d, lam)
    R = airy_R(n0, n1, n2, d, lam, c)
    Rs, Rp = tmm_rs_rp(n0, n1, n2, d, lam, c)
    assert np.abs(0.5 * (Rs + Rp) - R).max() < 1e-12            # les deux références
    assert np.abs(out[:, 0] - R).max() < 1e-4
    ks, kp = out[:, 0] * (1 + out[:, 1]), out[:, 0] * (1 - out[:, 1])
    assert np.abs(ks - Rs).max() < 2e-4 and np.abs(kp - Rp).max() < 2e-4


def test_film_on_metal_matches_airy_and_tmm(kmod):
    """Substrat conducteur n2 − ik2 (métaux réels et fictifs), film transparent."""
    rng = np.random.default_rng(11)
    n = 2000
    n1 = rng.uniform(1.3, 2.4, n)
    n2, k2 = rng.uniform(0.05, 2.5, n), rng.uniform(0.5, 6.0, n)
    d, lam = rng.uniform(0, 1500, n), rng.uniform(380, 780, n)
    c = np.cos(np.radians(rng.uniform(0, 85, n)))
    out = k_film(kmod, c, 1.0, n1, n2, d, lam, k2=k2)
    m2 = n2 - 1j * k2
    R = airy_R(1.0, n1, m2, d, lam, c)
    Rs, Rp = tmm_rs_rp(1.0, n1, m2, d, lam, c)
    assert np.abs(0.5 * (Rs + Rp) - R).max() < 1e-12
    assert np.abs(out[:, 0] - R).max() < 1e-4
    assert np.abs(out[:, 0] * (1 + out[:, 1]) - Rs).max() < 2e-4


def test_film_exact_limits(kmod):
    cs = np.array([1.0, 0.8, 0.4, 0.1])
    for n0, n2 in ((1.0, 1.52), (1.52, 1.0)):
        eta = n0 / n2
        bare_r = kmod.t_mueller_reflection(cs.astype(F32), np.full(4, eta, F32), _result="numpy").astype(float)
        assert np.abs(k_film(kmod, cs, n0, 1.7, n2, 0.0, 500) - bare_r).max() < 2e-5          # d = 0
        for d in (37.0, 410.0, 2900.0):
            assert np.abs(k_film(kmod, cs, n0, n2, n2, d, 610)[:, 0] - bare_r[:, 0]).max() < 2e-5   # n1 = n2
            assert np.abs(k_film(kmod, cs, n0, n0, n2, d, 610)[:, 0] - bare_r[:, 0]).max() < 2e-5   # n1 = n0
        ok = n0 < n2                                   # transmission hors réflexion totale
        if ok:
            bare_t = kmod.t_mueller_transmission(cs.astype(F32), np.full(4, eta, F32), _result="numpy").astype(float)
            assert np.abs(k_film(kmod, cs, n0, 1.7, n2, 0.0, 500, transmission=True) - bare_t).max() < 2e-5
    # d = 0 sur un métal = conducteur nu (les 4 composantes)
    for n2, k2 in ((0.27, 2.78), (1.8, 1.2), (0.96, 6.69)):
        bare = kmod.t_mueller_conductor(cs.astype(F32), np.full(4, n2, F32), np.full(4, k2, F32), _result="numpy").astype(float)
        assert np.abs(k_film(kmod, cs, 1.0, 1.45, n2, 0.0, 550, k2=k2) - bare).max() < 3e-5
    # quart d'onde / demi-onde à incidence normale (MgF2 sur N-BK7 à 550 nm)
    ns, nc, lam = 1.5185, 1.38, 550.0
    q = lam / (4 * nc)
    assert k_film(kmod, 1.0, 1.0, nc, ns, q, lam)[0] == pytest.approx(((ns - nc ** 2) / (ns + nc ** 2)) ** 2, abs=2e-6)
    assert k_film(kmod, 1.0, 1.0, nc, ns, 2 * q, lam)[0] == pytest.approx(((ns - 1) / (ns + 1)) ** 2, abs=2e-6)
    # réflexion totale depuis le verre (sin θ > 1/1,52), film quelconque : R = 1
    assert k_film(kmod, math.cos(math.radians(50)), 1.52, 1.38, 1.0, 120.0, 500)[0] == pytest.approx(1.0, abs=1e-5)
    # réciprocité : même R des deux côtés d'un film transparent
    for th in (0.0, 20.0, 40.0):
        s2 = math.sin(math.radians(th)) / 1.6
        a = k_film(kmod, math.cos(math.radians(th)), 1.0, 1.9, 1.6, 333.0, 480)[0]
        b = k_film(kmod, math.sqrt(1 - s2 * s2), 1.6, 1.9, 1.0, 333.0, 480)[0]
        assert a == pytest.approx(b, abs=1e-5)


def test_film_singular_points_are_finite(kmod):
    """Points où la forme d'Airy devient 0/0 alors que la limite physique est finie :
    - angle critique du film, exactement atteint en float32 (n0 sin θ0 = n1, donc a1 = 0 :
      r01 = 1, r12 = −1, φ = 1). Cas trouvé en rendant `irisations` : verre traité MgF2
      touché de l'intérieur, un pixel NaN sur 48 × 256 spp. Indices aux carrés exacts en
      float32 (sinon le résidu n1² − s² ne tombe jamais à 0) ; balayage de ±3000 ulp autour
      du cos critique : chaque valeur = Airy float64 ;
    - bulle d'épaisseur nulle exactement rasante (a0 = a2 = 0)."""
    for n0, n1, n2, d, lam in ((1.5, 1.375, 1.0, 99.64, 494.3), (1.75, 1.25, 1.0, 310.0, 612.0)):
        cc = F32(math.sqrt(1.0 - (n1 / n0) ** 2))
        k = np.arange(-3000, 3001)
        c = (cc.view(np.int32) + k).astype(np.int32).view(F32).astype(float)
        for transmission in (False, True):
            out = k_film(kmod, c, n0, n1, n2, d, lam, transmission=transmission)
            assert np.isfinite(out).all()
            R = airy_R(n0, n1, n2, d, lam, c)
            assert np.abs(out[:, 0] - ((1 - R) if transmission else R)).max() < 2e-3
    # rasant exact : film nul → R ≈ 0 (pas d'interface) ; film de 250 nm → R ≈ 1
    for d0, lo, hi in ((0.0, 0.0, 1e-3), (250.0, 0.99, 1.0 + 1e-6)):
        out = k_film(kmod, np.array([0.0, 1e-4]), 1.0, 1.33, 1.0, d0, 550.0)
        assert np.isfinite(out).all() and (lo <= out[:, 0]).all() and (out[:, 0] <= hi).all()


def test_film_mueller_shapes_match_complex_reference(kmod):
    """Mode polarisé : (m00, a, c, sn) en réflexion (verre, métal) et en transmission
    (verre, bulle) = forme des amplitudes complexes d'Airy."""
    rng = np.random.default_rng(5)
    n = 1500
    c, n0, n1, n2, d, lam = random_cases(rng, n)
    rs, rp, ts, tp = airy(n0, n1, n2, d, lam, c)
    ref = shape(rs, rp)
    out = k_film(kmod, c, n0, n1, n2, d, lam)
    keep = ref[:, 0] > 1e-2                            # forme définie à 1e-3 près
    assert np.abs(out[keep] - ref[keep]).max() < 2e-3
    # transmission, depuis l'air (pas de réflexion totale)
    air = (n0 == 1.0) & (ref[:, 0] < 0.99)
    tref = shape(ts, tp)
    tout = k_film(kmod, c, n0, n1, n2, d, lam, transmission=True)
    assert np.abs(tout[air, 0] - (1 - ref[air, 0])).max() < 1e-4
    assert np.abs(tout[air, 1:] - tref[air, 1:]).max() < 2e-3
    # métal
    n2m, k2 = rng.uniform(0.1, 2.0, n), rng.uniform(1.0, 5.0, n)
    rs, rp, _, _ = airy(1.0, n1, n2m - 1j * k2, d, lam, c)
    out = k_film(kmod, c, 1.0, n1, n2m, d, lam, k2=k2)
    assert np.abs(out - shape(rs, rp)).max() < 2e-3


def test_thick_absorbing_film_is_bare_conductor(kmod):
    """Film métallique bien plus épais que la profondeur de peau : r = r01 (conducteur nu,
    vérifié contre Mitsuba en phase 2). Fixe le signe de l'exposant de φ : avec e^{+2iβ},
    l'onde croîtrait dans le film."""
    cs = np.array([1.0, 0.9, 0.6, 0.3])
    for n1, k1, lam in ((0.27, 2.78, 550.0), (1.8, 1.2, 600.0), (0.96, 6.69, 500.0)):
        bare = kmod.t_mueller_conductor(cs.astype(F32), np.full(4, n1, F32), np.full(4, k1, F32), _result="numpy").astype(float)
        out = k_film(kmod, cs, 1.0, n1, 1.5, 400.0, lam, k1=k1)
        assert np.abs(out - bare).max() < 1e-3, (n1, k1, out, bare)


# ---------------------------------------------------------------------------
# Épaisseur, tourbillons, disposition partagée
# ---------------------------------------------------------------------------
from pathtracer import (Camera, Conductor, Dielectric, Lambertian, Light, Medium, Renderer, Scene, Sphere,
                        ThinFilm, ThinSheet, box, icosphere, quad)
from pathtracer import materials as M
from pathtracer import polarization as P
from pathtracer.spectral import GLASSES, LAMBDA_GRID, Tabulated


def test_film_layout_shared_with_kernel(kmod):
    kinds = kmod.t_film_layout(_result="numpy")
    assert tuple(int(v) for v in kinds[:3]) == (M.THIN_SHEET, M.FLAG_FILM, M.FILM_SHIFT)
    assert M.FILM_DTYPE.itemsize == 32


def test_film_thickness_and_swirl_match_numpy(kmod):
    rng = np.random.default_rng(3)
    x = rng.uniform(-40, 40, (4000, 3))
    out = kmod.t_film_fbm(x.astype(F32), _result="numpy").astype(float)
    assert np.abs(out - M.film_fbm(x.astype(F32))).max() < 2e-5
    assert out.min() < -0.5 and out.max() > 0.5                       # bruit non trivial
    p = rng.uniform(-2, 2, (3000, 3))
    n = rng.normal(size=(3000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    for film in (ThinFilm(1.33, 450.0, -350.0, axis=(0.2, 1.0, 0.1), swirl=0.4, swirl_freq=3.0),
                 ThinFilm(1.4, 152.0, 51.0), ThinFilm(1.5, 80.0, -300.0),        # bornée à 0
                 # drainage selon la position (scène « boîte ») : origine hors de 0, avec ou sans tourbillons
                 ThinFilm(1.33, 600.0, -150.0, gradient="position", origin=(0.3, 0.5, -0.2), swirl=0.5, swirl_freq=2.0),
                 ThinFilm(1.33, 300.0, -400.0, axis=(0.0, 1.0, 0.3), gradient="position", origin=(0.0, -1.0, 0.0))):
        r = film.record()
        q = np.array([r["d0"], r["slope"], r["swirl"], r["freq"]], F32)
        k = kmod.t_film_thickness(p.astype(F32), n.astype(F32), np.tile(q, (len(p), 1)),
                                  np.tile(film.axis.astype(F32), (len(p), 1)), _result="numpy").astype(float)
        assert np.abs(k - film.thickness_at(p.astype(F32), n.astype(F32))).max() < 2e-2
    # en mode position, l'épaisseur ne dépend pas de la normale
    f = ThinFilm(1.33, 600.0, -150.0, gradient="position", origin=(0.0, 0.5, 0.0))
    assert f.thickness_at((0.0, 1.5, 0.0), (0.0, 1.0, 0.0)) == pytest.approx(450.0)
    assert f.thickness_at((0.0, 1.5, 0.0), (1.0, 0.0, 0.0)) == pytest.approx(450.0)
    assert np.signbit(f.record()["freq"]) and not np.signbit(ThinFilm(1.33, 100.0).record()["freq"])


def test_film_parameters():
    with pytest.raises(ValueError):
        ThinFilm(0.9, 100.0)
    with pytest.raises(ValueError):
        ThinFilm(1.4, -1.0)
    with pytest.raises(ValueError):
        ThinFilm(1.4, 100.0, swirl=1.0)
    with pytest.raises(TypeError):
        Dielectric(1.5, coating=1.38)
    with pytest.raises(TypeError):
        ThinSheet(1.33)
    with pytest.raises(ValueError):
        Dielectric(1.5, roughness=0.2, coating=ThinFilm(1.38, 100.0))            # hors périmètre
    Conductor("Au", roughness=0.2, coating=ThinFilm(1.6, 100.0))                  # accepté
    assert ThinFilm.quarter_wave(1.38, 550.0).d0 == pytest.approx(550.0 / (4 * 1.38))
    c = Scene().add(Sphere((0, 0, 0), 1), ThinSheet(ThinFilm(1.33, 300.0))).add(
        Sphere((3, 0, 0), 1), Dielectric(1.5)).add(Sphere((6, 0, 0), 1), Conductor("Cu", coating=ThinFilm(1.5, 90.0))).compile()
    assert c.n_films == 2
    assert (c.materials["flags"] & M.FLAG_FILM).tolist() == [M.FLAG_FILM, 0, M.FLAG_FILM]
    assert (c.materials["flags"] >> M.FILM_SHIFT).tolist() == [0, 0, 1]
    assert c.films["d0"].tolist() == [300.0, 90.0]


# ---------------------------------------------------------------------------
# Transport (sondes)
# ---------------------------------------------------------------------------
HS = 0.6


def sheet_scene(material, theta_deg, side, emission=1.0, normal_up=True):
    """Film carré dans le plan y = 0 (normale +y, ou −y) ; source carrée à 5 u dans la
    direction réfléchie (« R ») ou transmise (« T ») d'un rayon venu d'en haut à θ."""
    th = math.radians(theta_deg)
    d = np.array([math.sin(th), -math.cos(th), 0.0])
    s = Scene(background=0.0)
    s.add(quad((-30, 0, -30), (0, 0, 60), (60, 0, 0)) if normal_up else quad((-30, 0, -30), (60, 0, 0), (0, 0, 60)),
          material)
    z = np.array([0, 0, 2 * HS])
    if side == "R":
        r = np.array([math.sin(th), math.cos(th), 0.0])
        t = np.array([math.cos(th), -math.sin(th), 0.0]) * 2 * HS
        s.add(quad(5 * r - t / 2 - z / 2, t, z), Light(emission))          # normale t × z = −r
    else:
        t = np.array([math.cos(th), math.sin(th), 0.0]) * 2 * HS
        s.add(quad(5 * d - t / 2 - z / 2, z, t), Light(emission))          # normale z × t = −d
    return s, -5 * d, d


def probe(scene, o, d, n, seed=1, wavelength=None, depth=64, **kw):
    r = Renderer(scene, Camera((0, 0, -5), (0, 0, 0)), 4, 4, max_depth=depth, **kw)
    return r.probe(o, d, n, seed=seed, wavelength=wavelength).per_path()


def assert_mean(x, ref, extra=2e-4):
    se = x.std() / math.sqrt(len(x))
    assert x.mean() == pytest.approx(ref, abs=4 * se + extra), (x.mean(), ref, se)


def test_sheet_reflectance_and_transmittance():
    """Bulle plane (savon n = 1,33, 420 nm), λ fixée : L = R(λ, θ) côté réflexion, 1 − R côté
    transmission ; vue de dessous avec la pente d'épaisseur (normale SORTANTE)."""
    film = ThinFilm(1.33, 420.0)
    for th in (25.0, 55.0):
        for lam in (450.0, 560.0, 690.0):
            ref = float(airy_R(1.0, 1.33, 1.0, 420.0, lam, math.cos(math.radians(th))))
            for side, expected in (("R", ref), ("T", 1 - ref)):
                s, o, d = sheet_scene(ThinSheet(film), th, side)
                assert_mean(probe(s, o, d, 40_000, wavelength=lam), expected)
    # épaisseur d0 + pente (n_sortante · axe) : même film vu de la face +y ou d'une face −y
    for up in (True, False):
        film = ThinFilm(1.4, 152.0, 51.0)
        dd = 152.0 + (51.0 if up else -51.0)
        s, o, d = sheet_scene(ThinSheet(film), 30.0, "R", normal_up=up)
        ref = float(airy_R(1.0, 1.4, 1.0, dd, 530.0, math.cos(math.radians(30.0))))
        assert_mean(probe(s, o, d, 60_000, wavelength=530.0), ref)


def varying_light():
    return Tabulated(LAMBDA_GRID, 1.0 + 0.9 * np.cos(2 * np.pi * (LAMBDA_GRID - 380.0) / 170.0))


def spectral_mean(f):
    lam = np.linspace(380.0, 780.0, 40_001)
    return float(np.trapezoid(f(lam), lam) / 400.0)


def test_sheet_spectrum_with_hero_wavelengths():
    """λ continues (4 par chemin), source de spectre très variable : moyenne = ∫R·Le/400 ou
    ∫(1 − R)·Le/400 ; voit les poids R(λk)/P et (1 − R(λk))/(1 − P)."""
    le = varying_light()
    th = 35.0
    c = math.cos(math.radians(th))
    for d_nm in (300.0, 900.0):
        R = lambda lam: airy_R(1.0, 1.33, 1.0, d_nm, lam, c)
        for side, ref in (("R", spectral_mean(lambda l: R(l) * le(l))),
                          ("T", spectral_mean(lambda l: (1 - R(l)) * le(l)))):
            s, o, d = sheet_scene(ThinSheet(ThinFilm(1.33, d_nm)), th, side, emission=le)
            assert_mean(probe(s, o, d, 200_000), ref, 5e-4)


def test_coated_glass_from_outside_and_inside():
    """Antireflet MgF₂ quart d'onde sur N-BK7 : (1) vu de l'air sur une lame très absorbante,
    L = R_Airy(air | MgF₂ | verre) (≈ 1,3 % à 550 nm, 4,2 % nu) ; (2) rayon parti DANS une lame
    (σa = 2) vers la face traitée : e^{−σ t0} (1 − R_Airy(verre | MgF₂ | air))."""
    bk7 = GLASSES["N-BK7"]
    film = ThinFilm.quarter_wave(1.38, 550.0)
    th = math.radians(20.0)
    r = np.array([math.sin(th), math.cos(th), 0.0])
    t = np.array([math.cos(th), -math.sin(th), 0.0]) * 2 * HS
    z = np.array([0, 0, 2 * HS])
    dvec = np.array([math.sin(th), -math.cos(th), 0.0])
    for coated in (True, False):
        s = Scene(background=0.0).add(box((-30, -1, -30), (30, 0, 30)),
                                      Dielectric(bk7, absorption=200.0, coating=film if coated else None))
        s.add(quad(5 * r - t / 2 - z / 2, t, z), Light(1.0))
        for lam in (450.0, 550.0, 650.0):
            ref = float(airy_R(1.0, 1.38, bk7(lam), film.d0 if coated else 0.0, lam, math.cos(th)))
            assert_mean(probe(s, -5 * dvec, dvec, 60_000, wavelength=lam), ref)
    th_g = math.radians(25.0)
    dg = np.array([math.sin(th_g), math.cos(th_g), 0.0])
    o = np.array([0.0, -0.01, 0.0])
    t0 = 0.01 / math.cos(th_g)
    h = o + t0 * dg
    for lam in (450.0, 650.0):
        ng = float(bk7(lam))
        sa = ng * math.sin(th_g)
        rr = np.array([sa, math.sqrt(1 - sa * sa), 0.0])
        tt = np.array([rr[1], -rr[0], 0.0]) * 2 * HS
        s = Scene(background=0.0).add(box((-30, -10, -30), (30, 0, 30)), Dielectric(bk7, absorption=2.0, coating=film))
        s.add(quad(h + 5 * rr - tt / 2 - z / 2, tt, z), Light(1.0))
        ref = math.exp(-2.0 * t0) * (1 - float(airy_R(ng, 1.38, 1.0, film.d0, lam, math.cos(th_g))))
        assert_mean(probe(s, o, dg, 60_000, wavelength=lam), ref)


def test_dispersive_coated_glass_matches_per_wavelength_probes():
    """Boule N-SF11 traitée ; le rayon en sort entre x ≈ −0,86 (380 nm) et −0,76 (780 nm) à
    z = 4, où commence une source (x ≥ −0,80) : réfraction dispersive ET film. Moyenne en λ
    continues (poids du film puis abandon des λ secondaires) = moyenne de sondes à λ FIXÉE
    (point milieu sur 200 λ)."""
    s = Scene(background=0.0)
    s.add(Sphere((0, 0, 0), 1.0), Dielectric(GLASSES["N-SF11"], coating=ThinFilm(1.38, 260.0)))
    s.add(quad((-0.80, -2, 4), (0, 4, 0), (2.8, 0, 0)), Light(varying_light()))       # normale −z
    r = Renderer(s, Camera((0, 0, -5), (0, 0, 0)), 4, 4, max_depth=64)
    o = np.array([0, 0, -5.0])
    d = np.array([0.08, 0.02, 1.0])
    lams = 381.0 + 2.0 * np.arange(200)
    n_l = 3000
    per = [r.probe(o, d, n_l, seed=11 + i, wavelength=float(l)).per_path() for i, l in enumerate(lams)]
    ref = float(np.mean([p.mean() for p in per]))
    se_ref = math.sqrt(sum(p.var() for p in per) / n_l) / len(lams)
    x = r.probe(o, d, 400_000, seed=5).per_path()
    tol = 4 * math.hypot(x.std() / math.sqrt(len(x)), se_ref) + 2e-3
    assert 0.2 < ref < 0.9 and x.mean() == pytest.approx(ref, abs=tol), (x.mean(), ref, tol)


BUBBLE = ThinSheet(ThinFilm(1.33, 450.0, -350.0, swirl=0.4, swirl_freq=4.0))


@pytest.mark.parametrize("case", ["bulle", "bulle maillée", "BK7 traité", "N-SF11 traité", "milieu traité",
                                  "héros seul puis bulle", "cuivre traité"])
def test_white_furnace_with_films(case):
    """Films sans absorption dans un four blanc : L = 1 (cuivre traité : comparé au même
    cuivre nu, par la sonde à λ fixée ; il absorbe)."""
    objs = {
        "bulle": [(Sphere((0, 0, 0), 1.0), BUBBLE)],
        "bulle maillée": [(icosphere((0, 0, 0), 1.0, 2), ThinSheet(ThinFilm(1.45, 700.0, 200.0, (1, 0, 0))))],
        "BK7 traité": [(Sphere((0, 0, 0), 1.0), Dielectric(GLASSES["N-BK7"], coating=ThinFilm.quarter_wave(1.38)))],
        "N-SF11 traité": [(Sphere((0, 0, 0), 1.0), Dielectric(GLASSES["N-SF11"], coating=ThinFilm(1.6, 380.0)))],
        "milieu traité": [(Sphere((0, 0, 0), 1.0), Dielectric(1.33, medium=Medium(0.0, 2.0, 0.5),
                                                               coating=ThinFilm(1.5, 250.0, swirl=0.3)))],
        "héros seul puis bulle": [(Sphere((0, 0, 0), 1.0), Dielectric(GLASSES["N-SF11"])),
                                  (Sphere((0, 0, 2.6), 1.2), BUBBLE)],
    }
    if case == "cuivre traité":
        film = ThinFilm(1.6, 120.0)
        s = Scene(background=1.0).add(quad((-30, 0, -30), (0, 0, 60), (60, 0, 0)), Conductor("Cu", coating=film))
        th = math.radians(40.0)
        d = np.array([math.sin(th), -math.cos(th), 0.0])
        n_cu, k_cu = M.metal_nk("Cu")
        for lam in (450.0, 600.0):
            ref = float(airy_R(1.0, 1.6, n_cu(lam) - 1j * k_cu(lam), 120.0, lam, math.cos(th)))
            x = probe(s, -5 * d, d, 2000, wavelength=lam)
            assert np.abs(x - ref).max() < 2e-4                     # un seul rebond, sans hasard
        return
    s = Scene(background=1.0)
    for shape_, mat in objs[case]:
        s.add(shape_, mat)
    x = probe(s, (0, 0, -5), (0.12, 0.05, 1), 60_000)
    assert_mean(x, 1.0, 2e-3)


def test_film_weights_are_bounded():
    """Une seule traversée d'un film de savon (500 nm) dans un four blanc : chaque échantillon
    vaut 1 (moyenne des poids R(λk)/P, ou (1 − R(λk))/(1 − P), égale à 1). Bulle sphérique
    (plusieurs interactions) : aucun échantillon > 50."""
    s = Scene(background=1.0).add(quad((-30, 0, -30), (0, 0, 60), (60, 0, 0)), ThinSheet(ThinFilm(1.33, 500.0)))
    for th in (2.0, 40.0, 75.0):
        d = (math.sin(math.radians(th)), -math.cos(math.radians(th)), 0.0)
        x = probe(s, -5 * np.array(d), d, 50_000)
        assert np.abs(x - 1.0).max() < 1e-4, (th, x.min(), x.max())
    s = Scene(background=1.0).add(Sphere((0, 0, 0), 1.0), ThinSheet(ThinFilm(1.33, 500.0)))
    x = probe(s, (0, 0, -5), (0.3, 0.1, 1), 100_000)
    assert x.max() < 50.0
    assert_mean(x, 1.0, 1e-3)


def test_polarized_films():
    """Mode polarisé : four blanc (S₀ = 1, tout analyseur linéaire ½) ; taux de polarisation
    du reflet d'une vitre traitée et de la lumière transmise par une bulle plane =
    |Xs − Xp|/(Xs + Xp) des amplitudes d'Airy."""
    s = Scene(background=1.0).add(Sphere((0, 0, 0), 1.0), BUBBLE)
    s.add(Sphere((0, 0, 3), 1.0), Dielectric(GLASSES["N-BK7"], coating=ThinFilm(1.38, 200.0)))
    r = Renderer(s, Camera((0, 0, -5), (0, 0, 0)), 4, 4, max_depth=64, polarized=True)
    for a in (None, P.linear(30.0)):
        x = r.probe((0, 0, -5), (0.12, 0.05, 1), 60_000, seed=3, analyzer=a).per_path()
        assert_mean(x, 1.0 if a is None else 0.5, 2e-3)
    lam, th = 520.0, 55.0
    c = math.cos(math.radians(th))
    for mat, side, ref_amp in (
            (Dielectric(1.52, absorption=200.0, coating=ThinFilm(1.38, 300.0)), "R",
             lambda: airy(1.0, 1.38, 1.52, 300.0, lam, c)[:2]),
            (ThinSheet(ThinFilm(1.33, 300.0)), "T", lambda: airy(1.0, 1.33, 1.0, 300.0, lam, c)[2:])):
        sc, o, d = sheet_scene(mat, th, side)
        if isinstance(mat, Dielectric):
            sc.objects[0] = (box((-30, -1, -30), (30, 0, 30)), mat)
        rp = Renderer(sc, Camera((0, 0, -5), (0, 0, 0)), 4, 4, max_depth=8, polarized=True)
        m = {k: rp.probe(o, d, 40_000, seed=1, wavelength=lam, analyzer=an).per_path()
             for k, an in P.STOKES_ANALYZERS.items()}
        S = [v.mean() for v in P.stokes_from(m)]
        xs, xp = ref_amp()
        Xs, Xp = abs(complex(xs)) ** 2, abs(complex(xp)) ** 2
        dop = math.hypot(S[1], S[2]) / S[0]
        assert dop == pytest.approx(abs(Xs - Xp) / (Xs + Xp), abs=0.01), (side, dop)
        assert abs(S[3]) < 0.01 * S[0]                            # lumière naturelle : pas de circulaire


# ---------------------------------------------------------------------------
# Ombres à travers les bulles
# ---------------------------------------------------------------------------
SHEET_Y = 0.5
SHADOW_FILM = ThinFilm(1.33, 380.0, swirl=0.5, swirl_freq=6.0)


def shadow_scene():
    s = Scene(background=0.0)
    s.add(quad((-5, 0, -5), (0, 0, 10), (10, 0, 0)), Lambertian(0.5))                  # sol, normale +y
    s.add(quad((-3, SHEET_Y, -3), (0, 0, 6), (6, 0, 0)), ThinSheet(SHADOW_FILM))         # feuille, normale +y
    s.add(quad((-0.25, 2.0, -0.25), (0.5, 0, 0), (0, 0, 0.5)), Light(1.0))             # normale −y
    return s


def shadow_reference(n=48):
    """L du sol en (0, 0, 0) par l'éclairage direct à travers la feuille : ρ/π ∫ Le T(λ, θ)
    cos θx cos θl / r² dA, moyenne sur λ (quadrature au point milieu ; épaisseur au point de
    traversée, normale +y)."""
    u = (np.arange(n) + 0.5) / n * 0.5 - 0.25
    X, Z = np.meshgrid(u, u, indexing="ij")
    Y = np.full_like(X, 2.0)
    pts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    r2 = (pts ** 2).sum(-1)
    w = pts / np.sqrt(r2)[:, None]
    cos = w[:, 1]
    cross = w * (SHEET_Y / cos)[:, None]
    d = SHADOW_FILM.thickness_at(cross, np.tile([0.0, 1.0, 0.0], (len(cross), 1)))
    lam = np.linspace(380.5, 779.5, 400)
    T = 1 - airy_R(1.0, 1.33, 1.0, d[:, None], lam[None, :], cos[:, None]).mean(axis=1)
    E = np.sum(T * cos * cos / r2) * (0.5 / n) ** 2
    return 0.5 / math.pi * E


def test_shadows_through_bubbles_are_unbiased_and_less_noisy():
    """Sol diffus sous une feuille plane à tourbillons, éclairé par un carré : éclairage
    direct (max_depth 1 avec les ombres transparentes, 2 sans : la feuille est alors un
    sommet) = quadrature, avec ou sans NEE ; variance plus basse avec les ombres
    transparentes."""
    ref = shadow_reference()
    o, d = (0.0, 0.3, -1.0), (0.0, -0.3, 1.0)
    xs = {}
    for shadows, nee, depth in ((True, True, 1), (True, False, 1), (False, True, 2)):
        x = probe(shadow_scene(), o, d, 400_000, seed=7, depth=depth, use_nee=nee, sheet_shadows=shadows)
        assert_mean(x, ref, 2e-4)
        xs[(shadows, nee)] = x
    assert xs[(False, True)].var() > 3 * xs[(True, True)].var()


# ---------------------------------------------------------------------------
# Régime temporel et AOV
# ---------------------------------------------------------------------------
def test_gbuffer_sees_through_a_sheet():
    """Sol diffus (matériau 0) sous une feuille plane (matériau 1) : point vu = intersection
    du rayon du pixel avec le sol (pas de déviation), clé « 1 interface transmise »."""
    from pathtracer.temporal import TemporalFilter
    s = Scene(background=0.0)
    s.add(quad((-50, 0, -50), (0, 0, 100), (100, 0, 0)), Lambertian(0.5))
    s.add(quad((-50, 0.4, -50), (0, 0, 100), (100, 0, 0)), ThinSheet(ThinFilm(1.33, 300.0)))
    s.add(Sphere((0.0, 30.0, 0.0), 3.0), Light(2.0))
    cam = Camera((0.2, 1.6, -1.5), (0.0, 0.0, 0.5), fov_y_deg=40)
    w, h = 64, 48
    r = Renderer(s, cam, w, h, seed=3)
    tf = TemporalFilter(r, n_max=None, spatial=None, through_glass=True)
    enc = r.device.create_command_encoder()
    enc = tf.step(enc, cam, 1, True)
    r.device.submit_command_buffer(enc.finish())
    r.device.wait()
    vp, vn = tf.read("vpos"), tf.read("vnrm")
    pos, right, up, fwd = cam.basis(w, h)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dd = fwd + (2 * (xx + 0.5) / w - 1)[..., None] * right + (1 - 2 * (yy + 0.5) / h)[..., None] * up
    dd /= np.linalg.norm(dd, axis=-1, keepdims=True)
    t = -pos[1] / dd[..., 1]
    ok = t > 0
    p = pos + t[..., None] * dd
    key = 0 + 256 * (1 + 16 * 1)
    assert (vn[..., 3][ok] == key).mean() > 0.99
    assert np.abs(vp[..., :3] - p)[ok].max() < 2e-3


def test_aov_traverses_sheet():
    """Albédo et normale du premier sommet non spéculaire, à travers une bulle plane : le
    sol derrière (ρ = 0,6, normale +y), pas la feuille."""
    s = Scene(background=0.0)
    s.add(quad((-50, 0, -50), (0, 0, 100), (100, 0, 0)), Lambertian(0.6))
    s.add(quad((-50, 0.4, -50), (0, 0, 100), (100, 0, 0)), ThinSheet(ThinFilm(1.33, 300.0)))
    r = Renderer(s, Camera((0, 2, -2), (0, 0, 0.5)), 16, 12, denoise="fast", seed=5)
    r.render(16)
    a, n = r.aov()
    assert a.mean() > 0.6 * 0.85 and a.mean() < 0.6 + 1e-3        # (1 − R̄) ρ, R̄ < 15 %
    # moyenne des normales : (1 − R) × normale du sol (les reflets vers le fond ont une normale nulle)
    nu = n / np.linalg.norm(n, axis=-1, keepdims=True)
    assert nu[..., 1].min() > 0.999
