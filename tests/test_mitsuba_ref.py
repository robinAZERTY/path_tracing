"""Comparaison à une référence indépendante : Mitsuba 3 (variante spectrale polarisée).

Les résultats de Mitsuba sont pré-calculés par tools/mitsuba_ref.py (tests/data/
mitsuba_ref.json : scènes, moyennes et erreurs-types de S0..S3 par région de 8 × 8
pixels) ; Mitsuba n'est pas nécessaire pour lancer ce test. Notre moteur rend les mêmes
scènes avec 4 analyseurs (mêmes graines : estimations appariées) ; chaque région et chaque
composante doivent concorder à 4,5σ (erreurs-types combinées), et la moyenne des z² doit
rester proche de 1 (pas de biais caché dans le bruit)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pathtracer import (Camera, Conductor, Dielectric, Lambertian, Light, Medium, Polarizer, Renderer, Scene,
                        Sphere, quad)
from pathtracer import polarization as P

DATA = Path(__file__).resolve().parent / "data" / "mitsuba_ref.json"
REF = json.loads(DATA.read_text(encoding="utf-8"))
REF_MEDIA = json.loads((DATA.parent / "mitsuba_media_ref.json").read_text(encoding="utf-8"))
SEEDS, SPP = 32, 128      # beaucoup de graines : erreur-type bien estimée (caustiques)


def build(spec):
    s = Scene(background=0.0)
    for o in spec["objects"]:
        m = o["mat"]
        k = m["kind"]
        if k == "diffuse":
            mat = Lambertian(m["rho"])
        elif k == "dielectric":
            med = None
            if "medium" in m:
                md = m["medium"]
                ss = md["albedo"] * md["sigma_t"]
                med = Medium(md["sigma_t"] - ss, ss, md["g"])
            mat = Dielectric(m["n"], roughness=m["alpha"], medium=med)
        elif k == "conductor":
            mat = Conductor(n=m["n"], k=m["k"], roughness=m["alpha"])
        elif k == "light":
            mat = Light(m["Le"])
        elif k == "polarizer":
            # Mitsuba : (sin θ, cos θ, 0) est l'axe d'ABSORPTION (a_axis, polarizer.cpp) ; la
            # transmission se fait le long de forward × a_axis, soit hu pour θ = 0
            mat = Polarizer(o["hu"])
        if o["type"] == "sphere":
            shape = Sphere(o["center"], o["radius"])
        else:
            c, hu, hv = (np.asarray(o[x], float) for x in ("center", "hu", "hv"))
            shape = quad(c - hu - hv, 2 * hu, 2 * hv)
        s.add(shape, mat)
    c = spec["camera"]
    return s, Camera(tuple(c["position"]), tuple(c["look_at"]), c["fov_y"], tuple(c["up"]))


def regions(x, b):
    *lead, H, W = x.shape
    return x.reshape(*lead, H // b, b, W // b, b).mean(axis=(-1, -3))


def our_stokes(spec, block):
    """(graines, 4, H/b, W/b) : S0..S3 (luminance Y) par région, analyseurs appariés."""
    scene, cam = build(spec)
    w, h = spec["size"]
    r = Renderer(scene, cam, w, h, max_depth=spec["max_depth"], polarized=True)
    out = []
    for seed in range(SEEDS):
        m = {}
        for key, a in P.STOKES_ANALYZERS.items():
            r.analyzer = a
            r.reset(seed=1000 + seed)
            r.render(SPP)
            m[key] = r.xyz()[..., 1]
        out.append(regions(np.stack(P.stokes_from(m)), block))
    return np.stack(out)


@pytest.mark.parametrize("name", sorted(REF["scenes"]))
def test_matches_mitsuba_polarized(name):
    ref = REF["scenes"][name]
    ours = our_stokes(ref["spec"], REF["block"])
    mean, se = ours.mean(axis=0), ours.std(axis=0, ddof=1) / math.sqrt(SEEDS)
    m_mi, se_mi = np.asarray(ref["mean"]), np.asarray(ref["se"])
    scale = m_mi[0].max()
    sig = np.sqrt(se ** 2 + se_mi ** 2) + 1e-5 * scale
    z = (mean - m_mi) / sig
    worst = np.unravel_index(np.abs(z).argmax(), z.shape)
    assert np.abs(z).max() < 4.5, (name, worst, mean[worst], m_mi[worst], sig[worst])
    assert np.mean(z ** 2) < 1.6, (name, np.mean(z ** 2))
    # la scène voit bien de la polarisation (sinon la comparaison ne prouve rien)
    dolp = np.hypot(m_mi[1], m_mi[2]) / np.maximum(m_mi[0], 1e-6 * scale)
    assert dolp.max() > 0.05, (name, dolp.max())


@pytest.mark.parametrize("name", sorted(REF_MEDIA["scenes"]))
def test_matches_mitsuba_media(name):
    """Milieux (phase 4) contre `volpath` de Mitsuba (cuda_ad_spectral, non polarisé) :
    luminance Y par région de 8 × 8 pixels, 4,5σ et moyenne des z² < 1,6. 32 graines ×
    256 spp : avec 16 × 128, l'erreur-type des régions éclairées à travers la frontière
    rugueuse (contributions rares et fortes) était sous-estimée (z = 5,4 sur une région,
    2,4 avec 32 × 256 et 2,6 avec 16 × 2048 : mesuré)."""
    ref = REF_MEDIA["scenes"][name]
    scene, cam = build(ref["spec"])
    w, h = ref["spec"]["size"]
    r = Renderer(scene, cam, w, h, max_depth=ref["spec"]["max_depth"])
    seeds = 32
    out = []
    for seed in range(seeds):
        r.reset(seed=2000 + seed)
        r.render(256)
        out.append(regions(r.xyz()[..., 1], REF_MEDIA["block"]))
    out = np.stack(out)
    mean, se = out.mean(axis=0), out.std(axis=0, ddof=1) / math.sqrt(seeds)
    m_mi, se_mi = np.asarray(ref["mean"]), np.asarray(ref["se"])
    sig = np.sqrt(se ** 2 + se_mi ** 2) + 1e-5 * m_mi.max()
    z = (mean - m_mi) / sig
    worst = np.unravel_index(np.abs(z).argmax(), z.shape)
    assert np.abs(z).max() < 4.5, (name, worst, mean[worst], m_mi[worst], sig[worst])
    assert np.mean(z ** 2) < 1.6, (name, np.mean(z ** 2))
