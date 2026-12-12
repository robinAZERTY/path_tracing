"""Références indépendantes : Mitsuba 3 en variante spectrale polarisée.

    python tools/mitsuba_ref.py [--spp 4096] [--seeds 8] [--variant cuda_ad_spectral_polarized]
    python tools/mitsuba_ref.py --media [--spp 4096] [--seeds 8]       # milieux (phase 4)

--media : scènes de MEDIA_SCENES (diélectrique rempli d'un milieu homogène, fonction de
phase de Henyey-Greenstein), intégrateur `volpath` en `cuda_ad_spectral` NON polarisé
(`prbvolpath` refuse les variantes polarisées, sa documentation le dit ; la partie polarisée
du milieu est vérifiée par tests/test_media.py) ; écrit tests/data/mitsuba_media_ref.json
(luminance Y par région). max_depth = −1 chez Mitsuba (sans plafond), 64 sommets de surface
et diffusions sans plafond chez nous.

Rend chaque scène de SCENES avec l'intégrateur `stokes` (path tracer emboîté) et écrit
tests/data/mitsuba_ref.json : description de la scène (reconstruite par
tests/test_mitsuba_ref.py dans notre moteur), puis pour chaque région de 8 × 8 pixels la
moyenne et l'erreur-type (entre graines) de S0..S3 en luminance Y.

Choix pour que la comparaison ne porte que sur le transport polarisé :
- spectres PLATS (indices et réflectances constants, émission constante) : toutes les λ
  donnent le même résultat, les colorimétries des deux moteurs n'interviennent pas ;
- luminance Y = 0,2126 R + 0,7152 G + 0,0722 B des sorties sRGB linéaires de Mitsuba,
  divisée par celle d'un spectre plat de valeur 1 (étalonnage : environnement constant) ;
- filtre de pixel « box » (le nôtre) ; max_depth Mitsuba = le nôtre + 1 (Mitsuba compte
  la vue directe d'une source comme une profondeur) ; sources sans réflexion (bsdf noire).
Base de Stokes du capteur de Mitsuba : x = d × haut (src/integrators/stokes.cpp), la même
que la nôtre.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathtracer.materials import metal_nk  # noqa: E402

OUT = ROOT / "tests" / "data" / "mitsuba_ref.json"
OUT_MEDIA = ROOT / "tests" / "data" / "mitsuba_media_ref.json"
BLOCK = 8
# n, k de l'or à 600 nm (données du paquet : Johnson & Christy 1972), constants en λ
AU_600 = tuple(round(float(f(600.0)), 4) for f in metal_nk("Au"))


def rect(center, hu, hv, mat):
    return {"type": "rect", "center": list(center), "hu": list(hu), "hv": list(hv), "mat": mat}


def sphere(center, radius, mat):
    return {"type": "sphere", "center": list(center), "radius": radius, "mat": mat}


def _floor():
    return rect((0, 0, 0), (0, 0, 3), (3, 0, 0), {"kind": "diffuse", "rho": 0.5})    # normale +y


CAMERA = {"position": [0.0, 1.4, -4.0], "look_at": [0.0, 0.5, 0.0], "up": [0.0, 1.0, 0.0], "fov_y": 35.0}

#: Scènes (spectres plats) ; max_depth : convention du moteur (sommets qui diffusent)
SCENES = {
    "verre_or": {
        "camera": CAMERA, "size": [64, 48], "max_depth": 8,
        "objects": [
            _floor(),
            sphere((-1.5, 2.5, 1.0), 0.4, {"kind": "light", "Le": 20.0}),
            sphere((-0.6, 0.5, 0.3), 0.5, {"kind": "dielectric", "n": 1.5, "alpha": 0.0}),
            sphere((0.7, 0.5, 0.6), 0.5, {"kind": "conductor", "n": AU_600[0], "k": AU_600[1], "alpha": 0.0}),
        ]},
    # Conducteurs rugueux seulement : roughdielectric de Mitsuba n'est PAS polarisé (sa
    # documentation le dit ; il agit comme un dépolariseur) ; notre diélectrique rugueux
    # polarisé est vérifié par quadrature (test_polarization.py)
    "rugueux": {
        "camera": CAMERA, "size": [64, 48], "max_depth": 8,
        "objects": [
            _floor(),
            sphere((1.5, 2.5, 0.5), 0.4, {"kind": "light", "Le": 20.0}),
            sphere((-0.6, 0.5, 0.3), 0.5, {"kind": "conductor", "n": AU_600[0], "k": AU_600[1], "alpha": 0.3}),
            # conducteur fictif de faible k : reflet nettement polarisé (≈ 50 % par région)
            sphere((0.7, 0.5, 0.6), 0.5, {"kind": "conductor", "n": 1.8, "k": 1.2, "alpha": 0.2}),
        ]},
    # Source vue à travers un polariseur (transmission le long de hu) : lumière polarisée sur l'or et le verre
    # (ellipticité, S3 ≠ 0)
    "polariseur": {
        "camera": CAMERA, "size": [64, 48], "max_depth": 8,
        "objects": [
            _floor(),
            sphere((0.0, 2.6, 2.2), 0.5, {"kind": "light", "Le": 30.0}),
            rect((0.0, 2.0, 1.6), (1.2, 0, 0), (0, 0.6, -0.8), {"kind": "polarizer"}),
            sphere((-0.6, 0.5, 0.3), 0.5, {"kind": "conductor", "n": AU_600[0], "k": AU_600[1], "alpha": 0.0}),
            sphere((0.7, 0.5, 0.2), 0.5, {"kind": "dielectric", "n": 1.5, "alpha": 0.0}),
        ]},
}


#: Milieux (phase 4) : spectres plats ; "medium" : albédo ϖ, σt, g (Henyey-Greenstein)
MEDIA_SCENES = {
    "milieu_lisse": {
        "camera": CAMERA, "size": [64, 48], "max_depth": 64,
        "objects": [
            _floor(),
            sphere((-1.5, 2.5, 1.0), 0.4, {"kind": "light", "Le": 20.0}),
            sphere((-0.6, 0.5, 0.3), 0.5, {"kind": "dielectric", "n": 1.5, "alpha": 0.0,
                                            "medium": {"albedo": 0.9, "sigma_t": 4.0, "g": 0.7}}),
            sphere((0.7, 0.5, 0.6), 0.5, {"kind": "dielectric", "n": 1.33, "alpha": 0.0,
                                           "medium": {"albedo": 0.99, "sigma_t": 2.0, "g": -0.3}}),
        ]},
    # frontière GGX rugueuse comme la lithophanie (PLA : n = 1,46, α = 0,3, ϖ ≈ 0,97)
    "milieu_rugueux": {
        "camera": CAMERA, "size": [64, 48], "max_depth": 64,
        "objects": [
            _floor(),
            sphere((1.5, 2.5, 0.5), 0.4, {"kind": "light", "Le": 20.0}),
            sphere((-0.6, 0.5, 0.3), 0.5, {"kind": "dielectric", "n": 1.46, "alpha": 0.3,
                                            "medium": {"albedo": 0.974, "sigma_t": 3.85, "g": 0.0}}),
            sphere((0.7, 0.5, 0.6), 0.5, {"kind": "dielectric", "n": 1.5, "alpha": 0.15,
                                           "medium": {"albedo": 0.9, "sigma_t": 1.5, "g": 0.6}}),
        ]},
}


# ---------------------------------------------------------------------------
def mitsuba_scene(mi, spec, integrator=None):
    T = mi.ScalarTransform4f

    def bsdf(m):
        k = m["kind"]
        spectrum = lambda v: {"type": "spectrum", "value": float(v)}
        if k == "diffuse":
            return {"type": "diffuse", "reflectance": spectrum(m["rho"])}
        if k == "dielectric":
            if m["alpha"] > 0:
                if "polarized" in mi.variant():
                    raise ValueError("roughdielectric de Mitsuba n'est pas polarisé : pas de référence")
                return {"type": "roughdielectric", "distribution": "ggx", "alpha": m["alpha"],
                        "int_ior": m["n"], "ext_ior": 1.0}
            return {"type": "dielectric", "int_ior": m["n"], "ext_ior": 1.0}
        if k == "conductor":
            d = {"type": "conductor", "eta": spectrum(m["n"]), "k": spectrum(m["k"])}
            if m["alpha"] > 0:
                d.update(type="roughconductor", distribution="ggx", alpha=m["alpha"])
            return d
        if k == "polarizer":
            # (sin θ, cos θ, 0) = axe d'absorption (hv) ; transmission le long de hu
            return {"type": "polarizer", "theta": 0.0}
        if k == "light":
            return {"type": "diffuse", "reflectance": spectrum(0.0)}
        raise ValueError(k)

    c = spec["camera"]
    w, h = spec["size"]
    d = {"type": "scene",
         "integrator": integrator or {"type": "stokes", "integrator": {"type": "path", "max_depth": spec["max_depth"] + 1}},
         "sensor": {"type": "perspective", "fov_axis": "y", "fov": c["fov_y"],
                    "to_world": T().look_at(origin=c["position"], target=c["look_at"], up=c["up"]),
                    "sampler": {"type": "independent"},
                    "film": {"type": "hdrfilm", "width": w, "height": h, "pixel_format": "rgb",
                             "rfilter": {"type": "box"}}}}
    for i, o in enumerate(spec["objects"]):
        if o["type"] == "sphere":
            s = {"type": "sphere", "center": o["center"], "radius": o["radius"]}
        else:
            hu, hv, cen = (np.asarray(o[k], float) for k in ("hu", "hv", "center"))
            n = np.cross(hu, hv)
            n /= np.linalg.norm(n)
            m = np.eye(4)
            m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = hu, hv, n, cen
            s = {"type": "rectangle", "to_world": T(m.tolist())}
        s["bsdf"] = bsdf(o["mat"])
        if "medium" in o["mat"]:
            md = o["mat"]["medium"]
            s["interior"] = {"type": "homogeneous", "albedo": {"type": "spectrum", "value": float(md["albedo"])},
                             "sigma_t": {"type": "spectrum", "value": float(md["sigma_t"])},
                             "phase": {"type": "hg", "g": float(md["g"])}}
        if o["mat"]["kind"] == "light":
            s["emitter"] = {"type": "area", "radiance": {"type": "spectrum", "value": float(o["mat"]["Le"])}}
        d[f"obj{i}"] = s
    return mi.load_dict(d)


def luminance(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def stokes_Y(img):
    """(4, H, W) : S0..S3 en luminance à partir des 15 canaux (RGB, S0.RGB … S3.RGB)."""
    a = np.asarray(img, dtype=np.float64)
    return np.stack([luminance(a[..., 3 + 3 * i: 6 + 3 * i]) for i in range(4)])


def regions(x):
    """Moyennes par bloc de BLOCK × BLOCK pixels : (..., H, W) → (..., H/B, W/B)."""
    *lead, H, W = x.shape
    return x.reshape(*lead, H // BLOCK, BLOCK, W // BLOCK, BLOCK).mean(axis=(-1, -3))


def calibration(mi, spp):
    """Luminance Y de Mitsuba pour un spectre plat de valeur 1 (environnement constant)."""
    s = mi.load_dict({"type": "scene",
                      "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 1}},
                      "sensor": {"type": "perspective", "film": {"type": "hdrfilm", "width": 8, "height": 8,
                                                                  "pixel_format": "rgb", "rfilter": {"type": "box"}}},
                      "env": {"type": "constant", "radiance": {"type": "spectrum", "value": 1.0}}})
    return float(stokes_Y(mi.render(s, spp=spp))[0].mean())


def calibration_rgb(mi, spp):
    """Comme calibration(), sans polarisation (sortie RVB)."""
    s = mi.load_dict({"type": "scene", "integrator": {"type": "path", "max_depth": 1},
                      "sensor": {"type": "perspective", "film": {"type": "hdrfilm", "width": 8, "height": 8,
                                                                  "pixel_format": "rgb", "rfilter": {"type": "box"}}},
                      "env": {"type": "constant", "radiance": {"type": "spectrum", "value": 1.0}}})
    return float(luminance(np.asarray(mi.render(s, spp=spp), np.float64)).mean())


def main_media(a, mi):
    mi.set_variant("cuda_ad_spectral")
    cal = calibration_rgb(mi, 4096)
    print(f"Mitsuba {mi.__version__}, cuda_ad_spectral, volpath ; étalonnage Y(spectre plat 1) = {cal:.6f}")
    out = {"mitsuba": mi.__version__, "variant": "cuda_ad_spectral", "integrator": "volpath",
           "spp_per_seed": a.spp, "seeds": a.seeds, "block": BLOCK, "calibration_Y": cal,
           "date": time.strftime("%Y-%m-%d"), "scenes": {}}
    for name, spec in MEDIA_SCENES.items():
        t = time.perf_counter()
        sc = mitsuba_scene(mi, spec, {"type": "volpath", "max_depth": -1})
        per_seed = np.stack([regions(luminance(np.asarray(mi.render(sc, seed=s, spp=a.spp), np.float64)) / cal)
                             for s in range(a.seeds)])
        mean = per_seed.mean(axis=0)
        se = per_seed.std(axis=0, ddof=1) / math.sqrt(a.seeds)
        out["scenes"][name] = {"spec": spec, "mean": mean.tolist(), "se": se.tolist()}
        print(f"{name:14s} {time.perf_counter() - t:6.1f} s   Y moyen {mean.mean():.4f}, "
              f"erreur-type relative médiane {np.median(se / np.maximum(mean, 1e-9)):.2e}", flush=True)
    OUT_MEDIA.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("écrit :", OUT_MEDIA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=4096, help="échantillons par pixel et par graine")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--variant", default="cuda_ad_spectral_polarized")
    ap.add_argument("--media", action="store_true", help="milieux (phase 4), volpath non polarisé")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import mitsuba as mi
    if a.media:
        return main_media(a, mi)
    mi.set_variant(a.variant)
    cal = calibration(mi, 4096)
    print(f"Mitsuba {mi.__version__}, {a.variant} ; étalonnage Y(spectre plat 1) = {cal:.6f}")
    out = {"mitsuba": mi.__version__, "variant": a.variant, "spp_per_seed": a.spp, "seeds": a.seeds,
           "block": BLOCK, "calibration_Y": cal, "date": time.strftime("%Y-%m-%d"), "scenes": {}}
    for name, spec in SCENES.items():
        t = time.perf_counter()
        sc = mitsuba_scene(mi, spec)
        per_seed = np.stack([regions(stokes_Y(mi.render(sc, seed=s, spp=a.spp)) / cal) for s in range(a.seeds)])
        mean = per_seed.mean(axis=0)
        se = per_seed.std(axis=0, ddof=1) / math.sqrt(a.seeds)
        out["scenes"][name] = {"spec": spec, "mean": mean.tolist(), "se": se.tolist()}
        print(f"{name:12s} {time.perf_counter() - t:6.1f} s   S0 moyen {mean[0].mean():.4f}, "
              f"|S1|,|S2|,|S3| max {np.abs(mean[1]).max():.4f} {np.abs(mean[2]).max():.4f} {np.abs(mean[3]).max():.4f}",
              flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("écrit :", OUT)


if __name__ == "__main__":
    main()
