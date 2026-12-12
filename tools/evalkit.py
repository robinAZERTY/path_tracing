"""Outils communs des évaluations (phase 3 : tools/denoise_eval.py ; phase 4 :
tools/diag_eval.py), déplacés de denoise_eval.py SANS changement de comportement (seul
ajout : `Ref`, `time_per_spp` et `raw_equal_time` acceptent des réglages du Renderer, par
exemple max_depth, transmis tels quels)."""
from __future__ import annotations

import statistics
import time

import numpy as np

def log(*a):
    print(*a, flush=True)


def xy_of(xyz):
    s = np.maximum(xyz.sum(-1), 1e-12)
    return np.stack([xyz[..., 0] / s, xyz[..., 1] / s], -1)


def saturation(xyz):
    """Distance de la chromaticité au blanc E (1/3, 1/3)."""
    return np.linalg.norm(xy_of(xyz) - 1.0 / 3.0, axis=-1)


def blocks(a, b=16):
    h, w = a.shape[:2]
    h, w = h - h % b, w - w % b
    return a[:h, :w].reshape(h // b, b, w // b, b, *a.shape[2:]).mean(axis=(1, 3))


def png(path, rgb_srgb_linear, exposure=1.0):
    import slangpy as spy
    from pathtracer.spectral import linear_to_srgb
    img = np.clip(np.rint(linear_to_srgb(exposure * rgb_srgb_linear) * 255), 0, 255).astype(np.uint8)
    spy.Bitmap(np.ascontiguousarray(img)).write(str(path))


def to_srgb(xyz):
    from pathtracer.spectral import XYZ_TO_SRGB_BALANCED
    return xyz @ XYZ_TO_SRGB_BALANCED.T


def project(cam, w, h, pts):
    """Coordonnées pixel (x, y) de points 3D (N, 3)."""
    pos, right, up, fwd = cam.basis(w, h)
    v = np.asarray(pts, float) - pos
    z = v @ fwd
    nx = (v @ right) / (right @ right) / z
    ny = (v @ up) / (up @ up) / z
    return np.stack([(nx + 1) * 0.5 * w, (1 - ny) * 0.5 * h], -1)


def polygon_mask(poly, w, h):
    """Masque des centres de pixels dans un polygone CONVEXE (sommets dans l'ordre)."""
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    inside = np.ones((h, w), bool)
    # orientation : celle du polygone (aire signée)
    area = sum((b[0] - a[0]) * (b[1] + a[1]) for a, b in zip(poly, np.roll(poly, -1, axis=0)))
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        c = (b[0] - a[0]) * (yy - a[1]) - (b[1] - a[1]) * (xx - a[0])
        inside &= (c <= 0) if area > 0 else (c >= 0)
    return inside


# ---------------------------------------------------------------------------
class Ref:
    """Référence brute : deux moitiés indépendantes, moyenne et variance par pixel de Y."""

    def __init__(self, scene, cam, w, h, spp, analyzer=None, polarized=False, **kw):
        from pathtracer import Renderer
        halves = []
        for seed in (1000, 2000):
            r = Renderer(scene, cam, w, h, seed=seed, polarized=polarized, analyzer=analyzer, denoise="fast", **kw)
            r.render(spp // 2)
            halves.append(r.xyz())
        self.aov = r.aov()
        self.xyz = 0.5 * (halves[0] + halves[1])
        self.var_y = 0.25 * (halves[0][..., 1] - halves[1][..., 1]) ** 2
        self.Y = self.xyz[..., 1]


def rel_mse(Y, ref: Ref, mask=None):
    e = ((Y - ref.Y) ** 2 - ref.var_y) / (ref.Y ** 2 + 1e-2)
    return float(e.mean() if mask is None else e[mask].mean())


def time_per_spp(scene, cam, w, h, polarized=False, analyzer=None, spp=32, **kw):
    """ms par spp du rendu brut (médiane de 3 passes, lancements d'1 spp comme le visualiseur)."""
    from pathtracer import Renderer
    r = Renderer(scene, cam, w, h, polarized=polarized, analyzer=analyzer, **kw)
    ts = []
    for _ in range(3):
        r.render(1, chunk=1)
        r.device.wait()
        t = time.perf_counter()
        for _ in range(spp):
            r.render(1, chunk=1)
        r.device.wait()
        ts.append((time.perf_counter() - t) / spp * 1e3)
    return statistics.median(ts)


def raw_equal_time(scene, cam, w, h, seeds, spp_targets, polarized=False, analyzer=None, **kw):
    """Accumulations brutes aux spp donnés (croissants), par graine : {spp: [xyz…]}."""
    from pathtracer import Renderer
    out = {s: [] for s in spp_targets}
    for seed in seeds:
        r = Renderer(scene, cam, w, h, seed=seed + 500, polarized=polarized, analyzer=analyzer, **kw)
        done = 0
        for s in sorted(spp_targets):
            r.render(s - done)
            done = s
            out[s].append(r.xyz())
    return out


def bias_stats(Ys, ref: Ref):
    """Biais relatif de Y par région 16 × 16 : moyenne sur les graines, z par l'erreur-type."""
    rb = blocks(ref.Y)
    d = np.stack([blocks(Y) for Y in Ys]) - rb
    m = d.mean(0)
    se = d.std(0, ddof=1) / np.sqrt(len(Ys)) + 1e-12
    ok = rb > 1e-3 * rb.max()
    rel = np.abs(m[ok] / rb[ok])
    z = np.abs(m[ok] / se[ok])
    return {"biais médian %": round(100 * float(np.median(rel)), 3),
            "biais p95 %": round(100 * float(np.percentile(rel, 95)), 3),
            "biais max %": round(100 * float(rel.max()), 3),
            "régions |z|>3 %": round(100 * float((z > 3).mean()), 1)}


# ---------------------------------------------------------------------------
# Mesures déplacées de tools/diag_eval.py (phase 4, étape 4), sans changement de comportement.
def litho_window(cam, w, h, margin=1.0):
    """Masque de l'image de la pièce (grille de pixels de la carte de hauteur, sans le cadre)."""
    from pathtracer.scenes import LITHOPHANE_DATA
    d = np.load(LITHOPHANE_DATA)
    x0, x1 = d["x"][0] + margin, d["x"][-1] - margin
    H = float(d["size"][1])
    y0, y1 = H - d["y"][-1] + margin, H - d["y"][0] - margin
    poly = project(cam, w, h, [(x0, y0, -1.5), (x1, y0, -1.5), (x1, y1, -1.5), (x0, y1, -1.5)])
    return polygon_mask(poly, w, h)


def flicker_metric(D, R, mask, block=16):
    """D, R : (T, H, W) ; renvoie F global et par région (médiane, p95)."""
    dd = np.diff(D, axis=0) - np.diff(R, axis=0)
    num = np.abs(dd).mean(0)
    den = R.mean(0)
    F = float(num[mask].mean() / den[mask].mean())
    inside = blocks(mask.astype(float), block) > 0.999
    fr = blocks(num, block)[inside] / np.maximum(blocks(den, block)[inside], 1e-20)
    return {"F": F, "F_regions_mediane": float(np.median(fr)), "F_regions_p95": float(np.percentile(fr, 95))}


def fft_windowed(img):
    hgt, wid = img.shape
    win = np.outer(np.hanning(hgt), np.hanning(wid))
    return np.fft.fftshift(np.fft.fft2((img - img.mean()) * win))


def radial_bands(shape, nb):
    hgt, wid = shape
    fy = np.fft.fftshift(np.fft.fftfreq(hgt))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(wid))[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.linspace(0, 0.5, nb + 1)
    return [(f >= edges[i]) & (f < edges[i + 1]) for i in range(nb)], edges


def cross_band(Fa, Fb, bands):
    """Σ Re(Fa · conj(Fb)) par bande radiale : sans biais pour la puissance du signal commun
    quand les bruits de a et b sont indépendants."""
    c = np.real(Fa * np.conj(Fb))
    return np.array([c[m].sum() for m in bands])


def crop_box(mask):
    ys, xs = np.nonzero(mask)
    return slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)



def glass_fringes_polar(scene, cam, w, h, ref_spp, seeds, renderer_kw=None, cache=None):
    """Verrerie, version courte de 3.4 : saturation des franges (pixels colorés et lumineux de
    la référence) et contraste de polarisation C = (I0 − I90)/(I0 + I90) derrière le filtre
    de la caméra (pixels où |C_réf| > 0,05), brut et OIDN fast à 4 spp.
    renderer_kw : réglages ajoutés aux Renderer mesurés (pas aux références) ; cache : dict où
    les références sont gardées pour être réutilisées d'un appel à l'autre."""
    from pathtracer import Renderer
    from pathtracer import polarization as P
    out = {}
    kw = renderer_kw or {}
    cache = {} if cache is None else cache
    if "ref" not in cache:
        cache["ref"] = Ref(scene, cam, w, h, ref_spp, max_depth=16)
    ref = cache["ref"]
    hi = np.quantile(ref.Y, 0.99)
    fr = (saturation(ref.xyz) > 0.06) & (ref.Y > 0.05 * hi)
    s_ref = saturation(ref.xyz)[fr].mean() if fr.any() else np.nan
    raw, dn = [], []
    for sd in seeds:
        r = Renderer(scene, cam, w, h, max_depth=16, seed=500 + sd, denoise="fast", **kw)
        r.render(4)
        raw.append(saturation(np.maximum(r.xyz(), 0))[fr].mean())
        r.denoise_now("fast")
        dn.append(saturation(np.maximum(r.denoised_xyz(), 0))[fr].mean())
        del r
    out["franges"] = {"pixels": float(fr.mean()), "saturation réf": float(s_ref),
                      "4 spp brut / réf": float(np.mean(raw) / s_ref), "4 spp OIDN fast / réf": float(np.mean(dn) / s_ref)}
    log(f"verrerie franges : {out['franges']}")
    an = {0: P.linear(0), 90: P.linear(90)}
    if "refs" not in cache:
        cache["refs"] = {k: Ref(scene, cam, w, h, ref_spp, analyzer=v, polarized=True, max_depth=16) for k, v in an.items()}
    refs = cache["refs"]

    def contrast(i0, i90):
        return (i0 - i90) / np.maximum(i0 + i90, 1e-12)

    c_ref = contrast(refs[0].Y, refs[90].Y)
    lum = (refs[0].Y + refs[90].Y) > 0.02 * np.quantile(refs[0].Y + refs[90].Y, 0.99)
    pm = lum & (np.abs(c_ref) > 0.05)
    res = {"brut": [], "OIDN fast": []}
    for sd in seeds:
        imgs = {}
        for k, v in an.items():
            r = Renderer(scene, cam, w, h, max_depth=16, seed=700 + 10 * sd + k // 90, polarized=True, analyzer=v,
                         denoise="fast", **kw)
            r.render(4)
            raw_y = r.xyz()[..., 1]
            r.denoise_now("fast")
            imgs[k] = (raw_y, r.denoised_xyz()[..., 1])
            del r
        for j, name in enumerate(("brut", "OIDN fast")):
            c = contrast(np.maximum(imgs[0][j], 0), np.maximum(imgs[90][j], 0))
            # contraste moyen dans le sens de la référence (signe de C_réf), rapporté à |C_réf|
            res[name].append(float((c[pm] * np.sign(c_ref[pm])).mean() / np.abs(c_ref[pm]).mean()))
    out["polarisation"] = {"pixels": float(pm.mean()), "|C| réf moyen": float(np.abs(c_ref[pm]).mean()) if pm.any() else None,
                           **{f"4 spp {k} / réf": float(np.mean(v)) for k, v in res.items()}}
    log(f"verrerie polarisation : {out['polarisation']}")
    return out
