"""Mesures du régime temporel (itération 3, étapes 1 et 2) : le long d'une trajectoire
scriptée (`lateral_pan`), chaque variante est comparée image par image à une référence rendue
à chaque position de la caméra.

    python tools/temporal_eval.py [--scenes demo vitrine verrerie] [--frames 48] [--spp 2]
                                  [--ref-spp 256] [--seeds 2] [--width 1280 --height 720]
                                  [--variants ...] [--out renders/iter3_temporal.json]

Étape 2 (`--variants` « historique (surface) » « historique » « à trous (surface) »
« à trous », `--out renders/iter3_verre.json`) : « (surface) » = reprojection de l'étape 1
(through_glass=False) ; les autres variantes suivent la chaîne spéculaire (défaut).

Variantes : brut (accumulation remise à zéro à chaque image, comme le visualiseur des phases
1 à 4), OIDN fast sur l'image seule (idem, débruitée), historique seul, à trous, OIDN fast sur
l'historique (avec et sans les AOV du G-buffer), à trous + écrêtage k = 4.

Grandeurs (sur Y, images d'échauffement exclues) :
- ms par image : temps mur d'une image (rendu + passes + attente du GPU), médiane ;
- F : scintillement (tools/evalkit.flicker_metric, même métrique que l'itération 2) ;
- énergie : Y moyen / Y moyen de la référence ;
- erreur RMS relative : √(Σ (D − R)² / Σ R²) sur toutes les images ;
- biais par région : médiane, sur les blocs 16 × 16, de |moyenne temporelle D − R| / R ;
- découvert : erreur RMS relative sur les pixels dont l'historique vient d'être rejeté ;
- verre : erreur RMS relative sur les pixels dont le premier impact est un diélectrique
  (étape 1 : la reprojection y suit la surface, pas l'image réfractée) ;
- chaîne, réfraction / réflexion : mêmes erreurs sur les pixels dont le G-buffer suit une
  chaîne spéculaire (étape 2), selon que la première interface transmet ou réfléchit ; masques
  calculés une fois par scène (G-buffer avec chaîne), identiques pour toutes les variantes.
La référence a son propre bruit (ref-spp) : il entre dans les erreurs de toutes les variantes.

Erreur de reprojection seule (`--reproj`, étape 2) : l'erreur ci-dessus mêle bruit et
décalage de l'historique ; or la reprojection bilinéaire de la surface moyenne 4 voisins à
chaque image (flou, variance réduite) quand la recherche lit un seul pixel. Pour isoler le
décalage : la RÉFÉRENCE de la position i − 1 est mise dans l'historique (poids 1e6), la
caméra passe en i, et l'historique reprojeté est comparé à la référence de la position i, sur
les pixels à chaîne (réfraction, réflexion) qui gardent leur historique avec les deux
méthodes ; on donne aussi la part des pixels qui le gardent.
Sortie : `--out` (défaut renders/iter3_temporal.json) + une image PNG par variante, à
mi-parcours.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import slangpy as spy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from camera_path import lateral_pan  # noqa: E402
from evalkit import blocks, flicker_metric, log  # noqa: E402
from power import battery_status, require_mains  # noqa: E402

from pathtracer import Renderer  # noqa: E402
from pathtracer.materials import DIELECTRIC, FLAG_FILM, THIN_SHEET  # noqa: E402
from pathtracer.scenes import SCENES, VIEW_DEFAULTS, iridescence  # noqa: E402

# itération 3, étape 3 : même scène sans film (coût et effet des couches minces)
SCENES = dict(SCENES, **{"irisations-sans-film": lambda: iridescence(films=False)})
VIEW_DEFAULTS = dict(VIEW_DEFAULTS, **{"irisations-sans-film": VIEW_DEFAULTS["irisations"]})
from pathtracer.temporal import TemporalFilter  # noqa: E402

OUT = ROOT / "renders" / "iter3_temporal.json"
VARIANTS = {
    "brut": None,
    "OIDN fast seul": None,
    "historique": dict(spatial=None),
    "à trous": dict(spatial="atrous"),
    "OIDN fast sur l'historique": dict(spatial="oidn"),
    "OIDN fast sur l'historique, sans AOV": dict(spatial="oidn", oidn_aux=False),
    "à trous + écrêtage k=4": dict(spatial="atrous", clamp=4.0),
    "historique (surface)": dict(spatial=None, through_glass=False),
    "à trous (surface)": dict(spatial="atrous", through_glass=False),
    # itération 3, étape 3 : réglages du Renderer (clé "renderer")
    "à trous, sans ombres à travers les bulles": dict(spatial="atrous", renderer=dict(sheet_shadows=False)),
    "à trous, polarisé": dict(spatial="atrous", renderer=dict(polarized=True)),
}
STEP1 = ["brut", "OIDN fast seul", "historique", "à trous", "OIDN fast sur l'historique",
         "OIDN fast sur l'historique, sans AOV", "à trous + écrêtage k=4"]


def chain_masks(scene, cams, w, h, depth):
    """Masques (T, H, W) des pixels à chaîne spéculaire : première interface transmise
    (« réfraction ») ou réfléchie (« réflexion ») ; clé décodée comme shaders/temporal.slang."""
    r = Renderer(scene, cams[0], w, h, max_depth=depth, seed=1)
    tf = TemporalFilter(r, spatial=None, through_glass=True)
    refr, refl = [], []
    for cam in cams:
        enc = r.device.create_command_encoder()
        enc = tf.step(enc, cam, 1, moving=True)
        r.device.submit_command_buffer(enc.finish())
        r.device.wait()
        key, mat = tf.read("vnrm")[..., 3], tf.read("gnrm")[..., 3]
        chain = key != mat
        sig = np.where(key >= 0, np.floor(key / 256), np.floor((-1 - key) / 256)).astype(np.int64)
        first_t = ((sig // 16) & 1) == 1
        refr.append(chain & first_t)
        refl.append(chain & ~first_t)
    return np.stack(refr), np.stack(refl)


def references(scene, cams, w, h, spp, depth, seed=90_000):
    r = Renderer(scene, cams[0], w, h, max_depth=depth, seed=seed)
    out = []
    for cam in cams:
        r.camera = cam
        r.reset(seed=r.seed + 1)
        r.render(spp)
        out.append(r.xyz()[..., 1].astype(np.float32))
    return np.stack(out)


def run_variant(name, kw, scene, cams, w, h, spp, depth, seed):
    """Images Y (T, H, W), ms par image, masques (découvert, verre) par image."""
    denoise = "fast" if name == "OIDN fast seul" else None
    kw = None if kw is None else dict(kw)
    rkw = {} if kw is None else kw.pop("renderer", {})
    r = Renderer(scene, cams[0], w, h, max_depth=depth, seed=seed, denoise=denoise, **rkw)
    tf = TemporalFilter(r, **kw) if kw is not None else None
    mats = r.compiled.materials
    glass_ids = np.flatnonzero(mats["kind"] == DIELECTRIC)
    # pixels dont le premier impact porte une couche mince (masque « film », étape 3)
    film_ids = np.flatnonzero(((mats["flags"] & FLAG_FILM) != 0) | (mats["kind"] == THIN_SHEET))
    Ys, ms, disocc, glass, last_png = [], [], [], [], None
    for i, cam in enumerate(cams):
        r.device.wait()
        t0 = time.perf_counter()
        if tf is None:
            r.camera = cam
            r.reset(seed=seed + 7 * i + 1)
            r.render(spp, chunk=spp)
            if denoise:
                r.denoise_now("fast")
            r.device.wait()
            ms.append((time.perf_counter() - t0) * 1e3)
            Ys.append((r.denoised_xyz() if denoise else r.xyz())[..., 1].astype(np.float32))
            disocc.append(None)
            glass.append(None)
        else:
            enc = r.device.create_command_encoder()
            enc = tf.step(enc, cam, spp, moving=True)
            tf.compose(enc)
            r.device.submit_command_buffer(enc.finish())
            r.device.wait()
            ms.append((time.perf_counter() - t0) * 1e3)
            Ys.append(tf.filtered_xyz()[..., 1].astype(np.float32))
            disocc.append(tf.read("hist")[..., 3] <= spp + 0.5)
            gm = tf.read("gnrm")[..., 3]
            glass.append((np.isin(gm, glass_ids), np.isin(gm, film_ids)))
        if i == len(cams) // 2:
            if tf is None:
                r.tonemap(source="denoised" if denoise else "raw")
            last_png = r.output.to_numpy()[..., :3].copy()
    return np.stack(Ys), ms, disocc, glass, last_png


def reprojection(scene, cams, R, w, h, depth, masks, pairs, ref_spp, hops=1):
    """Erreur de reprojection seule (voir l'en-tête), surface contre chaîne ; plancher : écart
    entre deux références indépendantes à la même position (reprojection parfaite) ;
    « sans reprojection » : référence i − hops lue au même pixel. `hops` : images enchaînées
    entre l'injection (position i − hops) et la comparaison (position i) : l'erreur accumulée
    (traînée) au lieu de celle d'un seul pas."""
    big = 1e6
    kept, Y = {}, {}
    for tg in (False, True):
        r = Renderer(scene, cams[0], w, h, max_depth=depth, seed=1)
        tf = TemporalFilter(r, n_max=None, spatial=None, through_glass=tg)
        ks, ys = [], []
        for i in pairs:
            seq = [(cams[i - hops], "g")] + [(cams[j], "i" if j == i - hops + 1 else "") for j in range(i - hops + 1, i + 1)]
            for cam, what in seq:
                inj = what == "g"
                if what == "i":
                    y = np.repeat(R[i - hops][..., None].astype(np.float64), 3, -1)
                    last = 1 - tf.cur
                    tf.hist[last].copy_from_numpy(np.ascontiguousarray(
                        np.concatenate([y * big, np.full((h, w, 1), big)], -1), dtype=np.float32))
                    r.device.wait()
                    tf.has_history = True
                enc = r.device.create_command_encoder()
                enc = tf.step(enc, cam, 1, moving=True)
                r.device.submit_command_buffer(enc.finish())
                r.device.wait()
                if inj:
                    tf.has_history = False          # image suivante : seulement la référence injectée
            hst = tf.read("hist")
            ks.append(hst[..., 3] > big / 2)
            ys.append((hst[..., 1] / hst[..., 3]).astype(np.float32))
        kept[tg], Y[tg] = np.stack(ks), np.stack(ys)
    Rr = np.stack([R[i] for i in pairs])
    R2 = references(scene, [cams[i] for i in pairs], w, h, ref_spp, depth, seed=50_000)
    Rp = np.stack([R[i - hops] for i in pairs])
    out = {}
    for name, m in zip(("réfraction", "réflexion"), masks):
        m = np.stack([m[i] for i in pairs])
        if not m.any():
            continue
        both = m & kept[False] & kept[True]
        for tg, lab in ((False, "surface"), (True, "chaîne")):
            out[f"{name}, {lab} : gardés %"] = round(100 * float((m & kept[tg]).sum() / m.sum()), 1)
            e = rel_rms(Y[tg], Rr, both) if both.any() else None
            out[f"{name}, {lab} : erreur"] = None if e is None else round(e, 4)
        out[f"{name}, plancher (2 références)"] = round(rel_rms(R2, Rr, both), 4) if both.any() else None
        out[f"{name}, sans reprojection"] = round(rel_rms(Rp, Rr, both), 4) if both.any() else None
        # pixels sans historique côté surface (rejetés) mais retrouvés par la chaîne
        e = rel_rms(Y[True], Rr, m & kept[True] & ~kept[False])
        out[f"{name}, chaîne seule : erreur"] = None if e is None else round(e, 4)
    return out


def rel_rms(D, R, mask=None):
    if mask is not None:
        D, R = D[mask], R[mask]
    den = float((R.astype(np.float64) ** 2).sum())
    return float(np.sqrt(((D.astype(np.float64) - R) ** 2).sum() / den)) if den > 0 else None


def metrics(D, R, ms, disocc, glass, warm, masks):
    D, R = D[warm:], R[warm:]
    full = np.ones(D.shape[1:], bool)
    fl = flicker_metric(D, R, full)
    Dm, Rm = blocks(D.mean(0)), blocks(R.mean(0))
    ok = Rm > 1e-3 * Rm.max()
    out = {"ms par image (médiane)": round(statistics.median(ms[warm:]), 2),
           "F": round(fl["F"], 3), "F régions (médiane)": round(fl["F_regions_mediane"], 3),
           "énergie": round(float(D.mean() / R.mean()), 4),
           "erreur RMS relative": round(rel_rms(D, R), 4),
           "biais par région (médiane) %": round(100 * float(np.median(np.abs(Dm[ok] - Rm[ok]) / Rm[ok])), 2)}
    if disocc[0] is not None:
        m = np.stack(disocc[warm:])
        g = np.stack([x[0] for x in glass[warm:]])
        fm = np.stack([x[1] for x in glass[warm:]])
        out["pixels découverts %"] = round(100 * float(m.mean()), 2)
        if fm.any():
            out["pixels film %"] = round(100 * float(fm.mean()), 2)
            out["erreur RMS relative, film"] = round(rel_rms(D, R, fm), 4)
            out["énergie, film"] = round(float(D[fm].mean() / R[fm].mean()), 4)
        e = rel_rms(D, R, m) if m.any() else None
        out["erreur RMS relative, découverts"] = None if e is None else round(e, 4)
        e = rel_rms(D, R, g) if g.any() else None
        out["erreur RMS relative, verre"] = None if e is None else round(e, 4)
    for name, m in zip(("chaîne, réfraction", "chaîne, réflexion"), masks):
        m = m[warm:]
        out[f"pixels {name} %"] = round(100 * float(m.mean()), 2)
        e = rel_rms(D, R, m) if m.any() else None
        out[f"erreur RMS relative, {name}"] = None if e is None else round(e, 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["demo", "vitrine", "verrerie"])
    ap.add_argument("--variants", nargs="*", default=STEP1, choices=list(VARIANTS))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--reproj", type=int, nargs="*", default=None,
                    help="erreur de reprojection seule (étape 2), pour chaque nombre d'images enchaînées donné (défaut 1)")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--spp", type=int, default=2)
    ap.add_argument("--ref-spp", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--force", action="store_true", help="mesurer même sur batterie")
    a = ap.parse_args()
    require_mains(a.force)
    sys.stdout.reconfigure(encoding="utf-8")
    w, h = a.width, a.height
    res = {"réglages": {"taille": [w, h], "images": a.frames, "échauffement": a.warm, "spp par image": a.spp,
                        "spp de la référence": a.ref_spp, "graines": a.seeds, "BatteryStatus": battery_status()}}
    for sname in a.scenes:
        scene, cam = SCENES[sname]()
        depth = VIEW_DEFAULTS.get(sname, {}).get("max_depth", 8)
        cams = lateral_pan(cam, n=a.frames)
        t0 = time.perf_counter()
        R = references(scene, cams, w, h, a.ref_spp, depth)
        log(f"{sname} : références en {time.perf_counter() - t0:.0f} s")
        masks = chain_masks(scene, cams, w, h, depth)
        res[sname] = {"rebonds": depth}
        for hops in ([] if a.reproj is None else (a.reproj or [1])):
            pairs = list(range(max(a.warm, hops), a.frames, 4))
            rp = reprojection(scene, cams, R, w, h, depth, masks, pairs, a.ref_spp, hops)
            res[sname][f"reprojection seule, {hops} image(s)"] = rp
            log(f"{sname:9s} reprojection seule, {hops} image(s) : " + "  ".join(f"{k} {v}" for k, v in rp.items()))
            a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        for vname in a.variants:
            per_seed = []
            for k in range(a.seeds):
                D, ms, disocc, glass, img = run_variant(vname, VARIANTS[vname], scene, cams, w, h, a.spp, depth,
                                                         seed=1000 * (k + 1))
                per_seed.append(metrics(D, R, ms, disocc, glass, a.warm, masks))
                if k == 0 and img is not None:
                    tag = (vname.replace(" ", "_").replace(",", "").replace("'", "").replace("=", "")
                           .replace("(", "").replace(")", ""))
                    path = ROOT / "renders" / f"iter3_{sname}_{tag}.png"
                    spy.Bitmap(np.ascontiguousarray(np.clip(np.rint(img * 255), 0, 255).astype(np.uint8))).write(str(path))
            keys = per_seed[0].keys()
            avg = {}
            for key in keys:
                vals = [p[key] for p in per_seed if p[key] is not None]
                avg[key] = round(float(np.mean(vals)), 4) if vals else None
                if len(vals) > 1 and key in ("F", "erreur RMS relative", "énergie"):
                    avg[key + " (écart entre graines)"] = round(float(np.ptp(vals)), 4)
            res[sname][vname] = avg
            log(f"{sname:9s} {vname:38s} " + "  ".join(f"{k} {v}" for k, v in avg.items() if "écart" not in k))
            a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"→ {a.out}")


if __name__ == "__main__":
    main()
