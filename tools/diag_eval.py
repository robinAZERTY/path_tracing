"""Diagnostic du bruit avant tout choix d'outil (phase 4, étape 3), hors de la suite de tests.

    python tools/diag_eval.py --study parts|nee|flicker|sharpness|timing|others|all
                              [--seeds 8] [--width 320 --height 180] [--force]

Études (sorties : renders/phase4_diag.json, fusionné étude par étude ; images renders/phase4_*) :
- parts     : découpe du bruit de la lithophanie (N = 10, 50, 200 ; « dos » et « pourtour »)
              par les oracles de pathtracer/diag.py. Mesure : variance PAR ÉCHANTILLON de Y
              (variance entre graines d'une image à S spp, × S), relative (÷ Y²), moyennée sur
              la fenêtre de l'image de la pièce, et médiane des rapports par région 16 × 16.
              Chaque oracle seul, puis séquence emboîtée λ → + sources → + volume ; volume :
              K = 4, 16, 64 et extrapolation V(K) = a + b/K. Coût par spp (secteur seulement) et
              efficacité à temps égal 1/(V·t), pour information.
- nee       : rayons d'ombre tirés / visibles et Y apporté par classe de face.
- flicker   : scintillement le long de tools/camera_path.py (60 images, remise à zéro à
              chaque image, 1 et 4 spp) : F = moyenne |(D_t − D_{t−1}) − (R_t − R_{t−1})| /
              moyenne R (R_t : références par image), brut et OIDN « fast ».
- sharpness : netteté de la photo après OIDN : rapport des spectres de puissance radiaux de Y
              (débruité / référence) par bande, énergie du gradient, écart par bande ; fast et
              high, 1, 4, 16 spp, avec et sans AOV ; relief côté caméra et côté lumière.
- timing    : temps par image en 720p et 1080p (1 et 4 spp, avec et sans OIDN fast).
- others    : versions courtes sur « intérieur » et « verrerie ».
Les mesures de vitesse exigent le secteur (tools/power.py) : sinon elles sont omises.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evalkit import (Ref, blocks, cross_band, crop_box, flicker_metric, fft_windowed, glass_fringes_polar,  # noqa: E402
                     litho_window, log, polygon_mask, project, radial_bands, saturation)
_fft, _bands = fft_windowed, radial_bands          # anciens noms
import power  # noqa: E402

OUT = ROOT / "renders"
JSON = OUT / "phase4_diag.json"
CONFIGS = (("dos", 10), ("dos", 50), ("dos", 200), ("pourtour", 10), ("pourtour", 50), ("pourtour", 200))
DEPTH = 32


def save(key, value):
    old = json.loads(JSON.read_text(encoding="utf-8")) if JSON.exists() else {}
    old[key] = value
    JSON.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")


def litho(layout="dos", n=50, **kw):
    from pathtracer import scenes
    return scenes.lithophane(n_leds=n, layout=layout, **kw)



def timed(fn, device, on_mains):
    device.wait()
    t = time.perf_counter()
    fn()
    device.wait()
    return (time.perf_counter() - t) if on_mains else None


# ---------------------------------------------------------------------------
def per_sample_variance(r, mode, seeds, spp, mask, on_mains):
    """Images Y par graine ; variance par échantillon relative (fenêtre) et par région."""
    Ys, ts = [], []
    r.reset(seed=999)
    r.render_diag(1, **mode)                         # compilation, préchauffage
    for s in seeds:
        r.reset(seed=s)
        t = timed(lambda: r.render_diag(spp, **mode), r.device, on_mains)
        ts.append(t)
        Ys.append(r.xyz()[..., 1])
    Y = np.array(Ys)
    m = Y.mean(0)
    v = Y.var(0, ddof=1) * spp                        # variance d'un échantillon
    mb = blocks(m)
    inside = blocks(mask.astype(float)) > 0.999
    rel_region = blocks(v)[inside] / np.maximum(mb[inside] ** 2, 1e-20)
    rel = float(v[mask].mean() / m[mask].mean() ** 2)
    t_spp = statistics.median(ts) / spp if on_mains else None
    return {"V": rel, "V_regions": rel_region, "Y": float(m[mask].mean()), "t_spp": t_spp}


def study_parts(a, on_mains):
    from pathtracer.diag import DiagRenderer
    w, h = a.width, a.height
    seeds = list(range(1, a.seeds + 1))
    res = {}
    for layout, n in CONFIGS:
        scene, cam = litho(layout, n)
        mask = litho_window(cam, w, h)
        r = DiagRenderer(scene, cam, w, h, max_depth=DEPTH)
        heavy = n >= 200
        modes = {
            "base": ({}, 16),
            "λ16": (dict(lam_passes=4), 8),
            "λ sources": (dict(lam_source=True), 16),
            "toutes sources": (dict(all_lights=True), 4 if heavy else 8),
            "volume K=4": (dict(split=4), 8),
            "volume K=16": (dict(split=16), 4),
            "volume K=64": (dict(split=64), 2),
            "λ16 + sources": (dict(lam_passes=4, all_lights=True), 2 if heavy else 4),
            "λ16 + sources + volume K=8": (dict(lam_passes=4, all_lights=True, split=8), 1 if heavy else 2),
        }
        out = {}
        for name, (mode, spp) in modes.items():
            t0 = time.perf_counter()
            st = per_sample_variance(r, mode, seeds, spp, mask, on_mains)
            out[name] = st
            log(f"  {layout} N={n:3d} {name:28s} V {st['V']:.4g}  Y {st['Y']:.4f}"
                + (f"  {st['t_spp'] * 1e3:8.2f} ms/spp" if st["t_spp"] else "") + f"  ({time.perf_counter() - t0:.0f} s)")
        V0 = out["base"]["V"]
        reg0 = out["base"]["V_regions"]
        summary = {}
        for name, st in out.items():
            e = {"V_relative": st["V"], "rapport_a_base": st["V"] / V0,
                 "rapport_regions_mediane": float(np.median(st["V_regions"] / reg0)),
                 "rapport_regions_q25_q75": [float(np.percentile(st["V_regions"] / reg0, q)) for q in (25, 75)],
                 "Y": st["Y"]}
            if st["t_spp"]:
                e["ms_par_spp"] = st["t_spp"] * 1e3
                e["efficacite_relative"] = (V0 * out["base"]["t_spp"]) / (st["V"] * st["t_spp"])
            summary[name] = e
        # volume : V(K) = a + b/K (moindres carrés sur K = 1, 4, 16, 64)
        Ks = np.array([1.0, 4.0, 16.0, 64.0])
        Vs = np.array([out[k]["V"] for k in ("base", "volume K=4", "volume K=16", "volume K=64")])
        A = np.stack([np.ones(4), 1.0 / Ks], 1)
        (ca, cb), *_ = np.linalg.lstsq(A, Vs, rcond=None)
        V1, V2 = out["λ16"]["V"], out["λ16 + sources"]["V"]
        V3 = out["λ16 + sources + volume K=8"]["V"]
        V3inf = (8 * V3 - V2) / 7                       # même forme a + b/K, K = 1 et 8
        summary["découpe"] = {
            "seul : λ (16 λ)": 1 - V1 / V0,
            "seul : λ selon les sources": 1 - out["λ sources"]["V"] / V0,
            "seul : choix des sources": 1 - out["toutes sources"]["V"] / V0,
            "seul : marche après la 1re diffusion (K→∞)": float(cb / (ca + cb)),
            "volume a, b (V = a + b/K)": [float(ca), float(cb)],
            "emboîté : λ": 1 - V1 / V0,
            "emboîté : + sources": (V1 - V2) / V0,
            "emboîté : + volume (K=8)": (V2 - V3) / V0,
            "emboîté : + volume (K→∞, extrapolé)": (V2 - V3inf) / V0,
            "emboîté : reste (K→∞)": V3inf / V0,
        }
        res[f"{layout} N={n}"] = summary
        log(f"{layout} N={n} : " + ", ".join(f"{k} {v:.3f}" for k, v in summary["découpe"].items()
                                               if isinstance(v, float)))
        save("parts", {"taille": [w, h], "graines": len(seeds), **res})
        del r
    return res


# ---------------------------------------------------------------------------
def study_nee(a, on_mains):
    from pathtracer.diag import DiagRenderer
    res = {}
    for layout, n in CONFIGS:
        scene, cam = litho(layout, n)
        r = DiagRenderer(scene, cam, a.width, a.height, max_depth=DEPTH, seed=3)
        r.render_diag(32, count=True)
        c = r.nee_counts()
        c["Y image"] = float(r.xyz()[..., 1].mean())
        res[f"{layout} N={n}"] = c
        log(f"{layout} N={n}: " + "; ".join(f"{k} : {v['tires']:.3f} tirés, {v['visibles']:.3f} visibles, Y {v['Y']:.4f}"
                                             for k, v in c.items() if isinstance(v, dict)))
    save("nee", res)
    return res


# ---------------------------------------------------------------------------

def path_frames(scene, cams, w, h, spp, seed0, denoise=None):
    return path_frames_depth(scene, cams, w, h, spp, seed0, DEPTH, denoise)


def study_flicker(a, on_mains):
    from camera_path import lateral_pan
    w, h = a.width, a.height
    res = {}
    for layout, n in (("dos", 50), ("pourtour", 50)):
        scene, cam = litho(layout, n)
        cams = lateral_pan(cam, n=a.frames)
        R, _ = path_frames(scene, cams, w, h, a.ref_spp, 50_000)
        mask = litho_window(cam, w, h, margin=6.0)          # marge : la fenêtre bouge un peu
        e = {"spp_reference": a.ref_spp, "images": len(cams)}
        for spp in (1, 4):
            D, Dd = path_frames(scene, cams, w, h, spp, 1000 * spp, denoise="fast")
            e[f"{spp} spp brut"] = flicker_metric(D, R, mask)
            e[f"{spp} spp OIDN fast"] = flicker_metric(Dd, R, mask)
            log(f"{layout} N={n} {spp} spp : F brut {e[f'{spp} spp brut']['F']:.3f}, OIDN fast {e[f'{spp} spp OIDN fast']['F']:.3f}")
        res[f"{layout} N={n}"] = e
        save("flicker", {"taille": [w, h], **res})
    return res


# ---------------------------------------------------------------------------
def study_sharpness(a, on_mains):
    """Netteté après OIDN, sans que le bruit de la référence ne fausse la mesure : référence
    en deux moitiés indépendantes R1, R2 ; puissance du signal par bande = Σ Re(F_R1 F_R2*)
    (interspectre, sans biais) ; transfert du débruiteur H = Σ Re(F_D F_R*) / Σ Re(F_R1 F_R2*)
    (le bruit de D est indépendant de R) : 1 = détail conservé, 0 = effacé. Puissance
    propre de D par bande / signal : > H² si du bruit ou des artefacts restent."""
    from pathtracer import Renderer
    w, h = a.width, a.height
    nb = 10
    res = {}
    for relief in ("camera", "lumiere"):
        scene, cam = litho("dos", 50, relief=relief)
        mask = litho_window(cam, w, h, margin=4.0)
        sy, sx = crop_box(mask)
        halves = []
        for seed in (7, 8):
            ref = Renderer(scene, cam, w, h, max_depth=DEPTH, seed=seed)
            ref.render(a.ref_spp // 2)
            halves.append(ref.xyz()[..., 1][sy, sx])
            del ref
        F1, F2 = _fft(halves[0]), _fft(halves[1])
        FR = 0.5 * (F1 + F2)
        bands, edges = _bands(halves[0].shape, nb)
        S = cross_band(F1, F2, bands)                        # puissance du signal
        e = {"spp_reference": a.ref_spp, "bandes_cycles_par_pixel": edges.tolist(),
             "signal_relatif_a_la_bande_1": (S / S[0]).tolist(),
             "bruit_reference_sur_signal": (cross_band(F1 - F2, F1 - F2, bands) / 4 / np.maximum(S, 1e-30)).tolist(),
             "configs": {}}
        log(f"{relief} : signal par bande / bande 1 : " + " ".join(f"{v:.3g}" for v in S / S[0]))
        for spp in (1, 4, 16):
            r = Renderer(scene, cam, w, h, max_depth=DEPTH, seed=100 + spp, denoise="fast")
            r.render(spp)
            for q in ("fast", "high"):
                for aux in (True, False):
                    r.denoise_now(q, aux=aux)
                    D = r.denoised_xyz()[..., 1][sy, sx]
                    FD = _fft(D)
                    H = cross_band(FD, FR, bands) / S
                    P = cross_band(FD, FD, bands) / S
                    key = f"{spp} spp {q} {'AOV' if aux else 'sans AOV'}"
                    e["configs"][key] = {"transfert_H": H.tolist(), "puissance_D_sur_signal": P.tolist(),
                                         "Y_moyen_rapport": float(D.mean() / (0.5 * (halves[0] + halves[1])).mean())}
                    log(f"{relief} {key:22s} H (bandes 1..{nb}) " + " ".join(f"{v:5.2f}" for v in H)
                        + f"  | P/S bande 5 {P[4]:.2f}")
            del r
        res[f"relief côté {relief}"] = e
        save("sharpness", {"taille": [w, h], **res})
    return res


# ---------------------------------------------------------------------------
def study_timing(a, on_mains):
    from pathtracer import Renderer
    if not on_mains:
        log("timing : sur batterie, omis")
        return None
    res = {}
    for layout, n in (("dos", 50), ("pourtour", 200)):
        scene, cam = litho(layout, n)
        for (w, h) in ((1280, 720), (1920, 1080)):
            r = Renderer(scene, cam, w, h, max_depth=DEPTH, denoise="fast")
            raw = Renderer(scene, cam, w, h, max_depth=DEPTH)
            e = {}
            for spp in (1, 4):
                ts, tsd = [], []
                for _ in range(a.repeats + 1):
                    raw.reset()
                    ts.append(timed(lambda: raw.render(spp, chunk=spp), raw.device, True))
                    r.reset()
                    t = timed(lambda: r.render(spp, chunk=spp), r.device, True)
                    tsd.append(t * 1e3 + r.denoise_now("fast")["total"])
                e[f"{spp} spp brut (ms)"] = statistics.median(ts[1:]) * 1e3
                e[f"{spp} spp + OIDN fast (ms)"] = statistics.median(tsd[1:])
            res[f"{layout} N={n} {w}x{h}"] = e
            log(f"{layout} N={n} {w}x{h} : " + ", ".join(f"{k} {v:.1f}" for k, v in e.items()))
            del r, raw
    save("timing", res)
    return res


# ---------------------------------------------------------------------------
def study_others(a, on_mains):
    from camera_path import lateral_pan
    from pathtracer import scenes
    from pathtracer.diag import DiagRenderer
    w, h = a.width, a.height
    seeds = list(range(1, a.seeds + 1))
    res = {}
    s, cam = scenes.interior()
    mask = np.ones((h, w), bool)
    r = DiagRenderer(s, cam, w, h, max_depth=12)
    e = {}
    for name, (mode, spp) in {"base": ({}, 16), "λ sources": (dict(lam_source=True), 16),
                              "toutes sources": (dict(all_lights=True), 2)}.items():
        st = per_sample_variance(r, mode, seeds, spp, mask, on_mains)
        e[name] = {"V_relative": st["V"], "Y": st["Y"], "ms_par_spp": st["t_spp"] and st["t_spp"] * 1e3,
                   "V_regions": st["V_regions"]}
        log(f"intérieur {name:16s} V {st['V']:.4g}  Y {st['Y']:.4f}")
    ok = np.isfinite(e["base"]["V_regions"]) & (e["base"]["V_regions"] > 0)
    for k in ("λ sources", "toutes sources"):
        e[k]["rapport_a_base"] = e[k]["V_relative"] / e["base"]["V_relative"]
        e[k]["rapport_regions_mediane"] = float(np.median(e[k]["V_regions"][ok] / e["base"]["V_regions"][ok]))
        log(f"intérieur {k} : rapport global {e[k]['rapport_a_base']:.3f}, médiane par région {e[k]['rapport_regions_mediane']:.3f}")
    for k in ("base", "λ sources", "toutes sources"):
        e[k].pop("V_regions")
    del r
    cams = lateral_pan(cam, n=max(20, a.frames // 3), amplitude=0.03)
    R, _ = path_frames_depth(s, cams, w, h, a.ref_spp // 4, 50_000, 12)
    D, Dd = path_frames_depth(s, cams, w, h, 4, 4000, 12, denoise="fast")
    e["scintillement 4 spp brut"] = flicker_metric(D, R, mask)
    e["scintillement 4 spp OIDN fast"] = flicker_metric(Dd, R, mask)
    log(f"intérieur : F brut {e['scintillement 4 spp brut']['F']:.3f}, OIDN {e['scintillement 4 spp OIDN fast']['F']:.3f}")
    res["intérieur"] = e

    s, cam = scenes.glassware()
    r = DiagRenderer(s, cam, w, h, max_depth=16)
    e = {}
    for name, (mode, spp) in {"base": ({}, 16), "λ sources": (dict(lam_source=True), 16)}.items():
        st = per_sample_variance(r, mode, seeds, spp, mask, on_mains)
        e[name] = {"V_relative": st["V"], "Y": st["Y"], "V_regions": st["V_regions"]}
        log(f"verrerie {name:16s} V {st['V']:.4g}")
    e["λ sources"]["rapport_a_base"] = e["λ sources"]["V_relative"] / e["base"]["V_relative"]
    ok = np.isfinite(e["base"]["V_regions"]) & (e["base"]["V_regions"] > 0)
    e["λ sources"]["rapport_regions_mediane"] = float(np.median(e["λ sources"]["V_regions"][ok] / e["base"]["V_regions"][ok]))
    for k in ("base", "λ sources"):
        e[k].pop("V_regions")
    log(f"verrerie : λ sources, rapport global {e['λ sources']['rapport_a_base']:.3f}, médiane par région {e['λ sources']['rapport_regions_mediane']:.3f}")
    # part des chemins caustiques (diffus → spéculaire(s) → source, DIAG_CLASS) dans Y et dans
    # la variance ; énergie de la caustique après OIDN fast (4 spp) contre la référence
    Ys, Cs = [], []
    for sd in seeds:
        r.reset(seed=sd)
        r.render_diag(64, caustics=True)
        Ys.append(r.xyz()[..., 1])
        Cs.append(r.caustic_xyz()[..., 1])
    Ys, Cs = np.array(Ys), np.array(Cs)
    Yref, Cref = Ys.mean(0), Cs.mean(0)
    vY = Ys.var(0, ddof=1).sum()
    vC = Cs.var(0, ddof=1).sum()
    vN = (Ys - Cs).var(0, ddof=1).sum()
    cmask = Cref > 0.5 * np.maximum(Yref, 1e-12)
    from pathtracer import Renderer
    dn = []
    for sd in seeds:
        rr = Renderer(s, cam, w, h, max_depth=16, seed=300 + sd, denoise="fast")
        rr.render(4)
        rr.denoise_now("fast")
        dn.append(rr.denoised_xyz()[..., 1])
        del rr
    dn = np.array(dn).mean(0)
    e["chemins caustiques"] = {
        "part de Y": float(Cref.sum() / Yref.sum()),
        "part de la variance (somme des variances par pixel)": float(vC / vY),
        "variance du reste / variance totale": float(vN / vY),
        "pixels à > 50 % caustiques": float(cmask.mean()),
        "énergie OIDN fast 4 spp / référence (pixels caustiques)": float(dn[cmask].sum() / Yref[cmask].sum()) if cmask.any() else None,
        "énergie OIDN fast 4 spp / référence (image)": float(dn.sum() / Yref.sum())}
    log(f"verrerie : {e['chemins caustiques']}")
    e.update(glass_fringes_polar(s, cam, w, h, a.ref_spp, seeds))
    res["verrerie"] = e
    save("others", {"taille": [w, h], **res})
    return res



def path_frames_depth(scene, cams, w, h, spp, seed0, depth, denoise=None):
    from pathtracer import Renderer
    r = Renderer(scene, cams[0], w, h, max_depth=depth, seed=seed0, denoise=denoise)
    raw, dn = [], []
    for i, c in enumerate(cams):
        r.camera = c
        r.reset(seed=seed0 + i)
        r.render(spp)
        raw.append(r.xyz()[..., 1])
        if denoise:
            r.denoise_now(denoise)
            dn.append(r.denoised_xyz()[..., 1])
    return np.array(raw), (np.array(dn) if denoise else None)


STUDIES = {"parts": study_parts, "nee": study_nee, "flicker": study_flicker, "sharpness": study_sharpness,
           "timing": study_timing, "others": study_others}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", default="all", choices=[*STUDIES, "all"])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=180)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--ref-spp", type=int, default=1024)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="mesurer les temps même sur batterie")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    status = power.battery_status()
    on_mains = a.force or status in (2, None)
    log(f"BatteryStatus = {status} : " + ("temps mesurés" if on_mains else "temps omis (batterie)"))
    for name, fn in STUDIES.items():
        if a.study in (name, "all"):
            log(f"\n=== {name} ===")
            t = time.perf_counter()
            fn(a, on_mains)
            log(f"({name} : {time.perf_counter() - t:.0f} s)")


if __name__ == "__main__":
    main()
