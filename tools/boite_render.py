"""Scène « boîte » : images finales et mesures (itération 3).

    python tools/boite_render.py [--spp 4096] [--detail-spp 2048] [--quick]

- vue d'ensemble 1920 × 1080 (AgX), brute et débruitée (OIDN high) ;
- deux gros plans 1280 × 720 : la paroi avant (dessous de la mousse vu à travers l'eau, bulles
  collées, ménisque) et la plus grosse bulle irisée ;
- mesures (sur secteur : refusées sur batterie) : construction, chargement, ms par spp en 720p et
  1080p (moyenne de 3 répétitions après chauffe), bruit relatif dans le rectangle de la boîte
  (deux graines à 256 spp, ramené à N spp en 1/√N), triangles, sphères.
Sortie : renders/iter3_boite*.png et renders/iter3_boite.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from pathtracer import Renderer  # noqa: E402
from pathtracer.camera import Camera  # noqa: E402
from pathtracer.scenes import VIEW_DEFAULTS  # noqa: E402
from pathtracer.tupperware import BoxDims, build  # noqa: E402
from boite_depth import box_mask  # noqa: E402

OUT = ROOT / "renders"
SET = VIEW_DEFAULTS["boîte"]
KW = dict(max_depth=SET["max_depth"], sheet_cross_max=SET["sheet_cross_max"], curve=SET["curve"])


def on_mains() -> bool:
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
                       capture_output=True, text=True)
    return r.stdout.strip() in ("", "2")            # pas de batterie, ou sur secteur


def ms_per_spp(cs, cam, w, h, spp=32, reps=3):
    r = Renderer(cs, cam, w, h, **KW)
    r.render(4)
    r.xyz()                                          # compilation, chauffe, GPU au repos
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r.render(spp)
        r.xyz()
        t.append((time.perf_counter() - t0) * 1e3 / spp)
    return float(np.mean(t)), float(np.std(t))


def noise(cs, cam, w, h, spp=256):
    """Écart-type relatif par pixel (Y) dans le rectangle de la boîte, par deux graines."""
    ys = []
    for seed in (11, 12):
        r = Renderer(cs, cam, w, h, seed=seed, **KW)
        r.render(spp)
        ys.append(r.xyz()[..., 1])
    m = box_mask(cam, w, h, BoxDims())
    diff = (ys[0] - ys[1])[m]
    return float(np.sqrt(np.mean(diff ** 2) / 2.0) / np.mean(0.5 * (ys[0] + ys[1])[m]))


def shot(cs, cam, w, h, spp, name, denoise=True):
    r = Renderer(cs, cam, w, h, denoise="high" if denoise else None, **KW)
    t0 = time.perf_counter()
    for _ in range(0, spp, 64):                     # découpage par défaut (sous le délai de garde),
        r.render(min(64, spp - _))                  # GPU au repos toutes les 64 spp
        r.xyz()
    dt = time.perf_counter() - t0
    r.save_png(OUT / f"{name}.png", source="raw")
    if denoise:
        r.save_png(OUT / f"{name}_oidn.png", source="denoised")
    print(f"  {name} : {w}x{h}, {spp} spp, {dt:.1f} s", flush=True)
    return dt


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spp", type=int, default=4096)
    ap.add_argument("--detail-spp", type=int, default=2048)
    ap.add_argument("--quick", action="store_true", help="essai : 64 spp, pas de mesure")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.quick:
        a.spp = a.detail_spp = 64
    elif not on_mains():
        sys.exit("mesures sur secteur seulement (BatteryStatus ≠ 2)")
    t0 = time.perf_counter()
    sc, cam, info = build()
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    cs = sc.compile()
    r0 = Renderer(cs, cam, 64, 36, **KW)
    r0.render(1)
    r0.xyz()
    t_load = time.perf_counter() - t0
    fg = info["foam"]
    res = {"reglages": KW, "construction_s": round(t_build, 2), "chargement_s": round(t_load, 2),
           "triangles": int(sc.triangle_count), "spheres": int(len(cs.spheres)),
           "bulles_mousse": int(len(fg.radii)), "parois": int(fg.n_walls),
           "bords_de_plateau": int(fg.n_border_segments), "triangles_mousse": int(fg.triangle_count),
           "bulles_immergees": len(info["bubbles"]), "gouttes": len(info["drops"])}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    if not a.quick:
        for w, h in ((1280, 720), (1920, 1080)):
            m, s = ms_per_spp(cs, cam, w, h)
            res[f"ms_par_spp_{h}p"] = [round(m, 2), round(s, 2)]
            print(f"  {w}x{h} : {m:.2f} ± {s:.2f} ms/spp", flush=True)
        n256 = noise(cs, cam, 960, 540)
        res["bruit_relatif_540p_256spp"] = round(n256, 4)
        # même bruit par pixel à 1080p ≈ ×2 (pixels 4 fois plus petits) ; en 1/√N
        res["bruit_relatif_1080p_estime"] = round(2.0 * n256 * np.sqrt(256 / a.spp), 4)
    suffix = "_essai" if a.quick else ""
    res["temps_vue_s"] = round(shot(cs, cam, 1920, 1080, a.spp, f"iter3_boite{suffix}"), 1)
    details = {"paroi": Camera((-40.0, 40.0, -150.0), (-10.0, 22.0, -70.0), fov_y_deg=26.0)}
    c = np.array([0.10 * 97.56, 32.0, -0.15 * 67.56])          # plus grosse bulle (FoamParams.big_xz[0])
    d = np.array(cam.position) - c
    d /= np.linalg.norm(d)
    details["bulle"] = Camera(tuple(c + 90.0 * d), tuple(c), fov_y_deg=22.0)
    for name, cm in details.items():
        res[f"temps_{name}_s"] = round(shot(cs, cm, 1280, 720, a.detail_spp, f"iter3_boite_{name}{suffix}"), 1)
    if not a.quick:
        (OUT / "iter3_boite.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print("écrit :", OUT / "iter3_boite.json")


if __name__ == "__main__":
    main()
