"""Scène « boîte » : assombrissement dû à la troncature des chemins (max_depth) et au plafond
de traversées de feuilles par segment (sheet_cross_max).

    python tools/boite_depth.py [--seeds 4] [--spp 64] [--size 320x180]

Y moyen dans le rectangle englobant la boîte à l'écran (verre, eau, mousse) en fonction de
`max_depth` (sheet_cross_max = 128) puis de `sheet_cross_max` (max_depth = 128), mêmes graines
pour toutes les valeurs : écart relatif à la valeur la plus haute par différence appariée
(erreur-type sur les graines). Les fausses interfaces des volumes imbriqués et les traversées
de feuilles ne comptent pas dans max_depth. Sortie : renders/iter3_boite_depth.json.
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
from pathtracer import Renderer  # noqa: E402
from pathtracer.tupperware import BoxDims, build  # noqa: E402

DEPTHS = (12, 16, 24, 32, 48, 64, 128)
CROSS = (4, 8, 16, 32, 64, 128)


def box_mask(cam, w, h, d: BoxDims):
    """Rectangle englobant (à l'écran) des 8 coins de la boîte."""
    p, r, u, f = cam.basis(w, h)
    xs, ys = [], []
    for x in (-d.length / 2, d.length / 2):
        for y in (0.0, d.height):
            for z in (-d.width / 2, d.width / 2):
                q = np.array([x, y, z]) - p
                t = q @ f
                xs.append((q @ r) / t / (r @ r))
                ys.append((q @ u) / t / (u @ u))
    i0, i1 = [int(np.clip((v + 1) / 2 * w, 0, w)) for v in (min(xs), max(xs))]
    j0, j1 = [int(np.clip((1 - v) / 2 * h, 0, h)) for v in (max(ys), min(ys))]
    m = np.zeros((h, w), bool)
    m[j0:j1, i0:i1] = True
    return m


def sweep(cs, cam, w, h, seeds, spp, mask, key, values, **fixed):
    out = np.zeros((seeds, len(values)))
    ms = np.zeros(len(values))
    for s in range(seeds):
        for i, v in enumerate(values):
            r = Renderer(cs, cam, w, h, seed=50 + s, **{key: v}, **fixed)
            r.render(1)
            r.xyz()                                            # noyau compilé, GPU au repos
            t0 = time.perf_counter()
            r.render(spp - 1)
            y = r.xyz()[..., 1]
            ms[i] += (time.perf_counter() - t0) * 1e3 / (spp - 1) / seeds
            out[s, i] = float(y[mask].mean())
    ref = out[:, -1]
    rel = (out - ref[:, None]) / ref.mean()
    return [{key: v, "Y": float(out[:, i].mean()), "ecart_relatif": float(rel[:, i].mean()),
             "se": float(rel[:, i].std(ddof=1) / math.sqrt(seeds)) if seeds > 1 else float("nan"),
             "ms_par_spp": float(ms[i])}
            for i, v in enumerate(values)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--size", default="320x180")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    w, h = map(int, a.size.split("x"))
    sc, cam, _ = build()
    cs = sc.compile()
    mask = box_mask(cam, w, h, BoxDims())
    res = {"taille": [w, h], "graines": a.seeds, "spp": a.spp, "pixels_masque": int(mask.sum())}
    d = sweep(cs, cam, w, h, a.seeds, a.spp, mask, "max_depth", DEPTHS, sheet_cross_max=CROSS[-1])
    c = sweep(cs, cam, w, h, a.seeds, a.spp, mask, "sheet_cross_max", CROSS, max_depth=DEPTHS[-1])
    res["max_depth"], res["sheet_cross_max"] = d, c
    print(f"écart relatif de Y (boîte) à max_depth = {DEPTHS[-1]} (sheet_cross_max {CROSS[-1]}) :")
    for e in d:
        print(f"   max_depth {e['max_depth']:4d} : {e['ecart_relatif']:+.5f} ± {e['se']:.5f}   {e['ms_par_spp']:.2f} ms/spp")
    print(f"écart relatif à sheet_cross_max = {CROSS[-1]} (max_depth {DEPTHS[-1]}) :")
    for e in c:
        print(f"   sheet_cross_max {e['sheet_cross_max']:4d} : {e['ecart_relatif']:+.5f} ± {e['se']:.5f}   {e['ms_par_spp']:.2f} ms/spp")
    out = ROOT / "renders" / "iter3_boite_depth.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("écrit :", out)


if __name__ == "__main__":
    main()
