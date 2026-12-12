"""Lithophanie : assombrissement dû à la troncature des chemins (phase 4, étape 2.1).

    python tools/litho_depth.py [--seeds 4] [--spp 64] [--size 192x144]

Y moyen de la fenêtre de l'image (régions éclairées) en fonction de `max_depth` (sommets de
surface, contacts avec la frontière compris) et de `max_volume_events` (diffusions), mêmes
graines pour toutes les valeurs : l'écart relatif à la valeur la plus haute est estimé par
différence appariée (erreur-type sur les graines). Scènes : tube 4000 K (pas de 3) et bandeau
« dos » de 50 LED, « pourtour » de 50 LED (pleine résolution). Sortie :
renders/phase4_litho_depth.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathtracer import Renderer, scenes  # noqa: E402

DEPTHS = (8, 16, 24, 32, 48, 64, 128)
VOLUME_EVENTS = (64, 256, 1024, 4096, 1 << 16)


def window_mean(r: Renderer, mask) -> float:
    return float(r.xyz()[..., 1][mask].mean())


def sweep(cs, cam, w, h, seeds, spp, mask, key, values, **fixed):
    out = np.zeros((seeds, len(values)))
    for s in range(seeds):
        for i, v in enumerate(values):
            r = Renderer(cs, cam, w, h, seed=50 + s, **{key: v}, **fixed)
            r.render(spp)
            out[s, i] = window_mean(r, mask)
    ref = out[:, -1]
    rel = (out - ref[:, None]) / ref.mean()
    return [{key: v, "Y": float(out[:, i].mean()), "ecart_relatif": float(rel[:, i].mean()),
             "se": float(rel[:, i].std(ddof=1) / math.sqrt(seeds)) if seeds > 1 else float("nan")}
            for i, v in enumerate(values)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--size", default="192x144")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    w, h = map(int, a.size.split("x"))
    res = {"taille": [w, h], "graines": a.seeds, "spp": a.spp}
    for name, kw in (("tube", dict(light="tube", step=3)), ("dos50", dict(n_leds=50)),
                     ("pourtour50", dict(n_leds=50, layout="pourtour"))):
        sc, cam = scenes.lithophane(**kw)
        cs = sc.compile()
        probe = Renderer(cs, cam, w, h, max_depth=128, seed=1)
        probe.render(16)
        y = probe.xyz()[..., 1]
        mask = y > 0.2 * np.percentile(y, 99)             # fenêtre éclairée
        d = sweep(cs, cam, w, h, a.seeds, a.spp, mask, "max_depth", DEPTHS)
        v = sweep(cs, cam, w, h, a.seeds, a.spp, mask, "max_volume_events", VOLUME_EVENTS, max_depth=128)
        res[name] = {"max_depth": d, "max_volume_events": v}
        print(f"\n{name} : écart relatif de Y (fenêtre) à max_depth = 128 :")
        for e in d:
            print(f"   max_depth {e['max_depth']:4d} : {e['ecart_relatif']:+.5f} ± {e['se']:.5f}")
        print(f"{name} : écart relatif à max_volume_events = 65536 (max_depth 128) :")
        for e in v:
            print(f"   max_volume_events {e['max_volume_events']:6d} : {e['ecart_relatif']:+.5f} ± {e['se']:.5f}")
    out = ROOT / "renders" / "phase4_litho_depth.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("écrit :", out)


if __name__ == "__main__":
    main()
