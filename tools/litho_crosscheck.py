"""Recoupement de la scène « lithophanie » avec l'ancien moteur, en lumière blanche (phase 4,
étape 2.1).

Même scène des deux côtés : `scenes.lithophane(light="tube", step=3)` ici, `lithophane()` de
l'ancien moteur (backup/projet_2026-12-07, lancé EN LECTURE SEULE dans un sous-processus :
PYTHONDONTWRITEBYTECODE=1, NUMBA_CACHE_DIR dans le dossier temporaire), non polarisé,
max_depth identique. Critère : Y moyen et Y par région 16 × 16 pixels, écart < 4σ (σ = racine
de la somme des variances des deux moyennes, estimées sur les graines), plus la moyenne des z²
(≈ 1 attendu). Sortie : renders/phase4_litho_crosscheck.json.

    python tools/litho_crosscheck.py [--seeds 8] [--spp 64] [--size 192x144] [--max-depth 32]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "backup" / "projet_2026-12-07"
sys.path.insert(0, str(ROOT))

OLD_SCRIPT = r"""
import sys, time, numpy as np
sys.path.insert(0, {old!r})
from pathtracer.scenes import lithophane
from pathtracer.render import Renderer
s, cam = lithophane(step=3)
out = []
t0 = time.perf_counter()
for seed in range({seeds}):
    img = Renderer(s, cam, {w}, {h}, max_depth={depth}, seed=1000 + seed, backend="cuda").render({spp}, progress=False)
    out.append(img.luminance)
np.savez({path!r}, y=np.array(out), seconds=time.perf_counter() - t0)
"""


def run_old(seeds, spp, w, h, depth, tmp: Path) -> tuple[np.ndarray, float]:
    path = tmp / "old.npz"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(tmp / "numba"))
    code = OLD_SCRIPT.format(old=str(OLD), seeds=seeds, w=w, h=h, depth=depth, spp=spp, path=str(path))
    subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, check=True)
    d = np.load(path)
    return d["y"], float(d["seconds"])


def run_new(seeds, spp, w, h, depth) -> tuple[np.ndarray, float]:
    from pathtracer import Renderer, scenes
    s, cam = scenes.lithophane(light="tube", step=3)
    cs = s.compile()
    out = []
    t0 = time.perf_counter()
    for seed in range(seeds):
        r = Renderer(cs, cam, w, h, max_depth=depth, seed=2000 + seed)
        r.render(spp)
        out.append(r.xyz()[..., 1])
    return np.array(out), time.perf_counter() - t0


def blocks(y: np.ndarray, b: int) -> np.ndarray:
    """Moyennes par blocs b × b : (graines, H/b, W/b)."""
    n, H, W = y.shape
    return y[:, :H // b * b, :W // b * b].reshape(n, H // b, b, W // b, b).mean(axis=(2, 4))


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    ma, mb = a.mean(0), b.mean(0)
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    z = (ma - mb) / np.maximum(se, 1e-30)
    return {"z_max": float(np.abs(z).max()), "z2_mean": float((z ** 2).mean()), "z": z}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--size", default="192x144")
    ap.add_argument("--max-depth", type=int, default=32)
    a = ap.parse_args()
    old_relief = ROOT / "pathtracer" / "data" / "lithophanie_IMG_5636.npz"
    if not OLD.is_dir() or not old_relief.is_file():
        sys.exit(f"Recoupement impossible : il faut l'ancien moteur ({OLD}) et la pièce d'origine "
                 f"({old_relief}), non publiés. Résultats historiques : pathtracer/README.md.")
    from pathtracer import scenes
    scenes.LITHOPHANE_DATA = old_relief          # même pièce que l'ancien moteur
    w, h = map(int, a.size.split("x"))
    with tempfile.TemporaryDirectory() as tmp:
        y_old, t_old = run_old(a.seeds, a.spp, w, h, a.max_depth, Path(tmp))
    y_new, t_new = run_new(a.seeds, a.spp, w, h, a.max_depth)
    glob = compare(y_old.mean(axis=(1, 2))[:, None], y_new.mean(axis=(1, 2))[:, None])
    reg = compare(blocks(y_old, 16), blocks(y_new, 16))
    mo, mn = y_old.mean(), y_new.mean()
    res = {
        "taille": [w, h], "graines": a.seeds, "spp": a.spp, "max_depth": a.max_depth,
        "Y_moyen_ancien": float(mo), "Y_moyen_nouveau": float(mn), "rapport": float(mn / mo),
        "z_global": float(glob["z"].ravel()[0]),
        "regions_16px": {"n": int(reg["z"].size), "z_max": reg["z_max"], "z2_moyen": reg["z2_mean"]},
        "secondes": {"ancien_cuda": t_old, "nouveau": t_new},
        "z_par_region": np.round(reg["z"], 2).tolist(),
    }
    out = ROOT / "renders" / "phase4_litho_crosscheck.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Y moyen : ancien {mo:.5f}, nouveau {mn:.5f} (rapport {mn / mo:.4f}, z {res['z_global']:+.2f})")
    print(f"régions 16 px : {reg['z'].size}, |z| max {reg['z_max']:.2f}, moyenne z² {reg['z2_mean']:.2f}")
    print(f"temps : ancien {t_old:.1f} s, nouveau {t_new:.1f} s")


if __name__ == "__main__":
    main()
