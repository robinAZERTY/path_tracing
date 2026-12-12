"""Mesures des couches minces (itération 3, étape 3), scène « irisations », sur secteur.

    python tools/films_eval.py [--seeds 8] [--n 400000] [--out renders/iter3_films.json]

1. Poids du choix réflexion / transmission : P = moyenne des R(λk) (moteur) contre
   P = R(héros) (l'ancien choix, rejoué par une COPIE des shaders où film_choice_prob renvoie
   R.x, lancée dans un sous-processus avec PATHTRACER_SHADER_DIR, comme tools/mutations.py).
   Sondes depuis la caméra vers trois points des bulles : luminance Y par chemin, variance
   relative Var(Y)/moyenne², maximum / moyenne, et écart des moyennes en erreurs-types (les
   deux sont sans biais).
2. Ombres à travers les bulles : sondes vers trois points du sol dans l'ombre de la grosse
   bulle, sheet_shadows=True contre False : variance relative et écart des moyennes (z).
Chaque mesure : `seeds` graines × `n` chemins ; on publie moyenne et étendue entre graines.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from power import battery_status, require_mains  # noqa: E402

OUT = ROOT / "renders" / "iter3_films.json"
HERO_EDIT = ("materials.slang", "return hero_only ? R.x : 0.25 * (R.x + R.y + R.z + R.w);", "return R.x;")
BUBBLE_POINTS = [(-0.62, 0.62, 0.25), (-0.52, 0.80, 0.10), (-0.15, 1.02, 0.55)]   # bulles (centre, haut, petite)
SHADOW_POINTS = [(-0.62, 0.0, 0.25), (-0.55, 0.0, 0.15), (-0.72, 0.0, 0.35)]      # sol sous la grosse bulle


def probe_stats(r, cam_pos, target, n, seed):
    d = np.subtract(target, cam_pos)
    y = r.probe(cam_pos, d, n, seed=seed).luminance()
    m = float(y.mean())
    return {"moyenne": m, "erreur-type": float(y.std(ddof=1) / math.sqrt(len(y))),
            "variance relative": float(y.var() / m ** 2) if m > 0 else None,
            "max / moyenne": float(y.max() / m) if m > 0 else None}


def worker(kind: str, seeds: int, n: int) -> dict:
    from pathtracer import Renderer
    from pathtracer.scenes import VIEW_DEFAULTS, iridescence
    scene, cam = iridescence()
    depth = VIEW_DEFAULTS["irisations"]["max_depth"]
    out = {}
    if kind in ("moyenne", "héros"):
        r = Renderer(scene, cam, 4, 4, max_depth=depth)
        for i, pt in enumerate(BUBBLE_POINTS):
            out[f"bulle {i}"] = [probe_stats(r, cam.position, pt, n, 100 + k) for k in range(seeds)]
    else:
        r = Renderer(scene, cam, 4, 4, max_depth=depth, sheet_shadows=(kind == "ombres"))
        for i, pt in enumerate(SHADOW_POINTS):
            out[f"sol {i}"] = [probe_stats(r, cam.position, pt, n, 200 + k) for k in range(seeds)]
    return out


def run_worker(kind, seeds, n, shader_dir=None) -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if shader_dir is not None:
        env["PATHTRACER_SHADER_DIR"] = str(shader_dir)
    p = subprocess.run([sys.executable, __file__, "--worker", kind, "--seeds", str(seeds), "--n", str(n)],
                       env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-3000:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def summary(a: dict, b: dict, na: str, nb: str) -> dict:
    """Par point : moyennes sur les graines, rapport des variances relatives b / a, z de
    l'écart des moyennes."""
    res = {}
    for key in a:
        A, B = a[key], b[key]
        ma, mb = np.mean([x["moyenne"] for x in A]), np.mean([x["moyenne"] for x in B])
        sa = math.sqrt(sum(x["erreur-type"] ** 2 for x in A)) / len(A)
        sb = math.sqrt(sum(x["erreur-type"] ** 2 for x in B)) / len(B)
        va, vb = [x["variance relative"] for x in A], [x["variance relative"] for x in B]
        res[key] = {f"Y {na}": round(float(ma), 6), f"Y {nb}": round(float(mb), 6),
                    "z (écart des moyennes)": round(float((mb - ma) / math.hypot(sa, sb)), 2),
                    f"variance relative {na}": round(float(np.mean(va)), 4),
                    f"variance relative {nb}": round(float(np.mean(vb)), 4),
                    f"rapport {nb} / {na}": round(float(np.mean(vb) / np.mean(va)), 3),
                    "rapport (étendue entre graines)": [round(float(min(vb) / max(va)), 3), round(float(max(vb) / min(va)), 3)],
                    f"max / moyenne {na}": round(float(max(x["max / moyenne"] for x in A)), 1),
                    f"max / moyenne {nb}": round(float(max(x["max / moyenne"] for x in B)), 1)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--n", type=int, default=400_000)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--worker", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker, a.seeds, a.n)))
        return
    require_mains(a.force)
    sys.stdout.reconfigure(encoding="utf-8")
    res = {"réglages": {"graines": a.seeds, "chemins par graine et par point": a.n, "BatteryStatus": battery_status()}}
    mean_choice = run_worker("moyenne", a.seeds, a.n)
    with tempfile.TemporaryDirectory(prefix="films_eval_") as tmp:
        sd = Path(tmp) / "shaders"
        shutil.copytree(ROOT / "pathtracer" / "shaders", sd)
        f = sd / HERO_EDIT[0]
        text = f.read_text(encoding="utf-8")
        assert text.count(HERO_EDIT[1]) == 1
        f.write_text(text.replace(HERO_EDIT[1], HERO_EDIT[2]), encoding="utf-8")
        hero_choice = run_worker("héros", a.seeds, a.n, sd)
    res["choix R/T : moyenne des R(λk) (moteur) contre R(héros)"] = summary(mean_choice, hero_choice, "moyenne", "héros")
    print(json.dumps(res["choix R/T : moyenne des R(λk) (moteur) contre R(héros)"], ensure_ascii=False, indent=1), flush=True)
    on, off = run_worker("ombres", a.seeds, a.n), run_worker("sans", a.seeds, a.n)
    res["ombres à travers les bulles : avec contre sans"] = summary(on, off, "avec", "sans")
    print(json.dumps(res["ombres à travers les bulles : avec contre sans"], ensure_ascii=False, indent=1), flush=True)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
