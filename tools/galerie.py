"""Galerie : la plus belle image de chaque scène, en 1920 × 1080.

    python tools/galerie.py [--budget 150] [--only vitrine boîte ...] [--preview]

Chaque vue utilise les réglages du visualiseur (`VIEW_DEFAULTS`), plus une courbe d'affichage et
une exposition choisies sur aperçu. Le nombre de spp est calé sur un budget de temps par image
(mesuré sur 8 spp après chauffe, ou budget propre à la vue ; de 256 à 16 384, multiple de 64). Chaque image est enregistrée
brute et débruitée (OIDN `high`). Sortie : renders/galerie/<nom>.png, <nom>_oidn.png et
galerie.json (spp, temps, réglages). --preview : 640 × 360, 128 spp, écrêtage et AgX côte à
côte (renders/galerie/apercu_<nom>.png), pour choisir.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import slangpy as spy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathtracer import Renderer  # noqa: E402
from pathtracer import polarization as P  # noqa: E402
from pathtracer.scenes import SCENES, VIEW_DEFAULTS  # noqa: E402

OUT = ROOT / "renders" / "galerie"

# nom → (scène, arguments de la scène, réglages du rendu en plus de VIEW_DEFAULTS)
SHOTS = {
    "cornell": ("cornell", {}, dict(max_depth=16, curve="clip", exposure=1.3)),
    "vitrine": ("vitrine", {}, dict(max_depth=16, curve="clip", exposure=1.3)),
    "polarisation": ("polarisation", {}, dict(max_depth=16, curve="clip", exposure=1.2)),
    "polarisation_filtre_90": ("polarisation", {}, dict(max_depth=16, curve="clip", exposure=1.2,
                                                        polarized=True, analyzer=P.linear(90.0))),
    "lithophanie": ("lithophanie", {}, dict(curve="agx", exposure=1.0)),
    "lithophanie_arc_en_ciel": ("lithophanie", {"colors": "arc-en-ciel"}, dict(curve="agx", exposure=1.0)),
    "interieur": ("intérieur", {}, dict(curve="agx", exposure=1.4)),
    "verrerie": ("verrerie", {}, dict(curve="agx", exposure=1.8)),
    "demo": ("demo", {}, dict(curve="clip", exposure=1.2)),
    "irisations": ("irisations", {}, dict(curve="clip", exposure=1.4)),
    "boite": ("boîte", {}, dict(curve="agx", exposure=1.0, budget=240.0)),
}


def renderer(shot, w, h, denoise=None, seed=0):
    scene_name, scene_kw, extra = SHOTS[shot]
    kw = dict(VIEW_DEFAULTS.get(scene_name, {}))
    kw.update(extra)
    exposure = kw.pop("exposure", 1.0)
    kw.pop("budget", None)
    curve = kw.pop("curve", "clip")
    s, cam = SCENES[scene_name](**scene_kw)
    r = Renderer(s, cam, w, h, denoise=denoise, seed=seed, curve=curve, **kw)
    r.exposure = exposure
    return r, dict(kw, curve=curve, exposure=exposure, analyzer=str(kw.get("analyzer")) if "analyzer" in kw else None)


def render_in_steps(r, spp, step=64):
    for k in range(0, spp, step):              # découpage par défaut de render() (délai de garde),
        r.render(min(step, spp - k))           # GPU au repos toutes les `step` spp
        r.xyz()


def save(r, path, source):
    r.save_png(path, source=source)


def preview(shot):
    imgs = []
    for curve in ("clip", "agx"):
        r, _ = renderer(shot, 640, 360)
        r.curve = curve
        render_in_steps(r, 128)
        r.tonemap(source="raw")
        imgs.append(np.clip(np.rint(r.output.to_numpy()[..., :3] * 255), 0, 255).astype(np.uint8))
    img = np.concatenate(imgs, axis=1)
    spy.Bitmap(np.ascontiguousarray(img)).write(str(OUT / f"apercu_{shot}.png"))
    print(f"  aperçu {shot}", flush=True)


def final(shot, budget, w, h):
    budget = SHOTS[shot][2].get("budget", budget)            # budget propre à la vue, s'il y en a un
    r, settings = renderer(shot, w, h, denoise="high")
    r.render(4)
    r.xyz()
    t0 = time.perf_counter()
    r.render(8)
    r.xyz()
    ms = (time.perf_counter() - t0) * 1e3 / 8
    spp = int(np.clip(budget * 1e3 / ms // 64 * 64, 256, 16384))
    r.reset(seed=1)
    t0 = time.perf_counter()
    render_in_steps(r, spp)
    dt = time.perf_counter() - t0
    save(r, OUT / f"{shot}.png", "raw")
    save(r, OUT / f"{shot}_oidn.png", "denoised")
    print(f"  {shot} : {spp} spp, {ms:.1f} ms/spp, {dt:.0f} s", flush=True)
    return dict(settings, spp=spp, ms_par_spp=round(ms, 2), temps_s=round(dt, 1), taille=[w, h])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--budget", type=float, default=150.0, help="secondes de rendu par image")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    shots = a.only or list(SHOTS)
    unknown = set(shots) - set(SHOTS)
    if unknown:
        sys.exit(f"vues inconnues : {', '.join(sorted(unknown))} (connues : {', '.join(SHOTS)})")
    if a.preview:
        for s in shots:
            preview(s)
        return
    w, h = map(int, a.size.split("x"))
    log = OUT / "galerie.json"
    res = json.loads(log.read_text(encoding="utf-8")) if log.exists() else {}
    for s in shots:
        res[s] = final(s, a.budget, w, h)
        log.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("écrit :", log)


if __name__ == "__main__":
    main()
