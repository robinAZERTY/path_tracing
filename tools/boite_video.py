"""Vidéo de la scène « boîte » : travelling lent de la caméra, scène figée.

    python tools/boite_video.py [--frames 300] [--fps 30] [--spp 1024] [--size 1920x1080]
    python tools/boite_video.py --preview          # 6 images clés, 640 × 360, 64 spp
    python tools/boite_video.py --encode-only      # assemble les images déjà rendues
    python tools/boite_video.py --duty 0.5         # GPU actif la moitié du temps (PC plus silencieux)

Trajectoire : depuis la vue d'ensemble trois-quarts, la caméra tourne lentement autour de la
plus grosse bulle irisée en s'en approchant et en montant (17° → 30°). Le reflet de la boîte à
lumière glisse sur les bulles, et les couleurs des films changent avec l'angle de vue
(interférences). La caméra part à pleine vitesse et ralentit à l'arrivée (sinus) : un départ
adouci (cosinus) laissait les ~30 premières images quasi immobiles (0,01° d'une image à l'autre).

Bridage (--duty d < 1) : après chaque tranche de 16 spp, pause de durée(tranche) × (1/d − 1).
Charge moyenne du GPU ≈ d, durée totale ≈ ×1/d. (La limite de puissance n'est pas réglable sur
un GPU de portable, d'où l'alternance travail / pause, assez fine pour que la chauffe — et les
ventilateurs — suivent la moyenne.)

Chaque image : `spp` échantillons, débruitage OIDN `high`, courbe AgX ; graine FIXE d'une image à
l'autre (bruit résiduel immobile à l'écran plutôt que scintillant). Les images vont dans
renders/video_boite/images/ ; une image déjà présente n'est pas refaite (reprise après arrêt).
Encodage : MP4 H.264 (imageio-ffmpeg), CRF 16, yuv420p → renders/video_boite/boite.mp4.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathtracer import Renderer  # noqa: E402
from pathtracer.camera import Camera  # noqa: E402
from pathtracer.scenes import VIEW_DEFAULTS  # noqa: E402
from pathtracer.tupperware import build  # noqa: E402

OUT = ROOT / "renders" / "video_boite"
SET = VIEW_DEFAULTS["boîte"]
KW = dict(max_depth=SET["max_depth"], sheet_cross_max=SET["sheet_cross_max"], curve=SET["curve"])

BOX_CENTER = np.array([8.0, 27.0, 10.0])        # visée de la vue d'ensemble
BUBBLE = np.array([9.8, 33.0, -9.9])            # plus grosse bulle (FoamParams.big_xz[0], r = 12)


def ease(t):
    return np.sin(0.5 * np.pi * t)              # départ à vitesse pleine, arrivée adoucie


def camera_at(t: float) -> Camera:
    """t ∈ [0, 1]. Coordonnées sphériques autour d'un point de visée qui glisse du centre de
    la boîte vers la grosse bulle : azimut (depuis −z, vers −x), élévation, distance, champ."""
    e = ease(t)
    target = (1 - e) * BOX_CENTER + e * BUBBLE
    az = np.radians(37.0 - 62.0 * e)            # de la vue trois-quarts gauche vers la droite
    el = np.radians(17.0 + 13.0 * e)            # 17° (vue d'ensemble) → 30° : la ligne de visée passe
                                                # au-dessus de la lèvre avant (52 mm)
    dist = 330.0 * (1 - e) + 125.0 * e
    fov = 27.0 - 3.0 * e
    d = np.array([-np.sin(az) * np.cos(el), np.sin(el), -np.cos(az) * np.cos(el)])
    return Camera(tuple(target + dist * d), tuple(target), fov_y_deg=float(fov))


def render_frame(r, spp, duty=1.0):
    step = 64 if duty >= 1.0 else 16             # tranches plus fines quand on bride
    for k in range(0, spp, step):                # découpage par défaut (délai de garde)
        t0 = time.perf_counter()
        r.render(min(step, spp - k))
        r.xyz()                                  # synchronise : la tranche est finie
        if duty < 1.0:
            time.sleep((time.perf_counter() - t0) * (1.0 / duty - 1.0))


def encode(fps):
    import imageio_ffmpeg
    files = sorted((OUT / "images").glob("f_*.png"))
    if not files:
        sys.exit("aucune image à assembler")
    import slangpy as spy
    first = np.asarray(spy.Bitmap(str(files[0])))
    h, w = first.shape[:2]
    out = OUT / "boite.mp4"
    wr = imageio_ffmpeg.write_frames(str(out), (w, h), fps=fps, codec="libx264", quality=None,
                                     output_params=["-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p"],
                                     macro_block_size=1)
    wr.send(None)
    for f in files:
        img = np.asarray(spy.Bitmap(str(f)))[..., :3]
        wr.send(np.ascontiguousarray(img))
    wr.close()
    print(f"écrit : {out} ({len(files)} images, {len(files) / fps:.1f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--duty", type=float, default=1.0, help="fraction du temps où le GPU travaille (0–1]")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.encode_only:
        encode(a.fps)
        return
    sc, _, _ = build()
    cs = sc.compile()
    if a.preview:
        import slangpy as spy
        OUT.mkdir(parents=True, exist_ok=True)
        tiles = []
        for t in np.linspace(0.0, 1.0, 6):
            r = Renderer(cs, camera_at(t), 640, 360, **KW)
            render_frame(r, 64)
            r.tonemap(source="raw")
            tiles.append(np.clip(np.rint(r.output.to_numpy()[..., :3] * 255), 0, 255).astype(np.uint8))
        sheet = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in (0, 2, 4)], 0)
        spy.Bitmap(np.ascontiguousarray(sheet)).write(str(OUT / "apercu_trajectoire.png"))
        print("écrit :", OUT / "apercu_trajectoire.png")
        return
    w, h = map(int, a.size.split("x"))
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    r = Renderer(cs, camera_at(0.0), w, h, denoise="high", seed=0, **KW)
    log = []
    prev = None                                  # (image, position de la caméra) précédentes
    t_all = time.perf_counter()
    for i in range(a.frames):
        path = OUT / "images" / f"f_{i:04d}.png"
        if path.exists():
            continue
        t0 = time.perf_counter()
        r.camera = camera_at(i / max(a.frames - 1, 1))
        r.reset(seed=0)                          # graine fixe : bruit immobile à l'écran
        render_frame(r, a.spp, a.duty)
        r.save_png(path, source="denoised")
        img = r.output.to_numpy()[..., :3]
        pos = np.array(r.camera.position)
        if prev is not None and np.array_equal(img, prev[0]) and np.linalg.norm(pos - prev[1]) > 0.1:
            path.unlink()                        # garde-fou : la caméra a bougé, l'image doit changer
            sys.exit(f"image {i} identique à la précédente : rendu arrêté")
        prev = (img.copy(), pos)
        dt = time.perf_counter() - t0
        log.append(dt)
        left = (a.frames - 1 - i) * float(np.mean(log))
        print(f"  image {i + 1}/{a.frames} : {dt:.1f} s, reste ≈ {left / 60:.0f} min", flush=True)
    (OUT / "video.json").write_text(json.dumps(dict(KW, frames=a.frames, fps=a.fps, spp=a.spp, taille=[w, h], duty=a.duty,
                                                    s_par_image=round(float(np.mean(log)), 1) if log else None,
                                                    total_min=round((time.perf_counter() - t_all) / 60, 1)),
                                               indent=1, ensure_ascii=False), encoding="utf-8")
    encode(a.fps)


if __name__ == "__main__":
    main()
