"""Génère pathtracer/data/lithophane_relief.npz : relief PROCÉDURAL de la scène « lithophanie ».

Remplace la carte de hauteur tirée d'une photo personnelle (non publiée). Même format que
l'ancien fichier, pour que `scenes.lithophane` et ses tests restent valables :
  - x (1168,), y (855,) : grille en mm (même grille que l'ancienne pièce : 99,5 × 74,5 mm,
    cadre de 3 mm ; la première maille en y fait 1,24 mm, comme l'ancienne) ;
  - z (855, 1168) : épaisseur en mm, de 0,40469375 à 2,9 (mêmes bornes) ; bord à 2,9 ;
  - size = (99,5 ; 74,5), depth = 2,9.
Lithophanie : plus c'est épais, plus c'est sombre. Motif (luminosité B ∈ [0, 1], puis
z = zmax − B (zmax − zmin)) : fond en dégradé, anneaux de Newton, franges d'un coin d'air,
bulles, sphère ombrée. Déterministe (pas d'aléa).

    python tools/make_lithophane_relief.py [--out pathtracer/data/lithophane_relief.npz]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

W_MM, H_MM = 99.5, 74.5
ZMIN, ZMAX = np.float32(0.40469375), np.float32(2.9)
ROOT = Path(__file__).resolve().parents[1]


def grid() -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(3.0, 96.5, 1168, dtype=np.float32)
    y = np.concatenate([[3.0], np.linspace(4.244615, 71.5, 854)]).astype(np.float32)
    return x, y


def _smoothstep(e0, e1, t):
    u = np.clip((t - e0) / (e1 - e0), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _soft_inside(d, w=0.35):
    """1 à l'intérieur (d < 0), 0 dehors, transition de largeur ~2w mm."""
    return _smoothstep(w, -w, d)


def brightness(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    X, Y = np.meshgrid(x.astype(float), y.astype(float))
    # fond : dégradé doux, plus clair en haut à gauche
    B = 0.55 + 0.25 * (1 - X / W_MM) * (Y / H_MM)
    # anneaux de Newton (rayons ∝ √k), en haut à droite, atténués vers l'extérieur
    cx, cy = 74.0, 50.0
    r2 = (X - cx) ** 2 + (Y - cy) ** 2
    rings = 0.5 + 0.5 * np.cos(np.pi * r2 / 18.0)
    fade = np.exp(-r2 / (2 * 11.0 ** 2))
    B = B * (1 - 0.6 * fade) + 0.6 * fade * rings
    # franges d'un coin d'air (Fizeau) dans un cartouche arrondi, en bas à gauche :
    # franges droites dont le pas se resserre (coin légèrement courbe)
    x0, y0, x1, y1, rr = 8.0, 8.0, 52.0, 30.0, 3.0
    qx = np.maximum(np.abs(X - 0.5 * (x0 + x1)) - (0.5 * (x1 - x0) - rr), 0.0)
    qy = np.maximum(np.abs(Y - 0.5 * (y0 + y1)) - (0.5 * (y1 - y0) - rr), 0.0)
    card = _soft_inside(np.hypot(qx, qy) - rr)
    t = (X - x0) / (x1 - x0)
    fringes = 0.5 + 0.5 * np.cos(2 * np.pi * (6.0 * t + 5.0 * t * t))
    B = B * (1 - card) + card * (0.12 + 0.8 * fringes)
    # bulles : cercles clairs à bord sombre (anneau), en haut à gauche
    for bx, by, br in ((14.0, 58.0, 6.0), (26.0, 63.0, 3.5), (24.0, 50.0, 2.5), (34.0, 57.0, 4.5)):
        dist = np.hypot(X - bx, Y - by)
        inside = _soft_inside(dist - br, 0.25)
        rim = np.exp(-((dist - br) / 0.45) ** 2)
        B = B * (1 - inside) + inside * (0.85 + 0.1 * (1 - dist / br))
        B = B * (1 - 0.75 * rim)
    # sphère ombrée (éclairée depuis le haut à gauche), en bas à droite
    sx, sy, sr = 80.0, 15.0, 9.0
    u, v = (X - sx) / sr, (Y - sy) / sr
    q = 1 - u * u - v * v
    nz = np.sqrt(np.clip(q, 0, None))
    lam = np.clip(-0.45 * u + 0.45 * v + 0.77 * nz, 0, 1)
    m = _soft_inside(np.hypot(X - sx, Y - sy) - sr)
    B = B * (1 - m) + m * (0.1 + 0.85 * lam)
    return np.clip(B, 0.0, 1.0)


def make() -> dict[str, np.ndarray]:
    x, y = grid()
    B = brightness(x, y)
    z = (ZMAX - B * (ZMAX - ZMIN)).astype(np.float32)
    z[0, :] = z[-1, :] = z[:, 0] = z[:, -1] = ZMAX                  # bord du cadre
    z[np.unravel_index(np.argmin(z), z.shape)] = ZMIN               # bornes exactes
    return {"x": x, "y": y, "z": z, "size": np.array([W_MM, H_MM]), "depth": np.float32(ZMAX)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "pathtracer" / "data" / "lithophane_relief.npz")
    ap.add_argument("--png", type=Path, help="aperçu en niveaux de gris (luminosité)")
    a = ap.parse_args()
    d = make()
    np.savez_compressed(a.out, **d)
    print(f"{a.out} : z {d['z'].min():.5f} .. {d['z'].max():.5f} mm, {d['z'].shape}")
    if a.png:
        from PIL import Image
        g = ((ZMAX - d["z"]) / (ZMAX - ZMIN) * 255).astype(np.uint8)[::-1]   # y vers le haut
        Image.fromarray(g).save(a.png)


if __name__ == "__main__":
    main()
