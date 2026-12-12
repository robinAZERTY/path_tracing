"""Caméra sténopé (conventions de l'ancien moteur : droite = avant × haut)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    position: tuple
    look_at: tuple
    fov_y_deg: float = 40.0
    up: tuple = (0.0, 1.0, 0.0)

    def basis(self, width: int, height: int):
        """(position, droite, haut, avant) ; droite et haut mis à l'échelle de l'ouverture :
        rayon du pixel (ndc_x, ndc_y) ∈ [−1, 1]² = normalize(avant + ndc_x·droite + ndc_y·haut)."""
        p = np.asarray(self.position, dtype=float)
        f = np.asarray(self.look_at, dtype=float) - p
        f /= np.linalg.norm(f)
        r = np.cross(f, np.asarray(self.up, dtype=float))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        th = np.tan(np.radians(self.fov_y_deg) / 2)
        return p, r * th * width / height, u * th, f
