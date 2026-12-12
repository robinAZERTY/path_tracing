"""Trajectoires de caméra scriptées (phase 4, étape 3.2) : mesure du scintillement, et
visualiseur (`python -m pathtracer.viewer --path`).

    from camera_path import lateral_pan
    cams = lateral_pan(cam, n=60)

`lateral_pan` : travelling latéral sinusoïdal (amplitude ±`amplitude` × distance caméra →
cible, une période sur n images) et léger panoramique (visée décalée de ±`pan_deg`, en
quadrature) : chaque image est vue d'un point différent, comme pendant un déplacement.
"""
from __future__ import annotations

import math

import numpy as np


def lateral_pan(cam, n: int = 60, amplitude: float = 0.08, pan_deg: float = 2.0):
    from pathtracer.camera import Camera
    pos = np.asarray(cam.position, dtype=float)
    look = np.asarray(cam.look_at, dtype=float)
    fwd = look - pos
    dist = float(np.linalg.norm(fwd))
    fwd /= dist
    right = np.cross(fwd, (0.0, 1.0, 0.0))
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    out = []
    for i in range(n):
        ph = 2.0 * math.pi * i / n
        p = pos + amplitude * dist * math.sin(ph) * right
        q = look + amplitude * dist * math.sin(ph) * right + dist * math.tan(math.radians(pan_deg)) * math.cos(ph) * right
        out.append(Camera(tuple(p), tuple(q), fov_y_deg=cam.fov_y_deg))
    return out
