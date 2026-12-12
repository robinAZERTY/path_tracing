"""Polarisation : analyseurs de la caméra (filtres) et vecteurs de Stokes.

Conventions (celles de Mitsuba 3, vérifiées dans include/mitsuba/render/mueller.h et
src/integrators/stokes.cpp de la version 3.9.1) : la caméra voit la lumière arriver dans
la direction ω = −d ; la base de Stokes d'un pixel a pour axe x = d × haut (droite de
l'image) et y = ω × x = haut. S1 > 0 : polarisation horizontale ; S2 > 0 : à +45°
(de la droite vers le haut) ; S3 > 0 : circulaire droite.

Un analyseur est un covecteur a = (a0, a1, a2, a3) : la caméra mesure a·S.
"""
from __future__ import annotations

import math

import numpy as np

#: Sans filtre : la caméra mesure S0
NO_FILTER = (1.0, 0.0, 0.0, 0.0)


def linear(theta_deg: float) -> tuple[float, float, float, float]:
    """Polariseur linéaire idéal d'axe à θ de l'horizontale de l'image (vers le haut) :
    a = ½ (1, cos 2θ, sin 2θ, 0) ; loi de Malus pour une lumière polarisée à α :
    a·S = S0 cos²(θ − α)."""
    t = math.radians(theta_deg)
    return (0.5, 0.5 * math.cos(2 * t), 0.5 * math.sin(2 * t), 0.0)


def circular(handedness: int = 1) -> tuple[float, float, float, float]:
    """Polariseur circulaire idéal : droit (+1) ½ (1, 0, 0, 1), gauche (−1) ½ (1, 0, 0, −1)
    (Chipman et al., table 6.2, repris par Mitsuba)."""
    if handedness not in (1, -1):
        raise ValueError("sens : +1 (droit) ou −1 (gauche)")
    return (0.5, 0.0, 0.0, 0.5 * handedness)


def as_analyzer(a) -> tuple[float, float, float, float]:
    """Validation : covecteur physique (a0 ≥ |a1..3|, a0 > 0)."""
    v = np.asarray(a, dtype=float).reshape(-1)
    if v.shape != (4,):
        raise ValueError("analyseur : 4 composantes (a0, a1, a2, a3)")
    if not v[0] > 0 or np.linalg.norm(v[1:]) > v[0] * (1 + 1e-6):
        raise ValueError("analyseur non physique : a0 > 0 et a0 ≥ |(a1, a2, a3)| requis")
    return tuple(float(x) for x in v)


#: Analyseurs dont les mesures donnent le vecteur de Stokes complet (stokes_from)
STOKES_ANALYZERS = {"S0": NO_FILTER, "H": linear(0.0), "D": linear(45.0), "R": circular(1)}


def stokes_from(m: dict) -> tuple:
    """(S0, S1, S2, S3) à partir des mesures des analyseurs STOKES_ANALYZERS :
    S1 = 2 I(0°) − S0, S2 = 2 I(45°) − S0, S3 = 2 I(droit) − S0 (tableaux numpy acceptés)."""
    s0 = m["S0"]
    return s0, 2 * m["H"] - s0, 2 * m["D"] - s0, 2 * m["R"] - s0


def degree_of_polarization(s0, s1, s2, s3):
    """Taux de polarisation √(S1² + S2² + S3²) / S0."""
    return np.sqrt(np.square(s1) + np.square(s2) + np.square(s3)) / s0
