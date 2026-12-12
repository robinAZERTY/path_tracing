"""Références des couches minces (itération 3, étape 3), en numpy float64, sans le noyau.

Deux dérivations :
- `airy` : somme d'Airy en arithmétique complexe, écrite avec les angles complexes
  (cos θj = √(1 − (n0 sin θ0 / nj)²)) et les amplitudes de Fresnel usuelles ;
- `tmm_rs_rp` : matrice caractéristique d'une couche (forme d'Abeles), admittances
  η_s = n cos θ et η_p = n / cos θ ; ne donne que |r_s|² et |r_p|² (les conventions de signe
  de r_p et de la phase diffèrent d'un ouvrage à l'autre ; |r|² n'en dépend pas).
Indices complexes en n − ik (comme le noyau) ; racines de partie imaginaire ≤ 0.
"""
from __future__ import annotations

import numpy as np


def _nc(n, n0s0):
    """n cos θ de partie imaginaire ≤ 0 (onde décroissante)."""
    w = np.sqrt(np.asarray(n, complex) ** 2 - n0s0 ** 2 + 0j)
    return np.where(w.imag > 0, -w, w)


def airy(n0, n1, n2, d, lam, cos0):
    """Amplitudes (rs, rp, ts, tp) d'un film n1 (épaisseur d, nm) entre n0 (réel) et n2,
    convention de Verdet du noyau (incidence normale : rp = −rs), φ = exp(−iβ)."""
    n0, n1, n2, d, lam, cos0 = np.broadcast_arrays(*(np.asarray(v) for v in (n0, n1, n2, d, lam, cos0)))
    n0 = n0.astype(float)
    n1, n2 = n1.astype(complex), n2.astype(complex)
    s0 = np.sqrt(np.maximum(0.0, 1.0 - cos0 ** 2))
    c0 = cos0.astype(complex)
    c1 = _nc(n1, n0 * s0) / n1
    c2 = _nc(n2, n0 * s0) / n2
    beta = 2 * np.pi * d * n1 * c1 / lam
    ph = np.exp(-1j * beta)
    rs01 = (n0 * c0 - n1 * c1) / (n0 * c0 + n1 * c1)
    rs12 = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
    rp01 = (n1 * c0 - n0 * c1) / (n1 * c0 + n0 * c1)
    rp12 = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2)
    ts01 = 2 * n0 * c0 / (n0 * c0 + n1 * c1)
    ts12 = 2 * n1 * c1 / (n1 * c1 + n2 * c2)
    tp01 = 2 * n0 * c0 / (n1 * c0 + n0 * c1)
    tp12 = 2 * n1 * c1 / (n2 * c1 + n1 * c2)
    out = []
    for r01, r12, t01, t12 in ((rs01, rs12, ts01, ts12), (rp01, rp12, tp01, tp12)):
        den = 1 + r01 * r12 * ph ** 2
        out += [(r01 + r12 * ph ** 2) / den, t01 * t12 * ph / den]
    rs, ts, rp, tp = out
    return rs, rp, ts, tp


def airy_R(n0, n1, n2, d, lam, cos0):
    rs, rp, _, _ = airy(n0, n1, n2, d, lam, cos0)
    return 0.5 * (np.abs(rs) ** 2 + np.abs(rp) ** 2)


def shape(xs, xp):
    """(m00, a, c, sn) d'amplitudes (x_s, x_p) : z = x_p conj(x_s)."""
    Xs, Xp = np.abs(xs) ** 2, np.abs(xp) ** 2
    s = Xs + Xp
    z = xp * np.conj(xs)
    return np.stack([0.5 * s, (Xs - Xp) / s, 2 * z.real / s, -2 * z.imag / s], axis=-1)


def tmm_rs_rp(n0, n1, n2, d, lam, cos0):
    """(|r_s|², |r_p|²) par la matrice caractéristique d'une couche (forme d'Abeles)."""
    n0, n1, n2, d, lam, cos0 = np.broadcast_arrays(*(np.asarray(v) for v in (n0, n1, n2, d, lam, cos0)))
    n0s0 = n0 * np.sqrt(np.maximum(0.0, 1.0 - cos0 ** 2))
    a0 = (n0 * cos0).astype(complex)
    a1, a2 = _nc(n1, n0s0), _nc(n2, n0s0)
    delta = 2 * np.pi * d * a1 / lam
    res = []
    for pol in "sp":
        if pol == "s":
            e0, e1, e2 = a0, a1, a2
        else:                                        # η_p = n / cos θ = n² / (n cos θ)
            e0 = n0 ** 2 / a0
            e1 = np.asarray(n1, complex) ** 2 / a1
            e2 = np.asarray(n2, complex) ** 2 / a2
        B = np.cos(delta) + 1j * np.sin(delta) * e2 / e1
        C = 1j * e1 * np.sin(delta) + np.cos(delta) * e2
        r = (e0 * B - C) / (e0 * B + C)
        res.append(np.abs(r) ** 2)
    return res[0], res[1]
