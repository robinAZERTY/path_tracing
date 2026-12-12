"""Référence indépendante de la polarisation (numpy, float64, nombres complexes).

Algorithme volontairement différent du noyau : le noyau remonte depuis la caméra un
COVECTEUR (r ← r·M) ; ici on propage depuis la source le VECTEUR de Stokes avec des
matrices de Mueller 4×4 complètes et des changements de base explicites, en suivant les
formules de Mitsuba 3 (include/mitsuba/render/mueller.h et fresnel.h, version 3.9.1) :
- amplitudes en convention de Verdet, η relatif complexe ramené à Im η ≤ 0, racine
  cos_t de partie imaginaire ≤ 0 (fresnel_polarized) ;
- specular_reflection : δ = arg(a_p) − arg(a_s), M = [[a,b,0,0],[b,a,0,0],
  [0,0,c cos δ, −c sin δ],[0,0,c sin δ, c cos δ]] ;
- specular_transmission, linear_polarizer, rotator, rotate_stokes_basis ;
- base de Stokes : axe x ⊥ ω, y = ω × x ; axe s des BSDF = n × ω_incident (conductor.cpp,
  dielectric.cpp) ; base du capteur : x = d × haut (integrators/stokes.cpp).
"""
import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def fresnel_amplitudes(cos_i, eta):
    """(a_s, a_p, cos_t) complexes ; eta = n_t/n_i (complexe : n + ik accepté)."""
    eta = complex(eta)
    if eta.imag > 0:
        eta = eta.conjugate()
    ct2 = 1 - (1 - cos_i * cos_i) / (eta * eta)
    ct = np.sqrt(complex(ct2))
    if ct.imag > 0:
        ct = ct.conjugate()
    a_s = (cos_i - eta * ct) / (cos_i + eta * ct)
    a_p = (eta * cos_i - ct) / (eta * cos_i + ct)
    return a_s, a_p, ct


def mueller_reflection(cos_i, eta):
    a_s, a_p, _ = fresnel_amplitudes(cos_i, eta)
    rs, rp = abs(a_s) ** 2, abs(a_p) ** 2
    a, b, c = 0.5 * (rs + rp), 0.5 * (rs - rp), np.sqrt(rs * rp)
    delta = np.angle(a_p) - np.angle(a_s)
    cd, sd = (np.cos(delta), np.sin(delta)) if c > 0 else (0.0, 0.0)
    return np.array([[a, b, 0, 0], [b, a, 0, 0], [0, 0, c * cd, -c * sd], [0, 0, c * sd, c * cd]])


def mueller_transmission(cos_i, eta):
    """Diélectrique réel, hors réflexion totale ; m00 = T = 1 − R (sans (n_t/n_i)²)."""
    a_s, a_p, ct = fresnel_amplitudes(cos_i, eta)
    eta = float(np.real(eta))
    factor = eta * ct.real / cos_i
    ts, tp = (1 + a_s.real) ** 2, ((1 + a_p.real) / eta) ** 2
    a, b, c = 0.5 * factor * (ts + tp), 0.5 * factor * (ts - tp), factor * np.sqrt(ts * tp)
    return np.array([[a, b, 0, 0], [b, a, 0, 0], [0, 0, c, 0], [0, 0, 0, c]])


def reflection_shape_vec(cos_i, eta):
    """(m00, a, c, sn) de mueller_reflection pour un tableau de cosinus (même calcul, vectorisé)."""
    eta = complex(eta)
    if eta.imag > 0:
        eta = eta.conjugate()
    ci = np.asarray(cos_i, dtype=float)
    ct = np.sqrt(1 - (1 - ci * ci) / (eta * eta) + 0j)
    ct = np.where(ct.imag > 0, np.conj(ct), ct)
    a_s = (ci - eta * ct) / (ci + eta * ct)
    a_p = (eta * ci - ct) / (eta * ci + ct)
    rs, rp = np.abs(a_s) ** 2, np.abs(a_p) ** 2
    z = a_p * np.conj(a_s)
    return 0.5 * (rs + rp), (rs - rp) / (rs + rp), 2 * z.real / (rs + rp), -2 * z.imag / (rs + rp)


def stokes_angle_vec(forward, current, target):
    """Angle θ de rotate_stokes_basis pour des tableaux (..., 3) de vecteurs unitaires."""
    th = np.arccos(np.clip(np.sum(current * target, -1), -1, 1))
    return np.where(np.sum(forward * np.cross(current, target), -1) < 0, -th, th)


def shape(M):
    """(m00, a, c, sn) d'une matrice de forme Fresnel (convention du noyau)."""
    return np.array([M[0, 0], M[0, 1] / M[0, 0], M[2, 2] / M[0, 0], M[2, 3] / M[0, 0]])


LINEAR_POLARIZER = 0.5 * np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0.0]])


def rotator(theta):
    c, s = np.cos(2 * theta), np.sin(2 * theta)
    return np.array([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, 1.0]])


def rotate_stokes_basis(forward, current, target):
    """Matrice qui ré-exprime un vecteur de Stokes de la base `current` dans `target`."""
    current, target = unit(current), unit(target)
    theta = np.arccos(np.clip(np.dot(current, target), -1, 1))
    if np.dot(forward, np.cross(current, target)) < 0:
        theta = -theta
    return rotator(theta)


def any_perp(w):
    a = np.array([1.0, 0, 0]) if abs(w[0]) < 0.9 else np.array([0, 1.0, 0])
    return unit(np.cross(w, a))


class Chain:
    """Vecteur de Stokes propagé de la source vers la caméra le long d'un chemin donné.

    Chain(source_point, Le) puis .polarizer(p, axe) / .reflect(p, n, eta) /
    .transmit(p, n, eta) / .mirror(p, n, R) dans l'ordre de la LUMIÈRE, puis
    .measure(camera, up, analyseur). `eta` = n(côté transmis)/n(côté incident), complexe
    pour un conducteur ; n : normale quelconque (orientée ici vers le côté incident)."""

    def __init__(self, source, Le=1.0):
        self.p = np.asarray(source, dtype=float)
        self.S = np.array([Le, 0, 0, 0.0])
        self.basis = None
        self.w = None

    def _arrive(self, p):
        w = unit(np.asarray(p, dtype=float) - self.p)
        if self.basis is None:
            self.basis = any_perp(w)
        elif self.w is not None:
            assert abs(np.dot(self.basis, w)) < 1e-9, "base non ⊥ à la direction"
        self.w = w
        self.p = np.asarray(p, dtype=float)
        return w

    def _to(self, w, target):
        self.S = rotate_stokes_basis(w, self.basis, target) @ self.S
        self.basis = unit(target)

    def polarizer(self, p, axis, normal=None):
        """Feuille polarisante en p ; `normal` : normale de la feuille (défaut : ⊥ au rayon).
        Feuille inclinée : champ transmis ⊥ à l'axe d'absorption n × axe (Korger 2013)."""
        w = self._arrive(p)
        nrm = w if normal is None else unit(normal)
        a = unit(np.cross(w, np.cross(nrm, np.asarray(axis, dtype=float))))
        self._to(w, a)
        self.S = LINEAR_POLARIZER @ self.S
        return self

    def _fresnel(self, p, n, M_of_cos):
        w = self._arrive(p)
        n = unit(n)
        if np.dot(n, w) > 0:
            n = -n
        s = np.cross(n, w)
        s = any_perp(w) if np.linalg.norm(s) < 1e-12 else unit(s)
        self._to(w, s)
        self.S = M_of_cos(-np.dot(n, w), n, w) @ self.S
        return self

    def reflect(self, p, n, eta):
        def M(c, n, w):
            self._next = w - 2 * np.dot(w, n) * n
            return mueller_reflection(c, eta)
        return self._fresnel(p, n, M)

    def transmit(self, p, n, eta):
        return self._fresnel(p, n, lambda c, n, w: mueller_transmission(c, eta))

    def mirror(self, p, n, R=1.0):
        return self._fresnel(p, n, lambda c, n, w: R * np.diag([1.0, 1.0, -1.0, -1.0]))

    def measure(self, camera, up, analyzer):
        """Mesure a·S par une caméra en `camera` (base x = d × up, d = direction de visée)."""
        w = self._arrive(camera)
        d = -w
        self._to(w, np.cross(d, up))
        return float(np.dot(analyzer, self.S))

    def stokes(self, camera, up):
        w = self._arrive(camera)
        self._to(w, np.cross(-w, up))
        return self.S.copy()


def reflect_dir(d, n):
    n = unit(n)
    return d - 2 * np.dot(d, n) * n


def refract_dir(d, n, eta_rel):
    """d → direction réfractée ; eta_rel = n_t/n_i ; n quelconque."""
    n = unit(n)
    if np.dot(n, d) > 0:
        n = -n
    ci = -np.dot(n, d)
    e = 1 / eta_rel
    st2 = e * e * (1 - ci * ci)
    return unit(e * d + (e * ci - np.sqrt(1 - st2)) * n)


def tir_retardance(cos_i, n_rel):
    """δ = arg a_p − arg a_s d'une réflexion totale (n_rel = n_t/n_i < 1)."""
    a_s, a_p, _ = fresnel_amplitudes(cos_i, n_rel)
    return np.angle(a_p) - np.angle(a_s)
