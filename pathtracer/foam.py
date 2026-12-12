"""Mousse de liquide vaisselle sur l'eau (scène « boîte »), en millimètres, numpy seul.

Modèle (choix de modélisation, valeurs ILLUSTRATIVES sauf mention) :
- radeau de bulles à rayons log-normaux, placées par dépôt séquentiel aléatoire selon une densité
  (plus de mousse contre les parois et dans une zone ; on voit l'eau ailleurs), une seconde couche
  posée sur la première là où la mousse est dense, et quelques grosses bulles aux films minces ;
- chaque bulle = CELLULE DE LAGUERRE : sa sphère coupée par les plans radicaux de ses voisines
  (|x − ci|² − ri² = |x − cj|² − rj²), par le plan d'eau et par la paroi de verre (plan tangent,
  dépouille comprise). Les parois communes sont les disques d'intersection des deux sphères
  (même cercle des deux côtés), coupés de la même façon ; elles sont planes (approximation : la
  vraie paroi est une calotte de rayon r1 r2 / |r1 − r2|) ;
- films : `ThinSheet` (air des deux côtés), épaisseur selon la HAUTEUR au-dessus de l'eau
  (drainage) et tourbillons ; quelques classes tirées au hasard ;
- sous l'eau, le pied de chaque bulle est une poche d'air (volume prioritaire sur l'eau) : on voit
  le dessous argenté des bulles à travers le verre ;
- bords de Plateau : capsules d'eau (même objet `Dielectric` que l'eau, donc un seul volume) sur
  toutes les arêtes des parois, au pied des bulles sur l'eau et au contact du verre ; plus épais
  près de l'eau.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Mesh, icosphere, lathe
from .materials import film_fbm


# ---------------------------------------------------------------------------------------
# Paroi intérieure (rectangle arrondi, dépouille) au voisinage du plan d'eau
# ---------------------------------------------------------------------------------------
@dataclass
class Wall:
    half_w: float          # demi-côtés et rayon du contour intérieur à la hauteur y0
    half_d: float
    corner_r: float
    y0: float
    tan_draft: float       # la paroi s'écarte de tan_draft par mm de hauteur

    def sd(self, x, z):
        """Distance signée horizontale au contour à y0 (< 0 dedans), et normale sortante."""
        x, z = np.asarray(x, float), np.asarray(z, float)
        a, b, r = self.half_w - self.corner_r, self.half_d - self.corner_r, self.corner_r
        qx, qz = np.abs(x) - a, np.abs(z) - b
        ox, oz = np.maximum(qx, 0.0), np.maximum(qz, 0.0)
        outside = np.hypot(ox, oz)
        d = outside + np.minimum(np.maximum(qx, qz), 0.0) - r
        # normale : coin → radiale ; côté → axe dominant
        nx = np.where(outside > 0, ox / np.maximum(outside, 1e-12), (qx >= qz).astype(float))
        nz = np.where(outside > 0, oz / np.maximum(outside, 1e-12), (qz > qx).astype(float))
        return d, nx * np.sign(x + 1e-300), nz * np.sign(z + 1e-300)

    def plane(self, x, z, gap: float = 0.0):
        """Plan tangent de la paroi au plus près de (x, z) : (n, d), dedans ⇔ n·p ≤ d."""
        d, nx, nz = self.sd(x, z)
        cd = 1.0 / np.sqrt(1.0 + self.tan_draft ** 2)
        n = np.array([nx * cd, -self.tan_draft * cd, nz * cd])
        p = np.array([x - d * nx, self.y0, z - d * nz])        # point de paroi à y0
        return n, float(n @ p) - gap


# ---------------------------------------------------------------------------------------
# Découpage de maillages et de polygones par des demi-espaces n·x ≤ d
# ---------------------------------------------------------------------------------------
def clip_triangles(T: np.ndarray, n, d) -> np.ndarray:
    """Soupe de triangles (T, 3, 3) ∩ {n·x ≤ d}, orientation conservée."""
    if len(T) == 0:
        return T
    s = T @ np.asarray(n, float) - d                          # (T, 3)
    inside = s <= 0.0
    cnt = inside.sum(1)
    out = [T[cnt == 3]]
    for want in (1, 2):
        sel = cnt == want
        if not sel.any():
            continue
        t, ss, ins = T[sel], s[sel], inside[sel]
        # rotation circulaire : le sommet « seul » (dedans si want = 1, dehors si 2) en premier
        lone = ins if want == 1 else ~ins
        k = np.argmax(lone, axis=1)
        idx = (k[:, None] + np.arange(3)[None, :]) % 3
        t = np.take_along_axis(t, idx[:, :, None], 1)
        ss = np.take_along_axis(ss, idx, 1)
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        sa, sb, sc = ss[:, 0:1], ss[:, 1:2], ss[:, 2:3]
        ab = a + (b - a) * (sa / (sa - sb))
        ac = a + (c - a) * (sa / (sa - sc))
        if want == 1:
            out.append(np.stack([a, ab, ac], 1))
        else:
            out += [np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)]
    return np.concatenate(out) if out else T[:0]


def clip_polygon(P: np.ndarray, n, d) -> np.ndarray:
    """Polygone convexe (k, 3) ∩ {n·x ≤ d} (Sutherland–Hodgman)."""
    if len(P) == 0:
        return P
    s = P @ np.asarray(n, float) - d
    out = []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if s[i] <= 0:
            out.append(P[i])
        if (s[i] <= 0) != (s[j] <= 0):
            out.append(P[i] + (P[j] - P[i]) * (s[i] / (s[i] - s[j])))
    return np.array(out) if out else P[:0]


def _basis(n):
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def circle(center, n, radius, k):
    u, v = _basis(np.asarray(n, float))
    t = np.linspace(0.0, 2 * np.pi, k, endpoint=False)
    return np.asarray(center, float) + radius * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)


# ---------------------------------------------------------------------------------------
# Capsules (bords de Plateau) vectorisées, normales lisses
# ---------------------------------------------------------------------------------------
def capsules(P0: np.ndarray, P1: np.ndarray, R: np.ndarray, segments: int = 6) -> Mesh:
    """N capsules fermées (cylindre + deux demi-sphères à un anneau à 45°), un seul maillage."""
    P0, P1, R = (np.asarray(a, float) for a in (P0, P1, R))
    N = len(P0)
    w = P1 - P0
    L = np.linalg.norm(w, axis=1, keepdims=True)
    w = w / L
    a = np.where(np.abs(w[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    u = np.cross(w, a)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(w, u)
    ph = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.cos(ph)[None, :, None] * u[:, None] + np.sin(ph)[None, :, None] * v[:, None]   # (N, S, 3)
    c45 = np.sqrt(0.5)
    # rangées : pôle bas, 45° bas, équateur bas, équateur haut, 45° haut, pôle haut
    rows_n = [-w[:, None], c45 * ring - c45 * w[:, None], ring, ring, c45 * ring + c45 * w[:, None], w[:, None]]
    base = [P0, P0, P0, P1, P1, P1]
    pos, nrm = [], []
    for rn, b in zip(rows_n, base):
        rn = np.broadcast_to(rn, (N, rn.shape[1], 3))
        pos.append(b[:, None] + R[:, None, None] * rn)
        nrm.append(rn)
    counts = [1, segments, segments, segments, segments, 1]
    offs = np.cumsum([0] + counts[:-1])
    V = sum(counts)
    pos = np.concatenate(pos, 1).reshape(-1, 3)
    nrm = np.concatenate(nrm, 1).reshape(-1, 3)
    k = np.arange(segments)
    k2 = (k + 1) % segments
    f = [np.stack([np.zeros(segments, int), offs[1] + k2, offs[1] + k], -1)]
    for r in (1, 2, 3):
        a0, b0 = offs[r] + k, offs[r] + k2
        a1, b1 = offs[r + 1] + k, offs[r + 1] + k2
        f += [np.stack([a0, b0, b1], -1), np.stack([a0, b1, a1], -1)]
    f.append(np.stack([np.full(segments, offs[5]), offs[4] + k, offs[4] + k2], -1))
    f = np.concatenate(f)
    idx = (f[None] + (np.arange(N) * V)[:, None, None]).reshape(-1, 3)
    # orientation : normale géométrique du 1er triangle d'équateur contre la normale lisse
    t = pos[idx[segments * 3]]
    g = np.cross(t[1] - t[0], t[2] - t[0])
    if g @ nrm[idx[segments * 3, 0]] < 0:
        idx = idx[:, [0, 2, 1]]
    return Mesh(pos, idx, nrm)


# ---------------------------------------------------------------------------------------
# Paramètres et placement
# ---------------------------------------------------------------------------------------
@dataclass
class FoamParams:
    seed: int = 3
    r_median: float = 1.5          # mm (log-normal)
    r_sigma: float = 0.45
    r_min: float = 0.45
    r_max: float = 4.5
    contact: float = 0.80          # écart minimal des centres / (ri + rj) : contacts aplatis (mousse humide)
    attempts: int = 120_000        # dépôts essayés (1re couche)
    second_attempts: int = 12_000
    big: list = field(default_factory=lambda: [12.0, 9.5, 10.5, 7.5, 8.5])  # grosses bulles (rayons)
    big_xz: list = field(default_factory=lambda: [(0.10, -0.15), (0.50, 0.25), (-0.35, 0.30), (0.62, -0.42),
                                                  (-0.05, 0.58)])   # positions (fractions des demi-côtés)
    pb_ratio: float = 0.06         # rayon d'un bord de Plateau / rayon moyen des bulles voisines (en haut)
    pb_wet: float = 1.6            # surépaisseur près de l'eau : × (1 + pb_wet e^{−h / pb_height})
    pb_height: float = 2.0         # mm
    lc: float = 1.6                # longueur capillaire (mm) : enfoncement des petites bulles
    wall_gap: float = 0.03         # films arrêtés à 0,03 mm du verre (le bord de Plateau couvre la fente)


def density(x, z, wall: Wall) -> np.ndarray:
    """Densité de mousse dans [0, 1] : plus près des parois, une large plaque vers l'arrière-droite,
    des îlots (bruit), de l'eau libre devant à gauche."""
    d, _, _ = wall.sd(x, z)
    near = np.exp(np.minimum(d, 0.0) / 14.0)
    p = np.stack([np.asarray(x, float) / 38.0, np.zeros_like(np.asarray(x, float)) + 0.37, np.asarray(z, float) / 38.0], -1)
    nz = film_fbm(p)
    f = 0.55 * near + 0.75 * nz + 0.30 * (np.asarray(z) / wall.half_d) + 0.20 * (np.asarray(x) / wall.half_w) + 0.12
    return np.clip(f, 0.0, 1.0)


class Bubbles:
    """Centres (N, 3), rayons (N,), couche (0, 1, 2 = grosse)."""

    def __init__(self):
        self.c, self.r, self.layer = [], [], []

    def add(self, c, r, layer):
        self.c.append(np.asarray(c, float))
        self.r.append(float(r))
        self.layer.append(layer)

    def arrays(self):
        return np.array(self.c), np.array(self.r), np.array(self.layer)


def place(level: float, wall: Wall, p: FoamParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(p.seed)
    B = Bubbles()
    cell = 2.0 * max(p.r_max, max(p.big) if p.big else 0.0)
    grid: dict = {}

    def key(x, z):
        return int(np.floor(x / cell)), int(np.floor(z / cell))

    def near(x, z):
        i, j = key(x, z)
        for a in (i - 1, i, i + 1):
            for b in (j - 1, j, j + 1):
                yield from grid.get((a, b), ())

    def put(c, r, layer):
        B.add(c, r, layer)
        grid.setdefault(key(c[0], c[2]), []).append(len(B.r) - 1)

    def free(c, r, factor):
        # contact aplati (écart ≥ factor (r + rk)) et plan radical ENTRE les centres
        # (L² > |r² − rk²| ; sinon la petite bulle serait dans la grosse)
        for k in near(c[0], c[2]):
            L = np.linalg.norm(B.c[k] - c)
            if L < factor * (r + B.r[k]) or L * L < 1.1 * abs(r * r - B.r[k] ** 2):
                return False
        return True

    def depth_ratio(r):                          # enfoncement du centre sous l'eau, en rayons
        return 0.30 * p.lc / (p.lc + r)

    # grosses bulles d'abord (posées sur l'eau, la mousse viendra autour et dessous)
    hw, hd = wall.half_w, wall.half_d
    for r, (fx, fz) in zip(p.big, p.big_xz):
        x, z = fx * hw, fz * hd
        put(np.array([x, level - 0.05 * r, z]), r, 2)
    # 1re couche : dépôt séquentiel, les grandes d'abord
    xs = rng.uniform(-hw, hw, p.attempts)
    zs = rng.uniform(-hd, hd, p.attempts)
    rs = np.clip(np.exp(np.log(p.r_median) + p.r_sigma * rng.standard_normal(p.attempts)), p.r_min, p.r_max)
    keep = rng.random(p.attempts) < density(xs, zs, wall) ** 1.5
    sd, _, _ = wall.sd(xs, zs)
    keep &= sd <= -0.75 * rs
    order = np.argsort(-rs[keep])
    for x, z, r in zip(xs[keep][order], zs[keep][order], rs[keep][order]):
        c = np.array([x, level - depth_ratio(r) * r, z])
        if free(c, r, p.contact):
            put(c, r, 0)
    n1 = len(B.r)
    # 2e couche : posée sur la 1re là où la mousse est dense
    xs = rng.uniform(-hw, hw, p.second_attempts)
    zs = rng.uniform(-hd, hd, p.second_attempts)
    rs = np.clip(np.exp(np.log(p.r_median) + p.r_sigma * rng.standard_normal(p.second_attempts)), p.r_min, p.r_max)
    keep = rng.random(p.second_attempts) < np.clip(density(xs, zs, wall) - 0.55, 0, 1) * 2.0
    sd, _, _ = wall.sd(xs, zs)
    keep &= sd <= -0.75 * rs
    for x, z, r in zip(xs[keep], zs[keep], rs[keep]):
        y, supports = -np.inf, 0
        for k in near(x, z):
            if B.layer[k] != 0:                  # appuis : 1re couche seulement (pas de tours)
                continue
            dxz = np.hypot(B.c[k][0] - x, B.c[k][2] - z)
            reach = 0.86 * (r + B.r[k])
            if dxz < reach:
                y = max(y, B.c[k][1] + np.sqrt(reach * reach - dxz * dxz))
                supports += 1
        if supports < 2 or y < level + 0.6 * r:
            continue
        c = np.array([x, y, z])
        if free(c, r, p.contact):
            put(c, r, 1)
    c, r, layer = B.arrays()
    return c, r, layer


# ---------------------------------------------------------------------------------------
# Construction des maillages
# ---------------------------------------------------------------------------------------
_UNIT = {}


def unit_sphere(level: int) -> np.ndarray:
    if level not in _UNIT:
        m = icosphere((0, 0, 0), 1.0, level)
        _UNIT[level] = m.triangles()
    return _UNIT[level]


_SAG = {}


def sphere_sagitta(level: int) -> float:
    """Flèche relative de la sphère unité facettée : retrait maximal (en rayons) d'un centre de
    facette ou d'un milieu d'arête par rapport à la vraie sphère."""
    if level not in _SAG:
        T = unit_sphere(level)
        mids = np.concatenate([T.mean(1), 0.5 * (T + np.roll(T, -1, axis=1)).reshape(-1, 3)])
        _SAG[level] = float(1.0 - np.linalg.norm(mids, axis=1).min())
    return _SAG[level]


def border_radius(rm, h, p: "FoamParams"):
    """Rayon d'un bord de Plateau : rm = rayon moyen des bulles voisines, h = hauteur au-dessus
    de l'eau (plus épais en bas : drainage)."""
    rad = p.pb_ratio * np.asarray(rm, float) * (1.0 + p.pb_wet * np.exp(-np.maximum(h, 0.0) / p.pb_height))
    return np.clip(rad, 0.03, 0.6)


#: rayon inscrit d'une capsule à 5 côtés / rayon
CAPSULE_INSCRIBED = float(np.cos(np.pi / 5))


def sphere_level(r: float, big: bool) -> int:
    if big:
        return 5
    return 2 if r < 1.3 else (3 if r < 3.2 else 4)


@dataclass
class FoamGeometry:
    films: list            # [(Mesh, classe)] : calottes et parois (ThinSheet)
    pockets: list          # [Mesh] : poches d'air sous l'eau (volumes)
    borders: Mesh | None   # bords de Plateau (volume d'eau)
    centers: np.ndarray
    radii: np.ndarray
    layer: np.ndarray
    n_walls: int
    n_border_segments: int
    wall_polygons: list = field(default_factory=list)      # parois communes (polygones plans), pour les tests
    wall_info: list = field(default_factory=list)          # (i, j, centre, rayon du disque, côtés) de chaque paroi
    border_axes: tuple | None = None                       # (A, B, rayon) des bords de Plateau

    @property
    def triangle_count(self):
        n = sum(m.triangle_count for m, _ in self.films) + sum(m.triangle_count for m in self.pockets)
        return n + (self.borders.triangle_count if self.borders is not None else 0)


def build_foam(level: float, wall: Wall, p: FoamParams | None = None, n_classes: int = 6) -> FoamGeometry:
    p = p or FoamParams()
    rng = np.random.default_rng(p.seed + 1)
    C, Rr, layer = place(level, wall, p)
    N = len(Rr)
    # voisins : sphères qui se chevauchent (sans inclusion)
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    over = (D < Rr[:, None] + Rr[None]) & (D > np.abs(Rr[:, None] - Rr[None]) + 1e-6)
    np.fill_diagonal(over, False)
    nbr = [np.nonzero(over[i])[0] for i in range(N)]

    def radical(i, j):
        """Plan radical vu de i : n·x ≤ d (côté de i)."""
        dv = C[j] - C[i]
        L = np.linalg.norm(dv)
        n = dv / L
        d = (C[j] @ C[j] - C[i] @ C[i] + Rr[i] ** 2 - Rr[j] ** 2) / (2.0 * L)
        return n, d

    water_plane = (np.array([0.0, -1.0, 0.0]), -level)
    planes = []
    for i in range(N):
        pl = [radical(i, j) for j in nbr[i]]
        pl.append(water_plane)
        sd, nx, nz = wall.sd(C[i, 0], C[i, 2])
        if sd > -Rr[i] - 0.5:
            # plans tangents au contour en plusieurs points autour de la bulle (pas de 0,25 r) :
            # dans un coin, un seul plan laisserait la calotte entrer dans le verre ; le polygone
            # circonscrit dépasse la courbe de R_c (1/cos(Δθ/2) − 1) < wall_gap
            tx, tz = -nz, nx
            seen = []
            for k in np.arange(-4, 5) * 0.25 * Rr[i]:
                n, d = wall.plane(C[i, 0] + k * tx, C[i, 2] + k * tz, p.wall_gap)
                if not any(np.allclose(n, n2, atol=1e-9) and abs(d - d2) < 1e-9 for n2, d2 in seen):
                    seen.append((n, d))
            pl += seen
        planes.append(pl)
    cls = np.where(layer == 2, n_classes + rng.integers(0, 2, N), rng.integers(0, n_classes, N))

    film_tris = {}                          # classe → [(T, centre)]
    # calottes extérieures
    for i in range(N):
        T = C[i] + Rr[i] * unit_sphere(sphere_level(Rr[i], layer[i] == 2))
        for n, d in planes[i]:
            T = clip_triangles(T, n, d)
            if len(T) == 0:
                break
        if len(T):
            film_tris.setdefault(int(cls[i]), []).append(T)
    # parois communes (i < j)
    border_seg = []
    n_walls = 0
    wall_polys, wall_info = [], []
    sag = np.array([sphere_sagitta(sphere_level(r, l == 2)) * r for r, l in zip(Rr, layer)])
    pos_in = [{int(j): q for q, j in enumerate(nbr[i])} for i in range(N)]   # n° du plan radical
    for i in range(N):
        for j in nbr[i]:
            if j <= i:
                continue
            n, d = planes[i][pos_in[i][j]]
            t = d - C[i] @ n
            rho2 = Rr[i] ** 2 - t * t
            if rho2 <= 0:
                continue
            rho = np.sqrt(rho2)
            # côtés : la fente entre le polygone inscrit (flèche ρ (1 − cos π/k)) et les calottes
            # facettées reste sous 80 % du rayon inscrit du bord de Plateau (pris au haut du disque)
            rm = 0.5 * (Rr[i] + Rr[j])
            h_top = C[i, 1] + t * n[1] + rho * np.sqrt(max(1.0 - n[1] ** 2, 0.0)) - level
            s_max = max(0.8 * CAPSULE_INSCRIBED * float(border_radius(rm, h_top, p)) - max(sag[i], sag[j]), 2e-3)
            k = int(np.clip(np.ceil(np.pi / np.arccos(max(1.0 - s_max / rho, -1.0))), 8, 128))
            P = circle(C[i] + t * n, n, rho, k)
            # le disque est sur le plan ij : coupé par les AUTRES contraintes de i et de j
            for cell, skip in ((i, pos_in[i][j]), (j, pos_in[j][i])):
                for q, (pn, pd) in enumerate(planes[cell]):
                    if q == skip:
                        continue
                    P = clip_polygon(P, pn, pd)
                    if len(P) < 3:
                        break
                if len(P) < 3:
                    break
            if len(P) < 3:
                continue
            n_walls += 1
            wall_polys.append(P)
            wall_info.append((i, int(j), C[i] + t * n, rho, k))
            fan = np.stack([np.repeat(P[:1], len(P) - 2, 0), P[1:-1], P[2:]], 1)
            wall_cls = cls[i] if layer[i] == 2 else (cls[j] if layer[j] == 2 else min(cls[i], cls[j]))
            film_tris.setdefault(int(wall_cls), []).append(fan)
            for a, b in zip(P, np.roll(P, -1, 0)):
                border_seg.append((a, b, rm))
    # pieds des bulles sur l'eau et contacts avec le verre : arcs de cercle restés dans la cellule
    for i in range(N):
        first = len(nbr[i])                                     # plan d'eau, puis paroi éventuelle
        for q in range(first, len(planes[i])):
            pn, pd = planes[i][q]
            t = pd - C[i] @ pn
            rho2 = Rr[i] ** 2 - t * t
            if rho2 <= 0:
                continue
            rho = np.sqrt(rho2)
            k = int(np.clip(2 * np.pi * rho / 0.6, 10, 48))
            P = circle(C[i] + t * pn, pn, rho, k)
            onc = np.ones(len(P), bool)
            for q2, (qn, qd) in enumerate(planes[i]):
                if q2 != q:
                    onc &= P @ qn <= qd + 1e-9
            for a in range(len(P)):
                b = (a + 1) % len(P)
                if onc[a] and onc[b]:
                    border_seg.append((P[a], P[b], 1.6 * Rr[i]))   # pied : bord plus épais
    # films en maillages (normales : plan → normale géométrique ; calottes → radiales)
    films = []
    for c_, parts in sorted(film_tris.items()):
        T = np.concatenate(parts)
        area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        T = T[area > 1e-9]
        films.append((Mesh(T.reshape(-1, 3), np.arange(3 * len(T)).reshape(-1, 3)), c_))
    # poches d'air : calotte de sphère sous le plan level + ε, fermée (solide de révolution)
    pockets = []
    eps = 0.02
    for i in range(N):
        bottom = C[i, 1] - Rr[i]
        top = level + eps
        if bottom >= top - 1e-3:
            continue
        h = top - C[i, 1]
        if h >= Rr[i]:
            continue
        rho = np.sqrt(Rr[i] ** 2 - h * h)
        th0 = np.arcsin(np.clip(h / Rr[i], -1, 1))
        th = np.linspace(-np.pi / 2, th0, max(6, int(16 * (th0 + np.pi / 2) / np.pi)))
        prof = [(0.0, bottom)] + [(Rr[i] * np.cos(a), C[i, 1] + Rr[i] * np.sin(a)) for a in th[1:]] + [(0.0, top)]
        prof[-2] = (rho, top)
        pockets.append(lathe(prof, 24 if Rr[i] > 2.5 else 16, center=(C[i, 0], 0.0, C[i, 2])))
    # bords de Plateau : segments dédoublonnés, rayon selon la hauteur
    borders = None
    if border_seg:
        A = np.array([s[0] for s in border_seg])
        Bp = np.array([s[1] for s in border_seg])
        rm = np.array([s[2] for s in border_seg])
        # une arête triple est vue par ses trois parois : même segment (à 1e-4 mm près), gardé une fois
        keyA, keyB = np.round(A, 4), np.round(Bp, 4)
        swap = np.array([tuple(a) > tuple(b) for a, b in zip(keyA, keyB)])
        lo = np.where(swap[:, None], keyB, keyA)
        hi = np.where(swap[:, None], keyA, keyB)
        _, first = np.unique(np.concatenate([lo, hi], 1), axis=0, return_index=True)
        A, Bp, rm = A[first], Bp[first], rm[first]
        L = np.linalg.norm(Bp - A, axis=1)
        ok = L > 1e-4
        A, Bp, rm = A[ok], Bp[ok], rm[ok]
        h = np.maximum(A[:, 1], Bp[:, 1]) - level           # haut du segment : rayon le plus faible
        rad = border_radius(rm, h, p)
        borders = capsules(A, Bp, rad, segments=5)
        n_seg = len(A)
        axes = (A, Bp, rad)
    else:
        n_seg, axes = 0, None
    return FoamGeometry(films, pockets, borders, C, Rr, layer, n_walls, n_seg, wall_polys, wall_info, axes)


def film_classes(level: float, n_classes: int = 6, seed: int = 11):
    """Films de la mousse (n_classes, épais : blancs à pastel) puis 2 classes de grosses bulles
    (minces, drainées : couleurs, film noir au sommet). Épaisseurs : film frais 0,5–1,5 µm
    (Seiwert et al., arXiv:1309.2482), film noir commun ≈ 50 nm (Pugh 2016) ; le reste est
    ILLUSTRATIF. Drainage selon la hauteur au-dessus de l'eau (gradient="position")."""
    from .materials import ThinFilm
    from .tupperware import WATER_SELLMEIER
    from .spectral import Sellmeier
    n = Sellmeier(*WATER_SELLMEIER, name="eau 20 °C")
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_classes):
        d_water = rng.uniform(1300.0, 2600.0)          # nm, au niveau de l'eau
        d_top = rng.uniform(350.0, 1100.0)             # nm, à 8 mm au-dessus
        out.append(ThinFilm(n, d_water, (d_top - d_water) / 8.0, gradient="position", origin=(0.0, level, 0.0),
                            swirl=rng.uniform(0.25, 0.45), swirl_freq=rng.uniform(0.25, 0.6)))
    # reflet de la boîte à lumière vu de la caméra : vers 0,75 r de haut → 200–500 nm (couleurs vives)
    for d_foot, h_black in ((1500.0, 13.5), (1300.0, 11.5)):
        out.append(ThinFilm(n, d_foot, -d_foot / h_black, gradient="position", origin=(0.0, level, 0.0),
                            swirl=0.55, swirl_freq=0.22))
    return out
