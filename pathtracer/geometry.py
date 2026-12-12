"""Formes : sphères ANALYTIQUES (primitives procédurales du lancer de rayons matériel,
intersection exacte dans shaders/scene.slang) et maillages de triangles (une BLAS par
maillage)."""
from __future__ import annotations

import numpy as np


class Shape:
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class Sphere(Shape):
    def __init__(self, center, radius: float):
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        if self.center.shape != (3,) or not self.radius > 0:
            raise ValueError("centre (3,) et rayon > 0 requis")

    def bounds(self):
        return self.center - self.radius, self.center + self.radius

    @property
    def area(self) -> float:
        return 4.0 * np.pi * self.radius ** 2

    def __repr__(self):
        return f"Sphere({self.center.tolist()}, {self.radius})"


class Mesh(Shape):
    """Maillage : positions (V, 3), indices (T, 3) ; normales d'ombrage (V, 3) facultatives
    (sans normales : facettes, normale géométrique = (p1 − p0) × (p2 − p0) normalisée)."""

    def __init__(self, positions, indices, normals=None):
        self.positions = np.asarray(positions, dtype=float)
        self.indices = np.asarray(indices, dtype=np.int64)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("positions doit être (V, 3)")
        if self.indices.ndim != 2 or self.indices.shape[1] != 3 or len(self.indices) == 0:
            raise ValueError("indices doit être (T, 3), T > 0")
        if self.indices.min() < 0 or self.indices.max() >= len(self.positions):
            raise ValueError("indice de sommet hors limites")
        if normals is not None:
            normals = np.asarray(normals, dtype=float)
            if normals.shape != self.positions.shape:
                raise ValueError("normals doit avoir la forme de positions")
            normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
        self.normals = normals
        if np.any(self.triangle_areas() <= 1e-14 * max(1.0, float(np.abs(self.positions).max())) ** 2):
            raise ValueError("triangle dégénéré (aire nulle)")

    def triangles(self) -> np.ndarray:
        return self.positions[self.indices]

    def triangle_areas(self) -> np.ndarray:
        t = self.triangles()
        return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)

    def bounds(self):
        return self.positions.min(axis=0), self.positions.max(axis=0)

    @property
    def triangle_count(self) -> int:
        return len(self.indices)

    def orient_outward(self, center=None) -> "Mesh":
        """Retourne les triangles dont la normale pointe vers `center` (maillage étoilé)."""
        c = self.positions.mean(axis=0) if center is None else np.asarray(center, dtype=float)
        t = self.triangles()
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        flip = np.einsum("ij,ij->i", n, t.mean(axis=1) - c) < 0
        idx = self.indices.copy()
        idx[flip] = idx[flip][:, [0, 2, 1]]
        return Mesh(self.positions, idx, self.normals)

    def transformed(self, rotation, offset=(0.0, 0.0, 0.0)) -> "Mesh":
        """Image par p ↦ R p + offset (R orthogonale). Si det R < 0, l'ordre des sommets
        est inversé pour garder l'orientation des normales géométriques."""
        R = np.asarray(rotation, dtype=float)
        if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-9):
            raise ValueError("rotation : matrice orthogonale 3 × 3 requise")
        idx = self.indices if np.linalg.det(R) > 0 else self.indices[:, [0, 2, 1]]
        nrm = None if self.normals is None else self.normals @ R.T
        return Mesh(self.positions @ R.T + np.asarray(offset, dtype=float), idx, nrm)


def merge(meshes) -> Mesh:
    """Réunion de maillages (un seul objet, donc un seul matériau). Normales d'ombrage
    gardées seulement si tous les maillages en ont."""
    meshes = list(meshes)
    if not meshes:
        raise ValueError("aucun maillage")
    base = np.cumsum([0] + [len(m.positions) for m in meshes[:-1]])
    pos = np.concatenate([m.positions for m in meshes])
    idx = np.concatenate([m.indices + b for m, b in zip(meshes, base)])
    nrm = None
    if all(m.normals is not None for m in meshes):
        nrm = np.concatenate([m.normals for m in meshes])
    return Mesh(pos, idx, nrm)


def quad(origin, u, v) -> Mesh:
    """Quadrilatère origin + s·u + t·v (s, t ∈ [0, 1]) ; normale = u × v."""
    o, u, v = (np.asarray(a, dtype=float) for a in (origin, u, v))
    return Mesh(np.array([o, o + u, o + u + v, o + v]), np.array([[0, 1, 2], [0, 2, 3]]))


def box(lo, hi) -> Mesh:
    """Pavé fermé, normales sortantes."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    p = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return Mesh(p, np.array(f)).orient_outward((lo + hi) / 2)


def uv_sphere(center, radius: float, n_phi: int = 64, n_theta: int = 32, smooth: bool = True,
              bump: float = 0.0, bump_freq: int = 0) -> Mesh:
    """Sphère maillée en grille (φ, θ), normales sortantes ; `bump` > 0 déforme le rayon
    (r (1 + bump sin(kφ) sin(kθ))) pour un maillage dense non trivial (banc d'essai)."""
    c = np.asarray(center, dtype=float)
    phi = np.linspace(0.0, 2 * np.pi, n_phi + 1)
    theta = np.linspace(0.0, np.pi, n_theta + 1)
    P, T = np.meshgrid(phi, theta, indexing="xy")
    r = radius * (1.0 + bump * np.sin(bump_freq * P) * np.sin(bump_freq * T)) if bump else radius
    dirs = np.stack([np.sin(T) * np.cos(P), np.cos(T), np.sin(T) * np.sin(P)], axis=-1)
    pos = (c + dirs * np.asarray(r)[..., None]).reshape(-1, 3)
    w = n_phi + 1
    i, j = np.meshgrid(np.arange(n_theta), np.arange(n_phi), indexing="ij")
    a = (i * w + j).ravel()
    b, cc, d = a + 1, a + w + 1, a + w
    tris = np.concatenate([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)])
    e1 = pos[tris[:, 1]] - pos[tris[:, 0]]
    e2 = pos[tris[:, 2]] - pos[tris[:, 0]]
    fn = np.cross(e1, e2)
    keep = np.linalg.norm(fn, axis=1) > 1e-10 * radius * radius      # pôles dégénérés
    tris, fn = tris[keep], fn[keep]
    flip = np.einsum("ij,ij->i", fn, pos[tris].mean(axis=1) - c) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    fn[flip] = -fn[flip]
    normals = None
    if smooth:
        if bump:
            normals = np.zeros_like(pos)
            for k in range(3):
                np.add.at(normals, tris[:, k], fn)                    # pondération par l'aire
        else:
            normals = pos - c
    return Mesh(pos, tris, normals)


def icosphere(center, radius: float, subdivisions: int = 3, smooth: bool = False) -> Mesh:
    """Icosaèdre subdivisé (repris de l'ancien geometry.py), fermé, normales sortantes."""
    t = (1.0 + 5 ** 0.5) / 2.0
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
         [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
         [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
         [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    verts = [np.array(p, dtype=float) / np.linalg.norm(p) for p in v]
    for _ in range(int(subdivisions)):
        cache, nf = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    unit = np.array(verts)
    c = np.asarray(center, dtype=float)
    m = Mesh(c + float(radius) * unit, np.array(f), unit if smooth else None)
    return m.orient_outward(c)


def capsule(p0, p1, radius: float, segments: int = 32, rings: int = 8) -> Mesh:
    """Capsule (cylindre de p0 à p1 fermé par deux demi-sphères), fermée, convexe, à
    facettes, normales sortantes (reprise de l'ancien geometry.py : tube lumineux)."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length <= 0 or radius <= 0:
        raise ValueError("p0 ≠ p1 et rayon > 0 requis")
    w = axis / length
    a = np.array([1.0, 0, 0]) if abs(w[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(w, a)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    # profil (rayon local, hauteur le long de l'axe), du pôle bas au pôle haut
    prof = [(radius * np.sin(th), -radius * np.cos(th)) for th in np.linspace(0, np.pi / 2, rings + 1)]
    prof += [(radius * np.cos(th), length + radius * np.sin(th)) for th in np.linspace(0, np.pi / 2, rings + 1)]
    phi = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    verts, faces, rows = [p0 - radius * w], [], []                # pôle bas
    for r, h in prof[1:-1]:
        rows.append(len(verts))
        for ph in phi:
            verts.append(p0 + h * w + r * (np.cos(ph) * u + np.sin(ph) * v))
    top = len(verts)
    verts.append(p1 + radius * w)                                  # pôle haut
    for k in range(segments):
        k2 = (k + 1) % segments
        faces.append([0, rows[0] + k2, rows[0] + k])
        faces.append([top, rows[-1] + k, rows[-1] + k2])
        for i in range(len(rows) - 1):
            a0, b0 = rows[i] + k, rows[i] + k2
            a1, b1 = rows[i + 1] + k, rows[i + 1] + k2
            faces += [[a0, b0, b1], [a0, b1, a1]]
    return Mesh(np.array(verts), np.array(faces)).orient_outward(0.5 * (p0 + p1))


def heightfield_solid(x, y, z, bounds=None, base: float = 0.0) -> Mesh:
    """Solide fermé {base ≤ Z ≤ z(x, y)} d'une carte de hauteur sur grille rectiligne
    (lithophanie) ; normales sortantes, sans doublon de sommet. Même triangulation que
    l'ancien geometry.py.

    x (W,), y (H,) : abscisses des colonnes et ordonnées des lignes, strictement croissantes
    (pas forcément régulières) ; z (H, W) : hauteur de la face supérieure, > base.
    bounds (x0, y0, x1, y1) : rectangle extérieur facultatif (cadre) ; la grille y est
    prolongée par ses valeurs de bord (bandes plates jusqu'au rectangle).
    Faces : dessus en grille (2 triangles par maille), parois verticales le long du
    contour, fond plan en éventail depuis le centre du contour."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    if z.shape != (len(y), len(x)) or len(x) < 2 or len(y) < 2:
        raise ValueError("z doit être (len(y), len(x)), au moins 2 × 2")
    if (np.diff(x) <= 0).any() or (np.diff(y) <= 0).any():
        raise ValueError("x et y doivent être strictement croissants")
    if bounds is not None:
        x0, y0, x1, y1 = map(float, bounds)
        if not (x0 < x[0] and x[-1] < x1 and y0 < y[0] and y[-1] < y1):
            raise ValueError("bounds doit entourer strictement la grille")
        x = np.concatenate([[x0], x, [x1]])
        y = np.concatenate([[y0], y, [y1]])
        z = np.pad(z, 1, mode="edge")
    if (z <= base).any():
        raise ValueError("z doit être strictement au-dessus de base")
    H, W = z.shape
    X, Y = np.meshgrid(x, y)
    top = np.stack([X.ravel(), Y.ravel(), z.ravel()], axis=-1)
    idx = np.arange(H * W).reshape(H, W)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    faces = [np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]
    # contour dans le sens trigonométrique vu de +Z (sans répéter les coins)
    ring = np.concatenate([idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]])
    n = len(ring)
    bottom = top[ring].copy()
    bottom[:, 2] = base
    centre = np.array([[0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1]), base]])
    p, q = ring, np.roll(ring, -1)                       # arêtes du contour, dessus
    P = H * W + np.arange(n)
    Q = H * W + np.roll(np.arange(n), -1)                # mêmes arêtes, au fond
    C = np.full(n, H * W + n)
    faces += [np.stack([p, P, Q], -1), np.stack([p, Q, q], -1), np.stack([C, Q, P], -1)]
    return Mesh(np.vstack([top, bottom, centre]), np.vstack(faces))


def lathe(profile, segments: int = 64, center=(0.0, 0.0, 0.0), smooth: bool = True) -> Mesh:
    """Solide de révolution autour de l'axe y passant par `center`. `profile` : contour fermé
    du demi-plan méridien, suite de points (r, y) qui part de l'axe (r = 0) et y revient (r = 0
    aux deux bouts seulement, r > 0 ailleurs) ; maillage fermé, normales sortantes quel que soit
    le sens de parcours. smooth : normales d'ombrage ∝ moyenne des normales des facettes
    voisines, calculées séparément de part et d'autre des arêtes vives (angle > 30° dans le
    profil), pour garder les bords nets (rebord d'un verre)."""
    prof = np.asarray(profile, dtype=float)
    if prof.ndim != 2 or prof.shape[1] != 2 or len(prof) < 3:
        raise ValueError("profile : au moins 3 points (r, y)")
    if prof[0, 0] != 0 or prof[-1, 0] != 0 or (prof[1:-1, 0] <= 0).any():
        raise ValueError("profile : r = 0 aux deux bouts seulement")
    c = np.asarray(center, dtype=float)
    phi = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    cs, sn = np.cos(phi), np.sin(phi)
    inner = prof[1:-1]
    m = len(inner)
    ring = np.stack([inner[:, 0:1] * cs, np.repeat(inner[:, 1:2], segments, 1), inner[:, 0:1] * sn], -1)
    pos = np.concatenate([[[0.0, prof[0, 1], 0.0]], ring.reshape(-1, 3), [[0.0, prof[-1, 1], 0.0]]]) + c
    top = 1 + m * segments
    k = np.arange(segments)
    k2 = (k + 1) % segments
    faces = [np.stack([np.zeros(segments, int), 1 + k, 1 + k2], -1),
             np.stack([np.full(segments, top), 1 + (m - 1) * segments + k2, 1 + (m - 1) * segments + k], -1)]
    for i in range(m - 1):
        a, b = 1 + i * segments + k, 1 + i * segments + k2
        a1, b1 = a + segments, b + segments
        faces += [np.stack([a, a1, b1], -1), np.stack([a, b1, b], -1)]
    idx = np.concatenate(faces)
    t = pos[idx]
    vol = np.einsum("ij,ij->i", t[:, 0] - c, np.cross(t[:, 1] - c, t[:, 2] - c)).sum()
    if vol < 0:
        idx = idx[:, [0, 2, 1]]
    mesh = Mesh(pos, idx)
    if not smooth:
        return mesh
    # normales du profil (2D) par segment, moyennées aux sommets sauf aux arêtes vives :
    # les sommets d'une arête vive sont dédoublés (une copie par côté)
    seg = np.diff(prof, axis=0)
    sgn = 1.0 if vol >= 0 else -1.0
    n2 = sgn * np.stack([seg[:, 1], -seg[:, 0]], -1)          # normale sortante (r, y)
    n2 /= np.linalg.norm(n2, axis=1, keepdims=True)
    pts, nrm, rows = [], [], []                               # rangées (r, y, n_r, n_y)
    for j in range(1, len(prof) - 1):
        na, nb = n2[j - 1], n2[j]
        if na @ nb < np.cos(np.radians(30.0)):
            rows.append([(prof[j], na, "fin"), (prof[j], nb, "debut")])
        else:
            n = na + nb
            rows.append([(prof[j], n / np.linalg.norm(n), "les deux")])
    verts = [np.array([0.0, prof[0, 1], 0.0])]
    vnrm = [np.array([0.0, np.sign(n2[0, 1]) or -1.0, 0.0])]
    ring_start = []                                           # pour chaque rangée : (début, fin)
    for row in rows:
        ids = {}
        for p, n, role in row:
            ids[role] = len(verts)
            for q in range(segments):
                verts.append(np.array([p[0] * cs[q], p[1], p[0] * sn[q]]))
                vnrm.append(np.array([n[0] * cs[q], n[1], n[0] * sn[q]]))
        both = ids.get("les deux")
        ring_start.append((ids.get("fin", both), ids.get("debut", both)))
    verts.append(np.array([0.0, prof[-1, 1], 0.0]))
    vnrm.append(np.array([0.0, np.sign(n2[-1, 1]) or 1.0, 0.0]))
    last = len(verts) - 1
    f = [np.stack([np.zeros(segments, int), ring_start[0][0] + k, ring_start[0][0] + k2], -1),
         np.stack([np.full(segments, last), ring_start[-1][1] + k2, ring_start[-1][1] + k], -1)]
    for i in range(len(rows) - 1):
        a, b = ring_start[i][1] + k, ring_start[i][1] + k2
        a1, b1 = ring_start[i + 1][0] + k, ring_start[i + 1][0] + k2
        f += [np.stack([a, a1, b1], -1), np.stack([a, b1, b], -1)]
    idx2 = np.concatenate(f)
    if vol < 0:
        idx2 = idx2[:, [0, 2, 1]]
    return Mesh(np.array(verts) + c, idx2, np.array(vnrm))


def rounded_rect_frame(half_w: float, half_d: float, corner_r: float, corner_segments: int = 16,
                       side_segments: tuple[int, int] = (2, 2)) -> tuple[np.ndarray, np.ndarray]:
    """Contour d'un rectangle arrondi (plan xz), demi-côtés half_w (x) et half_d (z), rayon de
    coin corner_r : points C_k du « squelette » (rectangle de demi-côtés half − corner_r, côtés
    subdivisés, coins réduits à leur centre) et normales sortantes unitaires N_k, tels que le
    contour décalé de s soit C_k + (corner_r + s) N_k (offset exact d'un rectangle arrondi).
    Sens trigonométrique vu de +y, comme `lathe` (x = r cos φ, z = r sin φ)."""
    a, b = half_w - corner_r, half_d - corner_r
    if not (a >= 0 and b >= 0 and corner_r > 0):
        raise ValueError("0 < corner_r ≤ min(half_w, half_d) requis")
    nw, nd = side_segments
    C, N = [], []

    def side(p0, p1, n, count):
        for t in np.arange(count) / count:
            C.append(np.asarray(p0) * (1 - t) + np.asarray(p1) * t)
            N.append(n)

    def arc(c, a0):
        for t in np.arange(corner_segments) / corner_segments:
            ang = a0 + t * np.pi / 2
            C.append(np.asarray(c, float))
            N.append((np.cos(ang), np.sin(ang)))

    side((a, -b), (a, b), (1.0, 0.0), nd)
    arc((a, b), 0.0)
    side((a, b), (-a, b), (0.0, 1.0), nw)
    arc((-a, b), np.pi / 2)
    side((-a, b), (-a, -b), (-1.0, 0.0), nd)
    arc((-a, -b), np.pi)
    side((-a, -b), (a, -b), (0.0, -1.0), nw)
    arc((a, -b), 1.5 * np.pi)
    return np.array(C, float), np.array(N, float)


def rounded_rect_lathe(profile, half_w: float, half_d: float, corner_r: float, corner_segments: int = 16,
                       side_segments: tuple[int, int] = (2, 2), center=(0.0, 0.0, 0.0),
                       smooth: bool = True, sharp_deg: float = 30.0) -> Mesh:
    """« Tour » à section de rectangle arrondi (scène « boîte ») : comme `lathe`, mais chaque
    point (s, y) du profil donne le contour du rectangle arrondi (half_w, half_d, corner_r)
    DÉCALÉ de s (s > 0 vers l'extérieur ; corner_r + s > 0 requis), à la hauteur y. Parois
    d'épaisseur constante, dépouille, congés : un profil 2D suffit, et le décalage d'une
    surface le long de sa normale se fait dans le plan (s, y). Le premier et le dernier point
    sont fermés par des faces planes (éventail depuis le centre du contour) : maillage fermé,
    normales sortantes quel que soit le sens de parcours. smooth : normales d'ombrage comme
    `lathe` (moyennes, arêtes vives au-delà de sharp_deg dédoublées, faces planes comprises)."""
    prof = np.asarray(profile, dtype=float)
    if prof.ndim != 2 or prof.shape[1] != 2 or len(prof) < 2:
        raise ValueError("profile : au moins 2 points (s, y)")
    if (corner_r + prof[:, 0] <= 0).any():
        raise ValueError("corner_r + s > 0 requis en tout point du profil")
    C, Nk = rounded_rect_frame(half_w, half_d, corner_r, corner_segments, side_segments)
    K = len(C)
    c = np.asarray(center, dtype=float)
    k = np.arange(K)
    k2 = (k + 1) % K

    def ring(s, y, ns=None, ny=None):
        r = corner_r + s
        p = np.stack([C[:, 0] + r * Nk[:, 0], np.full(K, y), C[:, 1] + r * Nk[:, 1]], -1)
        if ns is None:
            return p
        return p, np.stack([ns * Nk[:, 0], np.full(K, ny), ns * Nk[:, 1]], -1)

    # orientation : volume signé du maillage brut (anneaux + éventails)
    raw = np.concatenate([[[0.0, prof[0, 1], 0.0]], *[ring(s, y) for s, y in prof], [[0.0, prof[-1, 1], 0.0]]])
    last = len(raw) - 1
    faces = [np.stack([np.zeros(K, int), 1 + k, 1 + k2], -1),
             np.stack([np.full(K, last), 1 + (len(prof) - 1) * K + k2, 1 + (len(prof) - 1) * K + k], -1)]
    for i in range(len(prof) - 1):
        a, b = 1 + i * K + k, 1 + i * K + k2
        faces += [np.stack([a, a + K, b + K], -1), np.stack([a, b + K, b], -1)]
    idx = np.concatenate(faces)
    t = raw[idx]
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()
    sgn = 1.0 if vol >= 0 else -1.0
    if not smooth:
        return Mesh(raw + c, idx if vol >= 0 else idx[:, [0, 2, 1]])
    # normales du profil par segment, faces planes des bouts comprises (points virtuels vers le centre)
    ext = np.concatenate([[prof[0] - (1.0, 0.0)], prof, [prof[-1] - (1.0, 0.0)]])
    seg = np.diff(ext, axis=0)
    n2 = sgn * np.stack([seg[:, 1], -seg[:, 0]], -1)
    n2 /= np.linalg.norm(n2, axis=1, keepdims=True)
    cos_sharp = np.cos(np.radians(sharp_deg))
    verts, vnrm, starts = [np.array([[0.0, prof[0, 1], 0.0]])], [np.array([[0.0, n2[0, 1], 0.0]])], []
    count = 1
    for j, (s, y) in enumerate(prof):
        na, nb = n2[j], n2[j + 1]
        if na @ nb < cos_sharp:
            ids = []
            for n in (na, nb):
                p, nn = ring(s, y, *n)
                verts.append(p), vnrm.append(nn)
                ids.append(count)
                count += K
            starts.append(tuple(ids))
        else:
            n = (na + nb) / np.linalg.norm(na + nb)
            p, nn = ring(s, y, *n)
            verts.append(p), vnrm.append(nn)
            starts.append((count, count))
            count += K
    verts.append(np.array([[0.0, prof[-1, 1], 0.0]]))
    vnrm.append(np.array([[0.0, n2[-1, 1], 0.0]]))
    last = count
    f = [np.stack([np.zeros(K, int), starts[0][0] + k, starts[0][0] + k2], -1),
         np.stack([np.full(K, last), starts[-1][1] + k2, starts[-1][1] + k], -1)]
    for i in range(len(prof) - 1):
        a, b = starts[i][1] + k, starts[i][1] + k2
        a1, b1 = starts[i + 1][0] + k, starts[i + 1][0] + k2
        f += [np.stack([a, a1, b1], -1), np.stack([a, b1, b], -1)]
    idx2 = np.concatenate(f)
    if vol < 0:
        idx2 = idx2[:, [0, 2, 1]]
    return Mesh(np.concatenate(verts) + c, idx2, np.concatenate(vnrm))
