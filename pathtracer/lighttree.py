"""
Arbre de sources avec cônes d'orientation (d'après le BVHLightSampler de pbrt-v4).

Constructeur et importance de référence en numpy (float64) ; les nœuds sont stockés en
float32, 64 octets chacun, lus tels quels par le GPU.

- disposition en profondeur d'abord : enfant gauche = i + 1, enfant droit = `child_or_light`
  d'un nœud interne ; feuille : `leaf` = 1, sources `perm[child_or_light : child_or_light + count]`
  (au plus `leaf_size`, toutes du même émetteur ; dans la feuille, choix ∝ puissance) ;
- piste de bits d'une source : bit k (poids faible = niveau de la racine) = 1 si l'on
  descend à droite au niveau k ;
- importance : borne conservatrice de l'éclairement qu'un nœud peut apporter en (p, n) ;
  nulle seulement si aucune source du nœud ne peut éclairer p (écarts voulus avec pbrt :
  d² = max(|p − pc|², r²), et normale à un seul côté).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .scene import LIGHT_SPHERE, LIGHT_TRIANGLE

NODE_DTYPE = np.dtype([("bmin", "<f4", 3), ("phi", "<f4"), ("bmax", "<f4", 3), ("cos_o", "<f4"),
                       ("w", "<f4", 3), ("cos_e", "<f4"), ("child_or_light", "<u4"), ("leaf", "<u4"),
                       ("count", "<u4"), ("pad", "<u4")])

N_BUCKETS = 12
CONE_PAD = 1e-5          # élargissement du cône d'une union (absorbe l'arrondi float32), en rad
PI = math.pi


@dataclass
class LightTree:
    nodes: np.ndarray        # (n_nodes,) NODE_DTYPE ; racine = 0
    bit_trails: np.ndarray   # (n_lights,) uint32 : piste de bits vers la feuille de chaque source
    depth: int               # profondeur max d'une feuille (racine = 0)
    perm: np.ndarray         # (n_lights,) uint32 : sources rangées feuille par feuille
    light_phi: np.ndarray    # (n_lights,) float32 : puissance relative de chaque source (pmf de la table)

    def gpu_index(self) -> np.ndarray:
        """Tampon `light_trails` du GPU : pistes de bits puis permutation (2 × n_lights)."""
        return np.concatenate([self.bit_trails, self.perm]).astype(np.uint32)


# Bornes d'un ensemble de sources : (bmin, bmax, phi, w, cos_o, cos_e), bmin/bmax/w en ndarray(3,).

def _acos(x: float) -> float:
    return math.acos(max(-1.0, min(1.0, x)))


def _cone_union(wa, ca, wb, cb):
    """Union de deux cônes (DirectionCone::Union de pbrt-v4) ; renvoie (w, cos_o)."""
    if ca <= -1.0 or cb <= -1.0:
        return wa, -1.0
    ta, tb = _acos(ca), _acos(cb)
    td = _acos(float(np.dot(wa, wb)))
    if min(td + tb, PI) <= ta:
        return wa, ca
    if min(td + ta, PI) <= tb:
        return wb, cb
    to = (ta + td + tb) / 2
    if to >= PI:
        return wa, -1.0
    wr = np.cross(wa, wb)
    n2 = float(np.dot(wr, wr))
    if n2 < 1e-18:                                   # w parallèles ou opposés
        return wa, -1.0
    k = wr / math.sqrt(n2)
    tr = to - ta
    c, s = math.cos(tr), math.sin(tr)
    w = wa * c + np.cross(k, wa) * s + k * float(np.dot(k, wa)) * (1 - c)     # Rodrigues
    w = w / np.linalg.norm(w)
    to += CONE_PAD
    if to >= PI:
        return wa, -1.0
    return w, math.cos(to)


def _union(A, B):
    w, co = _cone_union(A[3], A[4], B[3], B[4])
    return (np.minimum(A[0], B[0]), np.maximum(A[1], B[1]), A[2] + B[2], w, co, min(A[5], B[5]))


def _cost(B, dim: int) -> float:
    """Coût d'un côté d'une coupe (EvaluateCost de pbrt-v4)."""
    bmin, bmax, phi, _, cos_o, cos_e = B
    to, te = _acos(cos_o), _acos(cos_e)
    tw = min(to + te, PI)
    m_omega = 2 * PI * (1 - math.cos(to)) + PI / 2 * (
        2 * tw * math.sin(to) - math.cos(to - 2 * tw) - 2 * to * math.sin(to) + math.cos(to))
    d = bmax - bmin
    kr = float(d.max() / d[dim]) if d[dim] > 0 else 1.0
    area = 2 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
    return float(phi * m_omega * kr * area)


def _leaf_bounds(c):
    """Bornes de chaque source (liste de tuples, float64)."""
    out = []
    for L in c.lights:
        a = np.asarray(L["a"], dtype=np.float64)
        phi = float(L["pmf"])
        if int(L["type"]) == LIGHT_SPHERE:
            out.append((a[:3] - a[3], a[:3] + a[3], phi, np.array([0.0, 0.0, 1.0]), -1.0, 0.0))
        elif int(L["type"]) == LIGHT_TRIANGLE:
            b = np.asarray(L["b"], dtype=np.float64)[:3]
            cc = np.asarray(L["c"], dtype=np.float64)[:3]
            v = np.array([a[:3], a[:3] + b, a[:3] + cc])
            nl = np.cross(b, cc)
            ln = np.linalg.norm(nl)
            w = nl / ln if ln > 0 else np.array([0.0, 0.0, 1.0])
            out.append((v.min(0), v.max(0), phi, w, 1.0, 0.0))
        else:
            raise ValueError(f"type de source inconnu : {L['type']}")
    return out


def _fold(bounds, ids):
    B = bounds[ids[0]]
    for i in ids[1:]:
        B = _union(B, bounds[i])
    return B


def _best_split(bounds, centroids, ids):
    """Meilleure coupe (axe, seau) par SAH à 12 seaux ; None si les centroïdes sont confondus."""
    ids = np.asarray(ids)
    cen = centroids[ids]
    lo, hi = cen.min(0), cen.max(0)
    best = None                                          # (coût, axe, seau)
    for dim in range(3):
        ext = hi[dim] - lo[dim]
        if ext <= 0:
            continue
        bk = np.minimum(((cen[:, dim] - lo[dim]) / ext * N_BUCKETS).astype(int), N_BUCKETS - 1)
        groups = [ids[bk == k].tolist() for k in range(N_BUCKETS)]
        B = [_fold(bounds, g) if g else None for g in groups]
        counts = np.cumsum([len(g) for g in groups])
        total = counts[-1]
        left, acc = [None] * N_BUCKETS, None             # unions préfixe
        for k in range(N_BUCKETS):
            if B[k] is not None:
                acc = B[k] if acc is None else _union(acc, B[k])
            left[k] = acc
        right, acc = [None] * N_BUCKETS, None            # unions suffixe
        for k in range(N_BUCKETS - 1, -1, -1):
            if B[k] is not None:
                acc = B[k] if acc is None else _union(acc, B[k])
            right[k] = acc
        for k in range(N_BUCKETS - 1):
            if counts[k] == 0 or counts[k] == total:
                continue
            cost = _cost(left[k], dim) + _cost(right[k + 1], dim)
            if best is None or cost < best[0]:
                best = (cost, dim, k)
    if best is None:
        return None
    _, dim, k = best
    ext = hi[dim] - lo[dim]
    bk = np.minimum(((cen[:, dim] - lo[dim]) / ext * N_BUCKETS).astype(int), N_BUCKETS - 1)
    return ids[bk <= k].tolist(), ids[bk > k].tolist()


def _clusters(centroids, emitter, leaf_size):
    """Paquets d'au plus `leaf_size` sources d'un même émetteur, spatialement compacts (coupes
    médianes récursives selon le plus grand écart des centroïdes) : sans eux, le coût
    d'orientation détache les triangles d'un émetteur courbe deux par deux (arbre en peigne,
    22 niveaux pour l'intérieur)."""
    out = []

    def cut(ids):
        if len(ids) <= leaf_size:
            out.append(ids)
            return
        cen = centroids[ids]
        dim = int(np.argmax(cen.max(0) - cen.min(0)))
        order = np.argsort(cen[:, dim], kind="stable")
        h = len(ids) // 2
        cut([ids[k] for k in order[:h]])
        cut([ids[k] for k in order[h:]])

    for e in np.unique(emitter):
        cut(np.nonzero(emitter == e)[0].tolist())
    return out


def build_light_tree(c, leaf_size: int = 1) -> LightTree:
    """Construit l'arbre des sources de la scène compilée `c`. Les sources d'un même émetteur
    sont d'abord groupées en paquets compacts d'au plus `leaf_size` (une feuille par paquet ;
    dans la feuille, choix ∝ puissance), puis l'arbre est construit sur les paquets (coût de
    surface et d'orientation de pbrt-v4). leaf_size = 1 : une source par feuille, comme pbrt-v4."""
    n = int(c.n_lights)
    if n == 0:
        raise ValueError("scène sans source : pas d'arbre de sources")
    if leaf_size < 1:
        raise ValueError("leaf_size ≥ 1")
    lb = _leaf_bounds(c)
    lc = np.array([(b[0] + b[1]) / 2 for b in lb])
    emitter = (np.asarray(c.light_emitter) if getattr(c, "light_emitter", None) is not None
               else np.arange(n))
    units = _clusters(lc, emitter, leaf_size) if leaf_size > 1 else [[l] for l in range(n)]
    bounds = [_fold(lb, u) for u in units]                # bornes d'un paquet
    centroids = np.array([(b[0] + b[1]) / 2 for b in bounds])
    nodes: list = []                                     # (bornes, child_or_light, leaf, count)
    trails = np.zeros(n, dtype=np.uint32)
    perm: list = []
    max_depth = [0]

    def build(ids, trail, level):
        i = len(nodes)
        if len(ids) == 1:
            members = units[ids[0]]
            nodes.append([bounds[ids[0]], len(perm), 1, len(members)])
            perm.extend(members)
            trails[members] = trail
            max_depth[0] = max(max_depth[0], level)
            return i, bounds[ids[0]]
        if level >= 31:
            raise ValueError("arbre de sources trop profond pour une piste de bits de 32 bits")
        split = _best_split(bounds, centroids, ids)
        if split is None:                                # centroïdes confondus : milieu de la liste
            h = len(ids) // 2
            split = (list(ids[:h]), list(ids[h:]))
        nodes.append(None)
        _, bl = build(split[0], trail, level + 1)
        j, br = build(split[1], trail | (1 << level), level + 1)
        B = _union(bl, br)
        nodes[i] = [B, j, 0, 0]
        return i, B

    build(list(range(len(units))), 0, 0)
    arr = np.zeros(len(nodes), dtype=NODE_DTYPE)
    for i, (B, cl, leaf, cnt) in enumerate(nodes):
        arr[i]["bmin"], arr[i]["bmax"], arr[i]["phi"] = B[0], B[1], B[2]
        arr[i]["w"], arr[i]["cos_o"], arr[i]["cos_e"] = B[3], B[4], B[5]
        arr[i]["child_or_light"], arr[i]["leaf"], arr[i]["count"] = cl, leaf, cnt
    return LightTree(arr, trails, max_depth[0], np.array(perm, np.uint32),
                     np.asarray(c.lights["pmf"], np.float32))


def _in_leaf(tree, i, light) -> float:
    """Probabilité de `light` dans la feuille i : pmf_l / φ_feuille (mêmes float32 que le GPU)."""
    return float(np.float32(tree.light_phi[light]) / np.float32(tree.nodes[i]["phi"]))


def importance(node, p, n) -> float:
    """Importance du nœud en p (normale n, éventuellement nulle) ; 0 seulement si inatteignable."""
    bmin = np.asarray(node["bmin"], dtype=np.float64)
    bmax = np.asarray(node["bmax"], dtype=np.float64)
    phi = float(node["phi"])
    w = np.asarray(node["w"], dtype=np.float64)
    cos_o, cos_e = float(node["cos_o"]), float(node["cos_e"])
    p = np.asarray(p, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    pc = (bmin + bmax) / 2
    r2 = float(np.dot(bmax - bmin, bmax - bmin)) / 4
    v = p - pc
    dist2 = float(np.dot(v, v))
    d2 = max(dist2, r2)
    if dist2 > 0:
        wi = v / math.sqrt(dist2)
    else:
        wi = np.array([0.0, 0.0, 1.0])
    if dist2 < r2 or dist2 == 0:
        theta_b = PI
    else:
        theta_b = math.asin(min(1.0, math.sqrt(r2 / dist2)))
    theta_o = _acos(cos_o)
    theta_w = _acos(float(np.dot(w, wi)))
    theta_x = max(0.0, theta_w - theta_o)
    theta_p = max(0.0, theta_x - theta_b)
    if math.cos(theta_p) <= cos_e:
        return 0.0
    imp = phi * math.cos(theta_p) / d2 if d2 > 0 else float("inf")
    if np.any(n):
        theta_i = _acos(float(np.dot(-wi, n)))
        t = theta_i - theta_b
        if t >= PI / 2:
            return 0.0
        imp *= math.cos(max(0.0, t))
    return max(imp, 0.0)


def importance_all(nodes, p, n) -> np.ndarray:
    """`importance` de tous les nœuds à la fois (même calcul, vectorisé ; tests)."""
    f = lambda k: np.asarray(nodes[k], dtype=np.float64)
    bmin, bmax, phi, w, cos_o, cos_e = f("bmin"), f("bmax"), f("phi"), f("w"), f("cos_o"), f("cos_e")
    p = np.asarray(p, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    pc = (bmin + bmax) / 2
    r2 = np.einsum("ij,ij->i", bmax - bmin, bmax - bmin) / 4
    v = p - pc
    dist2 = np.einsum("ij,ij->i", v, v)
    d2 = np.maximum(dist2, r2)
    with np.errstate(divide="ignore", invalid="ignore"):
        wi = np.where(dist2[:, None] > 0, v / np.sqrt(dist2)[:, None], np.array([0.0, 0.0, 1.0]))
        inside = (dist2 < r2) | (dist2 == 0)
        theta_b = np.where(inside, PI, np.arcsin(np.minimum(1.0, np.sqrt(np.where(inside, 0.0, r2 / dist2)))))
    theta_o = np.arccos(np.clip(cos_o, -1, 1))
    theta_w = np.arccos(np.clip(np.einsum("ij,ij->i", w, wi), -1, 1))
    theta_p = np.maximum(0.0, np.maximum(0.0, theta_w - theta_o) - theta_b)
    cp = np.cos(theta_p)
    with np.errstate(divide="ignore"):
        imp = np.where(d2 > 0, phi * cp / d2, np.inf)
    imp = np.where(cp <= cos_e, 0.0, imp)
    if np.any(n):
        t = np.arccos(np.clip(-wi @ n, -1, 1)) - theta_b
        imp = np.where(t >= PI / 2, 0.0, imp * np.cos(np.maximum(0.0, t)))
    return np.maximum(imp, 0.0)


def _child_probs(tree, i, p, n):
    a, b = i + 1, int(tree.nodes[i]["child_or_light"])
    ia, ib = importance(tree.nodes[a], p, n), importance(tree.nodes[b], p, n)
    s = ia + ib
    # Les bornes d'un parent étant plus lâches que celles des enfants, un nœud d'importance > 0
    # peut avoir deux enfants d'importance nulle : on répartit alors 1/2, 1/2 (sources
    # inatteignables, contribution nulle) pour ne pas perdre de masse de probabilité.
    return (a, b, ia / s, ib / s) if s > 0 else (a, b, 0.5, 0.5)


def tree_pmf_all(tree, p, n) -> np.ndarray:
    """pmf de chaque source au point p (normale n) : produit des probabilités le long du chemin."""
    nodes = tree.nodes
    pmf = np.zeros(len(tree.perm), dtype=np.float64)
    imp = importance_all(nodes, p, n)
    if imp[0] <= 0.0:
        return pmf
    leaf, col = nodes["leaf"], nodes["child_or_light"]
    stack = [(0, 1.0)]
    while stack:
        i, pr = stack.pop()
        if leaf[i]:
            for l in tree.perm[int(col[i]): int(col[i]) + int(nodes[i]["count"])]:
                pmf[int(l)] = pr * _in_leaf(tree, i, int(l))
            continue
        a, b = i + 1, int(col[i])
        s = imp[a] + imp[b]
        pa, pb = (imp[a] / s, imp[b] / s) if s > 0 else (0.5, 0.5)     # comme _child_probs
        if pa > 0:
            stack.append((a, pr * pa))
        if pb > 0:
            stack.append((b, pr * pb))
    return pmf


def tree_pmf(tree, light, p, n) -> float:
    """pmf d'une source en suivant sa piste de bits (même valeur que tree_pmf_all[light])."""
    nodes = tree.nodes
    if importance(nodes[0], p, n) <= 0.0:
        return 0.0
    i, trail, pr = 0, int(tree.bit_trails[light]), 1.0
    while not nodes[i]["leaf"]:
        a, b, pa, pb = _child_probs(tree, i, p, n)
        if trail & 1:
            i, pr = b, pr * pb
        else:
            i, pr = a, pr * pa
        if pr == 0.0:
            return 0.0
        trail >>= 1
    return pr * _in_leaf(tree, i, light)
