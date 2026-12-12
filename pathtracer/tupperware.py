"""Boîte alimentaire en verre et son eau (scène « boîte »), en MILLIMÈTRES.

Cotes : pages produit IKEA 365+ (boîte rectangulaire en verre, 1,0 L, 21 × 15 cm ; hauteur
6 cm ou 7 cm selon les pages, « heat resistant glass »), lues le 2026-12-11. Aucune autre
cote n'est publiée : épaisseurs, rayons, dépouille et hauteur du corps en verre sont ESTIMÉS
(valeurs ci-dessous). Hypothèse : les 6–7 cm comptent le couvercle ; un corps de 52 mm donne
une cavité de ≈ 1,2 L au ras du bord, soit 1,0 L rempli aux ≈ 85 % (tests/test_tupperware.py).

Construction : `rounded_rect_lathe` (geometry.py) sur des profils (s, y) — s : décalage du
contour de la lèvre extérieure (rectangle arrondi), y : hauteur au-dessus du plan de pose.

Eau : la cavité décalée de `bite` DANS le verre jusqu'à la ligne de contact (volumes
imbriqués : le verre, plus prioritaire, l'emporte ; pas de surfaces confondues), puis le
ménisque, puis le plan libre. Ménisque : profil exact sur une paroi plane verticale
(équation de Laplace 2D), x(z) = ℓc [arcch(2ℓc/z) − √(4 − z²/ℓc²)] − x(h₀), h₀ = ℓc √(2(1 − sin θ)),
ℓc = √(γ/(ρ g)) ; vérifié contre l'intégration numérique de l'équation (tests). La dépouille
δ de la paroi est prise en compte par l'angle de contact effectif θ + δ (approximation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Mesh, rounded_rect_lathe


@dataclass
class BoxDims:
    """Cotes du corps en verre (mm). Valeurs ESTIMÉES sauf la longueur et la largeur."""
    length: float = 208.0          # x, hors tout à la lèvre (21 cm publiés, couvercle compris)
    width: float = 148.0           # z (15 cm publiés)
    height: float = 52.0           # corps en verre seul (hypothèse : 6–7 cm avec couvercle)
    corner_r: float = 22.0         # rayon des coins vus de dessus, à la lèvre, extérieur
    draft_deg: float = 5.0         # dépouille des parois
    wall: float = 4.5              # épaisseur des parois (perpendiculaire)
    bottom: float = 5.0            # épaisseur du fond
    fillet_out: float = 9.0        # congé extérieur fond / paroi
    fillet_in: float = 8.0         # congé intérieur fond / paroi
    corner_segments: int = 24      # segments par coin (vu de dessus)
    arc_segments: int = 12         # segments par congé (profil)

    @property
    def tan_d(self):
        return np.tan(np.radians(self.draft_deg))

    @property
    def cos_d(self):
        return np.cos(np.radians(self.draft_deg))

    def s_out(self, y):
        """Décalage de la paroi extérieure à la hauteur y (0 à la lèvre)."""
        return (np.asarray(y, float) - self.height) * self.tan_d

    def s_in(self, y):
        """Décalage de la paroi intérieure à la hauteur y."""
        return self.s_out(y) - self.wall / self.cos_d

    def frame(self):
        return dict(half_w=self.length / 2, half_d=self.width / 2, corner_r=self.corner_r,
                    corner_segments=self.corner_segments)


def _arc(center, r, a0, a1, n):
    t = np.linspace(a0, a1, n + 1)
    return np.stack([center[0] + r * np.cos(t), center[1] + r * np.sin(t)], -1)


def inner_profile(d: BoxDims, offset: float = 0.0, y_top: float | None = None) -> np.ndarray:
    """Surface intérieure (cavité), du centre du fond jusqu'à y_top (défaut : départ de la
    lèvre), décalée de `offset` vers le verre (normale sortante de la cavité). Points (s, y)."""
    dl = np.radians(d.draft_deg)
    R = d.fillet_in
    yc = d.bottom + R
    sc = d.s_in(yc) - R / d.cos_d                      # centre du congé (dans la cavité)
    arc = _arc((sc, yc), R + offset, -np.pi / 2, -dl, d.arc_segments)      # fond → paroi
    r_rim = d.wall / 2
    y_rim = d.height - r_rim - r_rim * np.sin(dl)      # tangence paroi / lèvre
    y_top = y_rim if y_top is None else y_top
    wall_top = np.array([d.s_in(y_top) + offset / d.cos_d, y_top])
    return np.concatenate([arc, [wall_top]])


def glass_profile(d: BoxDims) -> np.ndarray:
    """Profil fermé du verre : fond extérieur (centre) → congé → paroi extérieure → lèvre
    (demi-cercle) → paroi intérieure → congé intérieur → fond intérieur (centre)."""
    dl = np.radians(d.draft_deg)
    R = d.fillet_out
    sc = (R - d.height) * d.tan_d - R / d.cos_d
    outer = _arc((sc, R), R, -np.pi / 2, -dl, d.arc_segments)
    r = d.wall / 2
    y0 = d.height - r - r * np.sin(dl)                 # tangence extérieure de la lèvre
    c = (d.s_out(y0) - r * np.cos(dl), y0 + r * np.sin(dl))
    rim = _arc(c, r, -dl, np.pi - dl, 2 * d.arc_segments)
    inner = inner_profile(d)[::-1]
    return np.concatenate([outer, rim, inner[1:]])


def glass_mesh(d: BoxDims) -> Mesh:
    return rounded_rect_lathe(glass_profile(d), **d.frame())


# ---------------------------------------------------------------------------------------
# Eau et ménisque
# ---------------------------------------------------------------------------------------
@dataclass
class Meniscus:
    gamma: float = 0.030           # N/m, eau + liquide vaisselle (à confirmer par la source)
    rho: float = 1000.0            # kg/m³
    g: float = 9.81                # m/s²
    contact_deg: float = 10.0      # angle de contact sur le verre propre (illustratif)

    @property
    def lc(self) -> float:
        """Longueur capillaire (mm)."""
        return 1e3 * np.sqrt(self.gamma / (self.rho * self.g))

    def h0(self, draft_deg: float = 0.0) -> float:
        th = np.radians(self.contact_deg + draft_deg)
        return self.lc * np.sqrt(2.0 * (1.0 - np.sin(th)))

    def x_of_z(self, z, h0: float) -> np.ndarray:
        """Distance à la paroi (mm) où la surface est à la hauteur z (0 < z ≤ h0)."""
        lc = self.lc
        f = lambda v: lc * (np.arccosh(2.0 * lc / v) - np.sqrt(4.0 - (v / lc) ** 2))
        return f(np.asarray(z, float)) - f(h0)


def water_profile(d: BoxDims, level: float, men: Meniscus, bite: float = 0.2,
                  z_min: float = 2e-3, n_men: int = 40) -> tuple[np.ndarray, float]:
    """Profil de l'eau (niveau libre `level`, mm au-dessus du plan de pose) : cavité décalée
    de `bite` dans le verre jusqu'à la ligne de contact, puis ménisque jusqu'à z = z_min
    (au-delà : plan). Renvoie (profil, hauteur de la ligne de contact)."""
    h0 = men.h0(d.draft_deg)
    y_c = level + h0
    cav = inner_profile(d, offset=bite, y_top=y_c)
    s_wall = float(d.s_in(y_c))
    z = h0 * np.exp(-np.linspace(0.0, np.log(h0 / z_min), n_men))        # dense près de la paroi
    x = men.x_of_z(z, h0)
    men_pts = np.stack([s_wall - x, level + z], -1)
    return np.concatenate([cav, men_pts]), y_c


def water_mesh(d: BoxDims, level: float, men: Meniscus | None = None, bite: float = 0.2) -> Mesh:
    prof, _ = water_profile(d, level, men or Meniscus(), bite)
    return rounded_rect_lathe(prof, **d.frame())


def _strip_mesh(profile_zy, x0: float, x1: float, nx: int = 1) -> Mesh:
    """Surface extrudée le long de x d'un profil (z, y) ; normales d'ombrage lissées dans le
    profil. Normale géométrique : (x1 − x0) × (dérivée du profil), orientée par l'appelant."""
    prof = np.asarray(profile_zy, float)
    n = len(prof)
    xs = np.linspace(x0, x1, nx + 1)
    pos = np.array([[x, y, z] for x in xs for z, y in prof])
    tang = np.gradient(prof, axis=0)
    nrm2 = np.stack([-tang[:, 1], tang[:, 0]], -1)            # (z, y) tourné de +90°
    nrm2 /= np.linalg.norm(nrm2, axis=1, keepdims=True)
    nrm = np.array([[0.0, ny, nz] for _ in xs for nz, ny in nrm2])
    faces = []
    for i in range(nx):
        for j in range(n - 1):
            a, b = i * n + j, (i + 1) * n + j
            faces += [[a, a + 1, b + 1], [a, b + 1, b]]
    m = Mesh(pos, np.array(faces), nrm)
    # normale géométrique du premier triangle contre la normale d'ombrage : retourner si besoin
    t = m.triangles()[0]
    if np.cross(t[1] - t[0], t[2] - t[0]) @ nrm[0] < 0:
        m = Mesh(pos, np.array(faces)[:, [0, 2, 1]], nrm)
    return m


def studio(s, *, backdrop: float = 0.18, key: float = 3.0, strips: float = 3.0, card: float = 0.85,
           temperature: float = 5500.0):
    """Studio photo (mm) : fond « cyclo » (sol + gorge de 300 mm + mur) gris foncé,
    grande boîte à lumière au-dessus (légèrement en arrière), deux bandes lumineuses
    verticales en arrière à gauche et à droite (liserés sur les arêtes du verre, reflets
    rectangulaires dans les bulles), carton blanc de débouchage devant, sous la caméra.
    Sources : corps noir `temperature` (flash de studio ≈ 5500 K), luminances relatives."""
    from .materials import Lambertian, Light
    from .spectral import Blackbody
    R, z_floor0, z_curve = 300.0, -900.0, 350.0
    ang = np.linspace(-np.pi / 2, 0.0, 24)
    curve = np.stack([z_curve + R * np.cos(ang), R + R * np.sin(ang)], -1)   # (z, y) : (z_curve, 0) → (z_curve + R, R)
    prof = np.concatenate([[[z_floor0, 0.0], [z_curve - 1.0, 0.0]], curve, [[z_curve + R, 1400.0]]])
    s.add(_strip_mesh(prof, -1500.0, 1500.0), Lambertian(backdrop))      # normales vers la scène
    white = lambda L: Light(Blackbody(temperature, luminance=L))
    # boîte à lumière : 700 × 500 mm, à 650 mm au-dessus du plan, un peu en arrière (normale −y)
    from .geometry import quad
    s.add(quad((-350.0, 650.0, -150.0), (700.0, 0.0, 0.0), (0.0, 0.0, 500.0)), white(key))
    # bandes : 180 × 600 mm, en arrière à gauche et à droite, bas à 250 mm (hors du cadre),
    # tournées vers la boîte
    for side in (-1.0, 1.0):
        if strips <= 0:
            break
        c = np.array([side * 520.0, 550.0, 480.0])
        to_box = np.array([0.0, 40.0, 0.0]) - c
        n = to_box / np.linalg.norm(to_box)
        u = np.cross(np.array([0.0, 1.0, 0.0]), n)
        u = 90.0 * u / np.linalg.norm(u)
        v = np.array([0.0, 300.0, 0.0])
        q = quad(c - u - v, 2 * u, 2 * v)
        tri = q.triangles()[0]
        if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ n < 0:
            q = quad(c - u - v, 2 * v, 2 * u)
        s.add(q, white(strips * key))
    # carton blanc de débouchage, devant, incliné vers la boîte
    if card > 0:
        s.add(quad((-300.0, 0.0, -520.0), (600.0, 0.0, 0.0), (0.0, 380.0, 120.0)), Lambertian(card))
    return s


# --- données optiques (lues le 2026-12-11 par un agent, passages clés relus ; README) ---
#: Eau distillée à 20,0 °C : Sellmeier de M. Daimon, A. Masumura, Applied Optics 46(18), 3811 (2007),
#: doi:10.1364/AO.46.003811, coefficients de refractiveindex.info (H2O, Daimon-20.0C, CC0) ;
#: n(589,3 nm) = 1,33335.
WATER_SELLMEIER = ((5.684027565e-1, 1.726177391e-1, 2.086189578e-2, 1.130748688e-1),
                   (5.101829712e-3, 1.821153936e-2, 2.620722293e-2, 1.069792721e1))
#: Verre borosilicaté 3.3 (SCHOTT BOROFLOAT 33, fiche technique : n = 1,48015 / 1,47676 / 1,47311 /
#: 1,47133 / 1,46953 / 1,46916 de 435,8 à 656,3 nm, n_d = 1,47140) : Cauchy à 3 termes ajusté sur ces
#: 6 raies (résidus ≤ 2,2·10⁻⁵). Que la boîte IKEA soit en borosilicate est une HYPOTHÈSE.
BOROFLOAT_CAUCHY = (1.46000931, 4.04721e-3, -4.2485e-5)
#: Priorités des volumes imbriqués : le verre l'emporte sur tout, l'air (poches, bulles
#: sous l'eau) sur l'eau.
PRIO_GLASS, PRIO_AIR, PRIO_WATER = 4, 3, 2


def water_absorption_mm():
    """a(λ) de l'eau pure en mm⁻¹ (pathtracer/data/eau_absorption.txt : Pope & Fry 1997, Kou 1993)."""
    from pathlib import Path
    from .spectral import Tabulated
    t = np.loadtxt(Path(__file__).with_name("data") / "eau_absorption.txt")
    return Tabulated(t[:, 0], t[:, 1] * 1e-3)


def materials(turbidity_per_m: float = 0.0, g: float = 0.9):
    """(verre, eau, air) en volumes imbriqués. turbidity_per_m : σs de l'eau savonneuse (m⁻¹,
    ILLUSTRATIF ; 0 = eau pure), fonction de phase de Henyey-Greenstein g."""
    from .materials import Dielectric, Medium
    from .spectral import Cauchy, Sellmeier
    glass = Dielectric(Cauchy(*BOROFLOAT_CAUCHY), priority=PRIO_GLASS)
    n_w = Sellmeier(*WATER_SELLMEIER, name="eau 20 °C")
    a = water_absorption_mm()
    if turbidity_per_m > 0:
        water = Dielectric(n_w, medium=Medium(a, turbidity_per_m * 1e-3, g), priority=PRIO_WATER)
    else:
        water = Dielectric(n_w, absorption=a, priority=PRIO_WATER)
    air = Dielectric(1.0, priority=PRIO_AIR)
    return glass, water, air


def inner_wall(d: BoxDims, level: float):
    """Paroi intérieure au niveau de l'eau, pour la mousse (pathtracer/foam.py)."""
    from .foam import Wall
    s = float(d.s_in(level))
    return Wall(d.length / 2 + s, d.width / 2 + s, d.corner_r + s, level, float(d.tan_d))


def _wall_at(d: BoxDims, y: float, outer: bool):
    """Contour de la paroi (extérieure ou intérieure) à la hauteur y, comme `foam.Wall`."""
    from .foam import Wall
    s = float(d.s_out(y) if outer else d.s_in(y))
    return Wall(d.length / 2 + s, d.width / 2 + s, d.corner_r + s, y, float(d.tan_d))


def _on_wall(rng, d: BoxDims, y: float, outer: bool):
    """Point tiré au hasard sur le contour à la hauteur y et normale (3D, sortante de la cavité),
    par projection d'un point tiré dans le rectangle (un peu plus dense dans les coins)."""
    w = _wall_at(d, y, outer)
    x, z = rng.uniform(-w.half_w, w.half_w), rng.uniform(-w.half_d, w.half_d)
    n, _ = w.plane(x, z)
    sd, nx, nz = w.sd(x, z)
    return np.array([x - sd * nx, y, z - sd * nz]), n


def log_uniform(rng, lo, hi, n=None):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def submerged_bubbles(d: BoxDims, level: float, seed: int = 5, n_bottom: int = 90, n_wall: int = 70,
                      r_range=(0.2, 1.2), sink: float = 0.2):
    """Bulles d'air collées au fond et aux parois sous l'eau (eau versée du robinet) : sphères
    qui mordent de `sink`·r dans le verre (plus prioritaire : disque de contact exact). Rayons
    log-uniformes. Nombre, tailles, enfoncement ILLUSTRATIFS. Renvoie [Sphere]."""
    from .geometry import Sphere
    rng = np.random.default_rng(seed)
    out, cs, rs = [], [], []

    def ok(c, r):
        return all(np.linalg.norm(c - q) > r + s + 0.1 for q, s in zip(cs, rs))

    w0 = _wall_at(d, d.bottom, outer=False)
    tries = 0
    while len(out) < n_bottom and tries < 50 * n_bottom:
        tries += 1
        r = float(log_uniform(rng, *r_range))
        x, z = rng.uniform(-w0.half_w, w0.half_w), rng.uniform(-w0.half_d, w0.half_d)
        if w0.sd(x, z)[0] > -(d.fillet_in + r + 0.5):          # fond plat seulement
            continue
        c = np.array([x, d.bottom + (1.0 - sink) * r, z])
        if ok(c, r):
            out.append(Sphere(c, r)); cs.append(c); rs.append(r)
    y_lo, y_hi = d.bottom + d.fillet_in + 1.5, level - 2.5          # au-dessus du congé, sous le ménisque
    tries = 0
    n0 = len(out)
    while len(out) < n0 + n_wall and tries < 50 * n_wall:
        tries += 1
        r = float(log_uniform(rng, *r_range))
        p, n = _on_wall(rng, d, rng.uniform(y_lo, y_hi), outer=False)
        c = p - (1.0 - sink) * r * n                                  # vers l'eau
        if ok(c, r):
            out.append(Sphere(c, r)); cs.append(c); rs.append(r)
    return out


def droplets(d: BoxDims, level: float, seed: int = 9, n_outer: int = 110, n_inner: int = 45, n_floor: int = 7,
             contact_deg: float = 40.0, floor_contact_deg: float = 55.0):
    """Gouttes d'eau : calottes sphériques d'angle de contact θ (sphère dont le centre est à
    R cos θ DANS le support ; le verre, prioritaire, garde sa matière, et le sol arrête les
    rayons). Paroi extérieure (éclaboussures), paroi intérieure au-dessus de l'eau, quelques
    gouttes sur le sol du studio. Angles et nombres ILLUSTRATIFS ; gouttes non déformées par la
    gravité (rayons ≤ 2 mm, de l'ordre de la longueur capillaire). Renvoie [Sphere]."""
    from .geometry import Sphere
    rng = np.random.default_rng(seed)
    out = []
    ct = np.cos(np.radians(contact_deg))
    r_max = 0.95 * d.wall / (1.0 + ct)                                # la sphère ne ressort pas de l'autre côté
    cs, rs = [], []

    def ok(c, r):
        return all(np.linalg.norm(c - q) > r + s for q, s in zip(cs, rs))

    def put(c, r):
        out.append(Sphere(c, r)); cs.append(c); rs.append(r)

    for outer, n_want, (y_lo, y_hi) in ((True, n_outer, (d.fillet_out + 2.0, d.height - 3.5)),
                                        (False, n_inner, (level + 3.5, d.height - 4.0))):
        k, tries = 0, 0
        while k < n_want and tries < 60 * n_want:
            tries += 1
            # beaucoup de petites, quelques grosses ; plus nombreuses en bas (elles ont coulé)
            r = float(min(log_uniform(rng, 0.12, 1.0) * (1.8 if rng.random() < 0.15 else 1.0), r_max))
            y = y_lo + (y_hi - y_lo) * rng.random() ** 1.6
            p, n = _on_wall(rng, d, y, outer)
            c = p - r * ct * n if outer else p + r * ct * n             # centre dans le verre
            if ok(c, r):
                put(c, r); k += 1
    fct = np.cos(np.radians(floor_contact_deg))
    k, tries = 0, 0
    while k < n_floor and tries < 2000:
        tries += 1
        r = float(rng.uniform(0.8, 2.2))
        x, z = rng.uniform(-170.0, 170.0), rng.uniform(-160.0, -85.0)  # devant la boîte
        c = np.array([x, -r * fct, z])
        if ok(c, r):
            put(c, r); k += 1
    return out


def spheres_mesh(spheres, subdivisions: int = 3) -> Mesh:
    """Sphères → un seul maillage d'icosphères lissées (normales d'ombrage radiales). Le matériel
    de lancer de rayons traite les triangles bien plus vite que les sphères procédurales :
    mesuré sur cette scène, README « Scène boîte »."""
    from .geometry import icosphere
    u = icosphere((0.0, 0.0, 0.0), 1.0, subdivisions, smooth=True)
    nv = len(u.positions)
    C = np.array([sp.center for sp in spheres])
    R = np.array([sp.radius for sp in spheres])
    pos = (C[:, None, :] + R[:, None, None] * u.positions[None]).reshape(-1, 3)
    nrm = np.broadcast_to(u.normals[None], (len(R), nv, 3)).reshape(-1, 3)
    idx = (u.indices[None] + (np.arange(len(R)) * nv)[:, None, None]).reshape(-1, 3)
    return Mesh(pos, idx, np.ascontiguousarray(nrm))


def build(level: float = 30.0, dims: BoxDims | None = None, foam: bool = True, foam_params=None,
          turbidity_per_m: float = 3.0, room: float = 0.0, bubbles: bool = True, drops: bool = True,
          spheres: str = "mesh", **studio_kw):
    """Scène « boîte » (mm) et caméra trois-quarts plongeante. Renvoie (scène, caméra, infos).
    spheres : bulles immergées et gouttes en icosphères ("mesh", défaut) ou sphères analytiques."""
    from .camera import Camera
    from .materials import ThinSheet
    from .scene import Scene
    d = dims or BoxDims()
    s = Scene(background=room)                        # pièce autour du studio (faible)
    studio(s, **studio_kw)
    glass, water, air = materials(turbidity_per_m)
    s.add(glass_mesh(d), glass)
    s.add(water_mesh(d, level), water)
    info = {}
    if foam:
        from .foam import build_foam, film_classes
        fg = build_foam(level, inner_wall(d, level), foam_params)
        classes = film_classes(level)
        for mesh, c in fg.films:
            s.add(mesh, ThinSheet(classes[c]))
        if fg.pockets:
            from .geometry import merge
            s.add(merge(fg.pockets), air)             # une BLAS ; poches qui se chevauchent = un volume
        if fg.borders is not None:
            s.add(fg.borders, water)                  # même objet : un seul volume d'eau
        info["foam"] = fg
    # bulles d'air et gouttes : spheres="mesh" (icosphères, défaut) ou "analytic" (sphères exactes)
    for key, on, make, mat in (("bubbles", bubbles, submerged_bubbles, air), ("drops", drops, droplets, water)):
        if not on:
            continue
        info[key] = make(d, level)
        if spheres == "mesh":
            s.add(spheres_mesh(info[key]), mat)
        else:
            for sph in info[key]:
                s.add(sph, mat)
    cam = Camera((-185.0, 125.0, -245.0), (8.0, 27.0, 10.0), fov_y_deg=27.0)
    return s, cam, info


def cavity_volume(d: BoxDims, y_top: float | None = None) -> float:
    """Volume (mm³) de la cavité jusqu'à y_top (défaut : départ de la lèvre), par le maillage."""
    m = rounded_rect_lathe(inner_profile(d, y_top=y_top), **d.frame(), smooth=False)
    t = m.triangles()
    return abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6.0
