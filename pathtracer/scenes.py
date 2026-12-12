"""Scènes partagées (tests, banc d'essai, visualiseur)."""
from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np

from .camera import Camera
from .geometry import Mesh, Sphere, box, capsule, heightfield_solid, icosphere, lathe, merge, quad, uv_sphere
from .materials import Conductor, Dielectric, Lambertian, Light, Medium, Mirror, ThinFilm, ThinSheet
from .scene import Scene
from .spectral import D65, GLASSES, Blackbody, Tabulated


def cornell_box(meshed_spheres: int = 0, dense_mesh_triangles: int = 0) -> tuple[Scene, Camera]:
    """Boîte de Cornell de l'ancien moteur (mêmes dimensions, matériaux et source) :
    murs colorés, plafonnier 5500 K, verre N-BK7, miroir, boule diffuse.
    Pièce x ∈ [−1, 1], y ∈ [0, 2], z ∈ [−1, 1], ouverte côté caméra ; la DROITE de l'image
    est côté −x. Sphères analytiques, ou maillées (grille n × n/2, normales lissées) si
    `meshed_spheres` > 0 (comparaison avec le prototype de phase 0) ; `dense_mesh_triangles`
    remplace la boule diffuse par une sphère bosselée d'environ ce nombre de triangles."""
    white, red, green = Lambertian((0.73, 0.73, 0.73)), Lambertian((0.65, 0.05, 0.05)), \
        Lambertian((0.12, 0.45, 0.15))
    s = Scene(background=0.0)
    s.add(quad((-1, 0, -1), (0, 0, 2), (2, 0, 0)), white)      # sol
    s.add(quad((-1, 2, -1), (2, 0, 0), (0, 0, 2)), white)      # plafond
    s.add(quad((-1, 0, 1), (0, 2, 0), (2, 0, 0)), white)       # fond
    s.add(quad((1, 0, -1), (0, 0, 2), (0, 2, 0)), red)         # mur gauche de l'image (x = +1)
    s.add(quad((-1, 0, -1), (0, 2, 0), (0, 0, 2)), green)      # mur droit de l'image (x = −1)
    s.add(quad((-0.3, 1.995, -0.3), (0.6, 0, 0), (0, 0, 0.6)), Light(Blackbody(5500, luminance=18.0)))

    def ball(c, r):
        return uv_sphere(c, r, meshed_spheres, meshed_spheres // 2) if meshed_spheres else Sphere(c, r)
    s.add(ball((-0.42, 0.40, -0.15), 0.40), Dielectric(GLASSES["N-BK7"]))
    s.add(ball((0.45, 0.35, 0.40), 0.35), Mirror(0.92))
    gold = Lambertian((0.85, 0.65, 0.15))
    if dense_mesh_triangles:
        n_theta = int(np.sqrt(dense_mesh_triangles / 4))
        s.add(uv_sphere((0.40, 0.22, -0.50), 0.22, 2 * n_theta, n_theta, bump=0.08, bump_freq=40), gold)
    else:
        s.add(ball((0.40, 0.22, -0.50), 0.22), gold)
    return s, Camera(position=(0, 1, -3.9), look_at=(0, 1, 0), fov_y_deg=38)


def prism(center, side: float, height: float) -> Mesh:
    """Prisme droit à base triangulaire équilatérale (axe y), fermé, à facettes."""
    c = np.asarray(center, dtype=float)
    ang = np.radians([90.0, 210.0, 330.0])
    r = side / np.sqrt(3.0)
    base = np.stack([r * np.cos(ang), np.zeros(3), r * np.sin(ang)], -1)
    p = np.concatenate([c + base - [0, height / 2, 0], c + base + [0, height / 2, 0]])
    f = [[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]]
    return Mesh(p, np.array(f)).orient_outward(c)


def showcase() -> tuple[Scene, Camera]:
    """Vitrine de la phase 1 : deux sources (sphère 3000 K, panneau 6500 K), verre et miroir
    rugueux (GGX), prisme N-SF11 dispersif, verre lisse N-BK7, icosphère diffuse lissée."""
    s = Scene(background=0.0)
    floor = Lambertian((0.7, 0.7, 0.7))
    s.add(quad((-4, 0, -3), (0, 0, 7), (8, 0, 0)), floor)                 # sol (normale +y)
    s.add(quad((-4, 0, 4), (0, 3, 0), (8, 0, 0)), Lambertian((0.5, 0.55, 0.6)))   # fond
    s.add(Sphere((-2.2, 2.4, 1.0), 0.25), Light(Blackbody(3000, luminance=60.0)))
    s.add(quad((0.6, 2.9, -0.4), (1.4, 0, 0), (0, 0, 1.0)), Light(Blackbody(6500, luminance=12.0)))
    s.add(Sphere((-1.3, 0.55, 1.2), 0.55), Dielectric(GLASSES["N-BK7"], roughness=0.15))
    s.add(Sphere((0.0, 0.5, 1.8), 0.5), Mirror((0.95, 0.8, 0.5), roughness=0.2))
    s.add(Sphere((1.35, 0.45, 1.0), 0.45), Dielectric(GLASSES["N-BK7"]))
    s.add(prism((0.2, 0.35, 0.2), 0.6, 0.7), Dielectric(GLASSES["N-SF11"]))
    s.add(icosphere((-0.6, 0.3, -0.1), 0.3, subdivisions=3, smooth=True), Lambertian((0.2, 0.4, 0.8)))
    s.add(Sphere((2.4, 0.6, 2.0), 0.6), Mirror(0.9))
    return s, Camera(position=(0, 1.6, -4.0), look_at=(0, 0.6, 1.0), fov_y_deg=45)


def slab(center, u, v, thickness: float) -> Mesh:
    """Plaque fermée (pavé) de demi-côtés u, v et d'épaisseur `thickness` (axe u × v)."""
    c, u, v = (np.asarray(x, dtype=float) for x in (center, u, v))
    w = np.cross(u, v)
    w *= 0.5 * thickness / np.linalg.norm(w)
    p = np.array([c + i * u + j * v + k * w for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return Mesh(p, np.array(f)).orient_outward(c)


def polarization_demo() -> tuple[Scene, Camera]:
    """Démonstration de la phase 2 (mode polarisé, filtre linéaire) : bassin d'eau (n = 1,333,
    fond sombre) vu de 52 à 65° d'incidence, autour de l'angle de Brewster (53°) ; façade
    orange au-delà du bassin ; vitre N-BK7 épaisse vue vers 57° (son angle de Brewster) ;
    sphères d'or, d'argent, de cuivre et d'aluminium (n + ik sourcés) sur un dallage diffus ;
    ciel uniforme et soleil. Filtre à 90° (axe vertical de l'image) : les reflets du ciel et
    de la façade sur l'eau, polarisés s (horizontaux), s'éteignent presque et le fond du
    bassin apparaît ; à 0°, ils sont renforcés. Les reflets des métaux changent aussi."""
    from .materials import Conductor
    s = Scene(background=Blackbody(9000, luminance=0.6))                  # ciel bleuté uniforme
    s.add(Sphere((-30.0, 25.0, 60.0), 3.0), Light(Blackbody(5800, luminance=60.0)))
    deck = Lambertian((0.5, 0.48, 0.45))
    s.add(quad((-8, 0, -6), (0, 0, 6), (16, 0, 0)), deck)                  # dallage z ∈ [−6, 0]
    s.add(quad((-8, 0, 4), (0, 0, 1.5), (16, 0, 0)), deck)                 # au-delà du bassin
    s.add(quad((-8, 0, 0), (0, 0, 4), (3, 0, 0)), deck)                    # bords du bassin
    s.add(quad((5, 0, 0), (0, 0, 4), (3, 0, 0)), deck)
    s.add(quad((-8, 0, 5.5), (0, 3.5, 0), (16, 0, 0)), Lambertian((0.8, 0.35, 0.08)))  # façade
    # Bassin x ∈ [−5, 5], z ∈ [0, 4], profondeur 0,6 : surface d'eau, fond et parois sombres
    tile = Lambertian((0.03, 0.10, 0.13))
    s.add(quad((-5, 0, 0), (0, 0, 4), (10, 0, 0)), Dielectric(1.333))      # normale +y
    s.add(quad((-5, -0.6, 0), (0, 0, 4), (10, 0, 0)), tile)               # fond
    s.add(quad((-5, -0.6, 0), (10, 0, 0), (0, 0.6, 0)), tile)             # paroi z = 0 (normale +z)
    s.add(quad((-5, -0.6, 4), (0, 0.6, 0), (10, 0, 0)), tile)             # paroi z = 4
    s.add(quad((-5, -0.6, 0), (0, 0.6, 0), (0, 0, 4)), tile)              # paroi x = −5
    s.add(quad((5, -0.6, 0), (0, 0, 4), (0, 0.6, 0)), tile)               # paroi x = +5
    # Vitre verticale (1,6 × 1,2 × 0,04) : normale horizontale à ~57° de la visée
    a = np.radians(16.0)
    s.add(slab((2.8, 0.6, -0.5), (0.8 * np.cos(a), 0, 0.8 * np.sin(a)), (0, 0.6, 0), 0.04),
          Dielectric(GLASSES["N-BK7"]))
    for x, metal in zip((-1.8, -0.6, 0.6, 1.8), ("Au", "Ag", "Cu", "Al")):
        s.add(Sphere((x, 0.4, -1.4), 0.4), Conductor(metal))
    return s, Camera(position=(0, 3.6, -4.6), look_at=(0, 0.0, 1.0), fov_y_deg=50)


# Relief PROCÉDURAL (tools/make_lithophane_relief.py) : même grille, mêmes bornes d'épaisseur
# que la pièce de l'ancien moteur (tirée d'une photo personnelle, non publiée).
LITHOPHANE_DATA = Path(__file__).with_name("data") / "lithophane_relief.npz"

# Boîtier 5050 de la WS2812B (5,0 × 5,0 × 1,6 mm, fiche Worldsemi) ; puces : carrés de
# 0,5 mm en ligne au pas de 1,1 mm (disposition ILLUSTRATIVE, la fiche ne la cote pas).
LED_PACKAGE = (5.0, 1.6)
LED_CHIP = (0.5, 1.1)
LED_MIN_PITCH = 6.0                                       # pas minimal entre boîtiers (mm)


def _inner_quad(o, u, v, centre) -> Mesh:
    """Quadrilatère o + s u + t v orienté vers `centre`."""
    o, u, v = (np.asarray(a, dtype=float) for a in (o, u, v))
    n = np.cross(u, v)
    return quad(o, u, v) if n @ (np.asarray(centre) - (o + 0.5 * (u + v))) > 0 else quad(o, v, u)


def _grid_layout(n: int, w: float, h: float):
    """`n` positions en rangées sur un rectangle w × h (bandeau replié) : effectifs égaux à
    un près, pas régulier dans chaque rangée ; nombre de rangées choisi pour maximiser le pas
    minimal (≥ taille du boîtier + 0,5 mm)."""
    def counts(rows):
        return [n // rows + (1 if r < n % rows else 0) for r in range(rows)]
    rows = max(range(1, n + 1), key=lambda r: min(w / max(counts(r)), h / r))
    c_r = counts(rows)
    if min(w / max(c_r), h / rows) < LED_PACKAGE[0] + 0.5:
        raise ValueError(f"{n} LED ne tiennent pas sur {w:.0f} × {h:.0f} mm")
    pts = []
    for r, c in enumerate(c_r):
        y = h * (r + 0.5) / rows
        pts += [((w * (i + 0.5) / c, y), (1.0, 0.0)) for i in range(c)]
    return pts


def _ring_layout(n: int, w: float, h: float):
    """`n` positions sur des anneaux rectangulaires autour de la fenêtre [0, w] × [0, h]
    (anneau k à 3,5 + 6k mm du bord), remplis l'un après l'autre. Sur chaque anneau, les LED
    sont réparties entre les quatre côtés au prorata de leur longueur (plus forts restes), à pas
    régulier ≥ LED_MIN_PITCH, en laissant les coins libres (4 mm de part et d'autre : deux
    boîtiers voisins d'un coin restent à plus de 5 mm). Renvoie (positions, marge extérieure)."""
    corner = 4.0
    pts, k, left = [], 0, n
    while left > 0:
        e = 3.5 + LED_MIN_PITCH * k
        x0, y0, x1, y1 = -e, -e, w + e, h + e
        sides = (((x0, y0), (1, 0), x1 - x0), ((x1, y0), (0, 1), y1 - y0),
                 ((x1, y1), (-1, 0), x1 - x0), ((x0, y1), (0, -1), y1 - y0))
        cap = [int((L - 2 * corner) // LED_MIN_PITCH) for _, _, L in sides]
        m = min(left, sum(cap))
        share = [m * L / sum(L for _, _, L in sides) for _, _, L in sides]
        cnt = [min(int(q), c) for q, c in zip(share, cap)]
        for i in sorted(range(4), key=lambda i: cnt[i] - share[i]):   # plus forts restes
            while sum(cnt) < m and cnt[i] < cap[i]:
                cnt[i] += 1
                break
        while sum(cnt) < m:                                   # côtés encore libres
            i = max(range(4), key=lambda i: cap[i] - cnt[i])
            cnt[i] += 1
        for ((ax, ay), (tx, ty), L), c in zip(sides, cnt):
            for i in range(c):
                s = corner + (L - 2 * corner) * (i + 0.5) / c
                pts.append(((ax + tx * s, ay + ty * s), (float(tx), float(ty))))
        left -= m
        k += 1
    return pts, 3.5 + LED_MIN_PITCH * (k - 1) + 0.5 * LED_PACKAGE[0] + 1.0


def _led_drives(n: int, colors: str):
    if colors == "blanc":
        return [(1.0, 1.0, 1.0)] * n
    if colors == "arc-en-ciel":
        return [colorsys.hsv_to_rgb(i / n, 1.0, 1.0) for i in range(n)]
    raise ValueError("colors : 'blanc' ou 'arc-en-ciel'")


def lithophane(n_leds: int = 50, layout: str = "dos", colors: str = "blanc", step: int = 1,
               light: str = "leds", flux: float | None = None, light_distance: float = 17.5,
               sigma_a: float = 0.10, sigma_s: float = 3.75, ior: float = 1.46,
               roughness: float = 0.3, relief: str = "camera") -> tuple[Scene, Camera]:
    """Lithophanie en PLA blanc (relief procédural, 99,5 × 74,5 mm, épaisseur 0,40 à 2,9 mm)
    rétroéclairée dans un boîtier blanc ; scène en millimètres. Reprise de l'ancien moteur
    (`lithophane`, non publié) : même grille que l'ancienne pièce, même
    orientation (pièce tournée de 180° autour de x, relief côté caméra à 175 mm, image vue en
    miroir comme sur l'objet réel), même boîtier Lambertian(0,85), même milieu.

    Milieu : σa = 0,10 et σs = 3,75 mm⁻¹, g = 0, constants en λ, ILLUSTRATIFS (ordre de
    grandeur d'un PLA blanc, Wang et al., PMC11661369, extrapolé) ; frontière GGX α = 0,3
    illustrative ; n = 1,46.

    light = "leds" : bandeau WS2812B de `n_leds` LED (pathtracer/leds.py : trois puces R, V, B
    par LED, émission lambertienne d'un seul côté), disposé selon `layout` :
      - "dos" : bandeau replié en rangées sur le fond du boîtier, puces à `light_distance` mm
        de la face arrière de la pièce, tournées vers elle (lumière directe) ;
      - "pourtour" : anneaux de LED sur une collerette blanche autour de la fenêtre, tournées
        vers le fond (lumière seulement indirecte) ; le boîtier est élargi d'autant, la
        fenêtre reste [0, w] × [0, h].
    colors : "blanc" (pleine commande) ou "arc-en-ciel" (une teinte HSV par LED).
    flux : flux lumineux total (unités du moteur : π · Y · aire) ; par défaut celui du tube
    4000 K de l'ancienne scène, pour une exposition comparable quel que soit n_leds.
    light = "tube" : l'éclairage de l'ancienne scène (capsule 4000 K de rayon 1,5 mm, Y = 40,
    à light_distance mm derrière la pièce, à mi-hauteur), pour le recoupement
    avec l'ancien moteur ; layout et colors sont alors ignorés.
    step : sous-échantillonnage de la carte de hauteur (1 : pleine résolution, 2,0 M
    triangles ; 3 : 228 502 triangles, comme l'ancienne scène).
    relief : "camera" (défaut, comme l'ancienne scène) ou "lumiere" : pièce retournée (demi-tour
    autour de z), relief vers les LED et face plane vers la caméra ; image à l'endroit, mais
    floutée par la diffusion dans toute l'épaisseur (option light_on_relief_side de l'ancien
    moteur ; ici la caméra et le boîtier ne bougent pas)."""
    from .leds import WS2812B, chip_spectra, luminance_y
    d = np.load(LITHOPHANE_DATA)
    x, y, z = d["x"], d["y"], d["z"]
    w, h = (float(v) for v in d["size"])
    step = max(1, int(step))
    iy = np.unique(np.r_[np.arange(0, len(y), step), len(y) - 1])   # bords conservés
    ix = np.unique(np.r_[np.arange(0, len(x), step), len(x) - 1])
    piece = heightfield_solid(x[ix], y[iy], z[np.ix_(iy, ix)], bounds=(0.0, 0.0, w, h))
    if relief == "camera":
        piece = piece.transformed(np.diag([1.0, -1.0, -1.0]), (0.0, h, 0.0))  # y → h − y, z → −z
    elif relief == "lumiere":                                 # x → w − x, y → h − y, z → z − e
        piece = piece.transformed(np.diag([-1.0, -1.0, 1.0]), (w, h, -float(z.max())))
    else:
        raise ValueError("relief : 'camera' ou 'lumiere'")
    s = Scene(background=0.0)
    s.add(piece, Dielectric(ior, roughness=roughness, medium=Medium(sigma_a, sigma_s, 0.0)))
    white = Lambertian(0.85)
    z0 = 0.05                                                # boîtier : de z0 au fond z1
    tube = capsule((5.0, 0.5 * h, light_distance), (w - 5.0, 0.5 * h, light_distance), 1.5, 24, 6)
    tube_flux = np.pi * 40.0 * float(tube.triangle_areas().sum())
    margin = 0.0
    if light == "tube":
        z1 = light_distance + 6.0
        s.add(tube, Light(Blackbody(4000.0, luminance=40.0)))
    elif light == "leds":
        n = int(n_leds)
        if n < 1:
            raise ValueError("n_leds ≥ 1")
        pkg, thick = LED_PACKAGE
        side, pitch = LED_CHIP
        drives = _led_drives(n, colors)
        if layout == "dos":
            pts = _grid_layout(n, w, h)
            zc, nz = light_distance, -1.0                    # puces tournées vers la pièce
            z1 = light_distance + thick
        elif layout == "pourtour":
            pts, margin = _ring_layout(n, w, h)
            zc, nz = z0 + thick, 1.0                         # puces tournées vers le fond
            z1 = light_distance + 6.0
        else:
            raise ValueError("layout : 'dos' ou 'pourtour'")
        # boîtiers 5050 (un seul maillage blanc), posés sur le fond ou sur la collerette
        zlo, zhi = (zc, zc + thick) if nz < 0 else (zc - thick, zc)
        s.add(merge(box((px - pkg / 2, py - pkg / 2, zlo), (px + pkg / 2, py + pkg / 2, zhi))
                    for (px, py), _ in pts), white)
        # puces : carrés à 0,01 mm au-dessus du boîtier, normale (0, 0, nz)
        zchip = zc + 0.01 * nz
        nrm = np.array([0.0, 0.0, nz])
        base = chip_spectra(WS2812B)
        target = tube_flux if flux is None else float(flux)
        total = sum(np.pi * side * side * sum(dr[c] * luminance_y(base[c]) for c in range(3)) for dr in drives)
        scale = target / total
        groups: dict = {}
        for ((px, py), (tx, ty)), dr in zip(pts, drives):
            t = np.array([tx, ty, 0.0])
            b = np.cross(nrm, t)
            for c in range(3):
                if dr[c] <= 0:
                    continue
                ctr = np.array([px, py, zchip]) + (c - 1) * pitch * t
                sq = quad(ctr - 0.5 * side * (t + b), side * t, side * b)   # t × b = n
                key = (c, dr[c]) if colors == "arc-en-ciel" else (c, 1.0)
                groups.setdefault(key, []).append(sq)
        for (c, dv), sqs in groups.items():
            s.add(merge(sqs), Light(base[c] * (scale * dv)))
    else:
        raise ValueError("light : 'leds' ou 'tube'")
    # boîtier blanc fermé (parois et fond), fenêtre élargie de `margin` (collerette)
    x0, y0, x1, y1 = -margin, -margin, w + margin, h + margin
    centre = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
    dz = (0.0, 0.0, z1 - z0)
    W, H = x1 - x0, y1 - y0
    for o, u, v in (((x0, y0, z1), (W, 0, 0), (0, H, 0)),                 # fond
                    ((x0, y0, z0), (0, H, 0), dz), ((x1, y0, z0), (0, H, 0), dz),
                    ((x0, y0, z0), (W, 0, 0), dz), ((x0, y1, z0), (W, 0, 0), dz)):
        s.add(_inner_quad(o, u, v, centre), white)
    if margin > 0:                                           # collerette autour de la fenêtre
        for o, u, v in (((x0, y0, z0), (W, 0, 0), (0, margin, 0)), ((x0, h, z0), (W, 0, 0), (0, margin, 0)),
                        ((x0, 0, z0), (margin, 0, 0), (0, h, 0)), ((w, 0, z0), (margin, 0, 0), (0, h, 0))):
            s.add(_inner_quad(o, u, v, centre), white)
    cam = Camera((w / 2, h / 2, -175.0), (w / 2, h / 2, 0.0), fov_y_deg=29)
    return s, cam


def _frame_y_to(d) -> np.ndarray:
    """Rotation qui envoie l'axe y sur la direction d (colonnes u, d, w ; det = +1)."""
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 0, 1.0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    return np.stack([u, d, np.cross(u, d)], axis=1)


def _frustum(r0: float, y0: float, r1: float, y1: float, segments: int = 48) -> Mesh:
    """Tronc de cône OUVERT (sans fonds) d'axe y : surface mince (abat-jour, tube)."""
    phi = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = lambda r, y: np.stack([r * np.cos(phi), np.full(segments, y), r * np.sin(phi)], -1)
    k = np.arange(segments)
    k2 = (k + 1) % segments
    f = np.concatenate([np.stack([k, k2, segments + k2], -1), np.stack([k, segments + k2, segments + k], -1)])
    return Mesh(np.concatenate([ring(r0, y0), ring(r1, y1)]), f)


def _disk(r: float, y: float, segments: int = 48, up: bool = True) -> Mesh:
    phi = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    p = np.concatenate([[[0.0, y, 0.0]], np.stack([r * np.cos(phi), np.full(segments, y), r * np.sin(phi)], -1)])
    k = np.arange(segments)
    f = np.stack([np.zeros(segments, int), 1 + (k + 1) % segments, 1 + k], -1)   # normale +y
    return Mesh(p, f if up else f[:, [0, 2, 1]])


def _led_strip(s: Scene, p0, p1, n: int, normal, radiance_scale: float, package: Lambertian):
    """Ruban WS2812B rectiligne de n LED de p0 à p1 (blanc, pleine commande), puces tournées
    vers `normal` ; unités de la scène en mètres (boîtier 5 × 5 × 1,6 mm, puces de 0,5 mm).
    radiance_scale : luminance Y d'une puce de 1000 mcd (cf. leds.chip_spectra)."""
    from .leds import WS2812B, chip_spectra
    p0, p1, nrm = (np.asarray(v, dtype=float) for v in (p0, p1, normal))
    nrm = nrm / np.linalg.norm(nrm)
    t = (p1 - p0) / np.linalg.norm(p1 - p0)
    b = np.cross(nrm, t)
    pkg, thick = 5e-3, 1.6e-3
    side, pitch = 0.5e-3, 1.1e-3
    boxes, chips = [], [[], [], []]
    for i in range(n):
        c = p0 + (p1 - p0) * (i + 0.5) / n
        lo = c - 0.5 * pkg * (t + b) - thick * nrm
        corners = np.array([lo + a * pkg * t + e * pkg * b + g * thick * nrm
                            for a in (0, 1) for e in (0, 1) for g in (0, 1)])
        boxes.append(box(corners.min(0), corners.max(0)) if np.allclose(np.abs(nrm), np.round(np.abs(nrm))) else None)
        for k in range(3):
            ctr = c + 1e-5 * nrm + (k - 1) * pitch * t
            chips[k].append(quad(ctr - 0.5 * side * (t + b), side * t, side * b))
    if all(bx is not None for bx in boxes):
        s.add(merge(boxes), package)
    for k, spec in enumerate(chip_spectra(WS2812B, radiance_scale=radiance_scale)):
        s.add(merge(chips[k]), Light(spec))


def interior(sun: bool = True) -> tuple[Scene, Camera]:
    """« intérieur » (phase 4) : séjour de 4 × 5 × 2,7 m (mètres). Lumière surtout indirecte,
    sources nombreuses et de puissances très différentes, en partie cachées.
    - Fenêtre (ouverture 2 × 1,3 m dans le mur x = 4) sur un ciel CIE D65 (boîte émissive de
      120 m, luminance Y = 1, unité ≈ 5000 cd/m² : ordre de grandeur d'un ciel clair) et un
      soleil (sphère corps noir 5778 K de 0,53° vue de la pièce, Y = 2·10⁵, élévation 30°),
      sol extérieur gris.
    - 8 lampes : ampoules sphériques de 3 cm, corps noir 2700 K, Y = 4,5 (≈ 800 lm chacune
      dans l'unité ci-dessus), sous des abat-jour opaques ouverts en bas : 3 suspensions,
      2 lampadaires, 2 lampes de table, 1 lampe posée au sol derrière le canapé (cachée).
    - 2 rubans WS2812B de 60 LED (1 m) : sous l'étagère (vers le bas) et derrière la
      télévision (vers le mur) ; luminance d'une puce de 1000 mcd = 1 cd / 0,25 mm² ≈ 800.
    - Sol : parquet (Lambertian) sous un vernis de 5 mm (diélectrique n = 1,5, GGX α = 0,3) :
      reflets brillants ; murs diffus colorés, meubles en pavés.
    Valeurs ILLUSTRATIVES (ordres de grandeur), pas une pièce mesurée."""
    s = Scene(background=0.0)
    W, H, L = 4.0, 2.7, 5.0
    white, beige = Lambertian(0.8), Lambertian((0.70, 0.64, 0.52))
    blue, terra = Lambertian((0.45, 0.55, 0.65)), Lambertian((0.62, 0.32, 0.20))
    wood, dark = Lambertian((0.45, 0.30, 0.17)), Lambertian(0.05)
    fabric, shade_mat = Lambertian((0.25, 0.35, 0.30)), Lambertian((0.85, 0.80, 0.70))
    # sol vernis : parquet + plaque de vernis 5 mm (posée 0,1 mm au-dessus)
    s.add(quad((0, 0, 0), (0, 0, L), (W, 0, 0)), wood)
    s.add(box((0, 1e-4, 0), (W, 5e-3, L)), Dielectric(1.5, roughness=0.3))
    s.add(quad((0, H, 0), (W, 0, 0), (0, 0, L)), white)                       # plafond
    s.add(quad((0, 0, 0), (0, H, 0), (0, 0, L)), beige)                       # mur x = 0
    s.add(quad((0, 0, L), (0, H, 0), (W, 0, 0)), terra)                       # mur z = L
    s.add(quad((0, 0, 0), (W, 0, 0), (0, H, 0)), white)                       # mur z = 0
    wy0, wy1, wz0, wz1 = 0.9, 2.2, 1.5, 3.5                                   # fenêtre (x = W)
    for o, u, v in (((W, 0, 0), (0, 0, L), (0, wy0, 0)), ((W, wy1, 0), (0, 0, L), (0, H - wy1, 0)),
                    ((W, wy0, 0), (0, 0, wz0), (0, wy1 - wy0, 0)), ((W, wy0, wz1), (0, 0, L - wz1), (0, wy1 - wy0, 0))):
        s.add(_inner_quad(o, u, v, (W / 2, H / 2, L / 2)), blue)
    # extérieur : sol gris, boîte de ciel D65, soleil (les murs, à deux faces, ferment la pièce)
    R = 60.0
    s.add(quad((-R, -0.01, -R), (0, 0, 2 * R), (2 * R, 0, 0)), Lambertian(0.2))
    sky = Light(D65(1.0))
    ctr = np.array([W / 2, 0.0, L / 2])
    for o, u, v in (((-R, -0.01, -R), (2 * R, 0, 0), (0, R, 0)), ((-R, -0.01, R), (2 * R, 0, 0), (0, R, 0)),
                    ((-R, -0.01, -R), (0, 0, 2 * R), (0, R, 0)), ((R, -0.01, -R), (0, 0, 2 * R), (0, R, 0)),
                    ((-R, R, -R), (2 * R, 0, 0), (0, 0, 2 * R))):
        s.add(_inner_quad(o, u, v, ctr + (0, R / 2, 0)), sky)
    if sun:
        el, az = np.radians(30.0), np.radians(20.0)
        dsun = np.array([np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)])
        dist = 50.0
        s.add(Sphere(np.array([W / 2, 1.2, L / 2]) + dist * dsun, dist * np.tan(np.radians(0.2665))),
              Light(Blackbody(5778.0, luminance=2e5)))
    # meubles
    s.add(box((0.3, 0, 3.6), (2.3, 0.45, 4.5)), fabric)                       # canapé : assise
    s.add(box((0.3, 0.45, 4.3), (2.3, 0.85, 4.5)), fabric)                    # dossier
    s.add(box((1.0, 0, 1.6), (2.6, 0.74, 2.6)), wood)                         # table
    s.add(box((0.05, 1.5, 0.6), (0.35, 1.53, 2.0)), wood)                     # étagère (mur x = 0)
    s.add(box((2.9, 0, 4.6), (3.9, 0.5, 4.95)), wood)                         # meuble télé
    s.add(box((3.0, 0.9, 4.88), (3.8, 1.4, 4.93)), dark)                      # télévision
    s.add(box((0.05, 0, 0.1), (0.45, 0.55, 0.5)), wood)                       # chevet
    s.add(box((3.3, 0, 0.2), (3.9, 0.75, 0.8)), wood)                         # commode
    bulb = Light(Blackbody(2700.0, luminance=4.5))

    def lamp(x, y, z, r_top, r_bot, h, pole=0.0):
        s.add(_frustum(r_bot, 0.0, r_top, h).transformed(np.eye(3), (x, y, z)), shade_mat)
        s.add(_disk(r_top, h, up=True).transformed(np.eye(3), (x, y, z)), shade_mat)
        s.add(Sphere((x, y + 0.45 * h, z), 0.03), bulb)
        if pole > 0:
            s.add(box((x - 0.015, y - pole, z - 0.015), (x + 0.015, y + 0.45 * h - 0.035, z + 0.015)), dark)
    for x in (1.4, 2.2):
        lamp(x, 1.95, 2.1, 0.07, 0.2, 0.25)                                    # suspensions (table)
    lamp(3.2, 2.0, 3.2, 0.07, 0.2, 0.25)                                       # suspension
    lamp(0.25, 1.5, 3.3, 0.12, 0.2, 0.3, pole=1.5)                             # lampadaires
    lamp(3.6, 1.5, 1.2, 0.12, 0.2, 0.3, pole=1.5)
    lamp(0.25, 0.55, 0.3, 0.07, 0.12, 0.2)                                     # lampes de table
    lamp(3.6, 0.75, 0.5, 0.07, 0.12, 0.2)
    lamp(1.3, 0.0, 4.75, 0.08, 0.12, 0.2)                                      # derrière le canapé
    pkg = Lambertian(0.8)
    _led_strip(s, (0.2, 1.4999, 0.75), (0.2, 1.4999, 1.85), 60, (0, -1, 0), 800.0, pkg)     # sous l'étagère
    _led_strip(s, (2.9, 1.15, 4.8799), (3.9, 1.15, 4.8799), 60, (0, 0, 1), 800.0, pkg)    # derrière la télé
    cam = Camera((0.35, 1.6, 0.35), (2.6, 1.0, 4.0), fov_y_deg=62)
    return s, cam


def glassware(spot_luminance: float = 2e4) -> tuple[Scene, Camera]:
    """« verrerie » (phase 4) : table dans une pièce sombre (mètres), éclairée par un spot
    (sphère 3000 K de 12 mm au fond d'un tube opaque de 25 cm, faisceau d'environ ±8°).
    Verre à pied (maillage de révolution) et gobelet en N-BK7, prisme et boule en N-SF11.
    Révèle : caustiques (chemins L S* D S* E, hors de portée de la NEE), franges de
    dispersion, contraste de polarisation des reflets (filtre de caméra)."""
    s = Scene(background=0.0)
    s.add(quad((-2, 0, -2), (0, 0, 4), (4, 0, 0)), Lambertian(0.05))                # sol
    s.add(quad((-2, 0, 2), (0, 3, 0), (4, 0, 0)), Lambertian(0.08))                 # mur du fond
    s.add(box((-0.8, 0.72, -0.5), (0.8, 0.75, 0.5)), Lambertian((0.55, 0.50, 0.45)))  # plateau
    bk7, sf11 = Dielectric(GLASSES["N-BK7"]), Dielectric(GLASSES["N-SF11"])
    wine = [(0, 0), (0.035, 0), (0.035, 0.004), (0.006, 0.008), (0.004, 0.02), (0.004, 0.07),
            (0.02, 0.08), (0.034, 0.10), (0.040, 0.13), (0.037, 0.165), (0.0355, 0.165),
            (0.0385, 0.13), (0.0325, 0.101), (0.019, 0.0835), (0, 0.079)]
    s.add(lathe(wine, 96, center=(-0.12, 0.75, 0.05)), bk7)
    tumbler = [(0, 0), (0.035, 0), (0.038, 0.10), (0.0365, 0.10), (0.0335, 0.008), (0, 0.008)]
    s.add(lathe(tumbler, 96, center=(0.06, 0.75, 0.13)), bk7)
    s.add(prism((0.17, 0.78, -0.03), 0.06, 0.06), sf11)
    s.add(Sphere((-0.03, 0.78, -0.09), 0.03), sf11)
    # spot : tube noir mat ouvert vers la cible, fond fermé, ampoule au fond
    target = np.array([0.0, 0.75, 0.02])
    pos = np.array([0.45, 1.95, -0.55])
    Rm = _frame_y_to(target - pos)
    black = Lambertian(0.02)
    s.add(_frustum(0.025, 0.0, 0.025, 0.25).transformed(Rm, pos), black)
    s.add(_disk(0.025, 0.0, up=False).transformed(Rm, pos), black)
    s.add(Sphere(pos + Rm @ np.array([0, 0.02, 0]), 0.012), Light(Blackbody(3000.0, luminance=spot_luminance)))
    return s, Camera((0.0, 1.12, -0.75), (0.0, 0.80, 0.03), fov_y_deg=38)


def demo(bar_luminance: float = 6.0, fill_luminance: float = 1.0) -> tuple[Scene, Camera]:
    """« demo » (itération 3, but B) : scène de démonstration en mètres, faite pour être
    regardée en mouvement.
    - Dispersion VUE À TRAVERS le verre : barres lumineuses verticales fines (6500 K, 2 cm de
      large, tous les 25 cm) devant un mur sombre ; vues à travers le prisme N-SF11 et la
      boule N-SF11, chaque barre s'étale en spectre. (Un spectre PROJETÉ sur le mur par un
      pinceau serait une caustique L S S D E, que le chemin parti de la caméra ne trouve
      presque jamais : essayé, invisible à 512 spp ; c'est l'étape des caustiques.)
    - Diffusion sous la surface : sphère de « jade » (diélectrique n = 1,61 rempli d'un milieu
      diffusant : σs = 12 m⁻¹, g = 0,3, σa faible dans le vert, fort dans le rouge et le bleu ;
      valeurs ILLUSTRATIVES).
    - Panneau 6500 K faible au plafond pour déboucher les ombres."""
    s = Scene(background=0.0)
    s.add(quad((-2, 0, -2), (0, 0, 4), (4, 0, 0)), Lambertian(0.6))                  # sol
    s.add(quad((-2, 0, 1.2), (0, 2.5, 0), (4, 0, 0)), Lambertian(0.08))              # mur du fond, sombre
    s.add(quad((-0.8, 2.4, -0.6), (1.6, 0, 0), (0, 0, 1.2)), Light(Blackbody(6500, luminance=fill_luminance)))
    bars = [quad((x - 0.01, 0.0, 1.19), (0.0, 1.6, 0.0), (0.02, 0.0, 0.0)) for x in np.arange(-1.75, 1.76, 0.25)]
    s.add(merge(bars), Light(Blackbody(6500, luminance=bar_luminance)))
    sf11 = Dielectric(GLASSES["N-SF11"])
    flip = np.diag([-1.0, 1.0, -1.0])                                                # sommet vers la caméra
    s.add(prism((0.0, 0.0, 0.0), 0.40, 0.70).transformed(flip, (0.0, 0.35, 0.35)), sf11)
    jade_sa = Tabulated([380, 440, 500, 530, 560, 600, 650, 780], [9.0, 6.0, 1.2, 0.6, 1.0, 4.0, 7.0, 9.0])
    jade = Dielectric(1.61, roughness=0.05, medium=Medium(jade_sa, 12.0, 0.3))
    s.add(Sphere((-0.75, 0.28, -0.45), 0.28), jade)
    s.add(Sphere((0.75, 0.15, -0.35), 0.15), sf11)
    return s, Camera((0.2, 1.1, -2.2), (0.0, 0.35, 0.4), fov_y_deg=45)


def _rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])


def _rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])


def iridescence(films: bool = True, panel_luminance: float = 3.0) -> tuple[Scene, Camera]:
    """« irisations » (itération 3, étape 3) : couches minces, en mètres. Pièce sombre, grandes
    sources douces 6500 K (panneau au plafond, panneau vertical derrière la caméra, barre
    latérale) pour que les films aient de larges reflets à colorer. Valeurs ILLUSTRATIVES :
    - deux bulles de savon (film n = 1,33, drainé : plus mince en haut, tourbillons) ;
    - deux vitres N-BK7 face à la caméra, nue et traitée antireflet MgF₂ quart d'onde à 550 nm
      (reflet blanc de 4 % contre reflet pourpre faible) ;
    - une flaque d'eau sombre couverte d'un film d'huile (n = 1,47, 250 à 900 nm, tourbillons) ;
    - deux sphères de cuivre oxydé (oxyde n = 2,0 d'épaisseur croissante vers le bas), lisse et
      rugueuse (α = 0,15).
    films=False : mêmes objets sans film (mesure du coût et de l'effet)."""
    f = (lambda film: film) if films else (lambda film: None)
    s = Scene(background=0.0)
    s.add(quad((-3, 0, -3), (0, 0, 6), (6, 0, 0)), Lambertian(0.10))                  # sol sombre
    s.add(quad((-3, 0, 1.4), (0, 2.6, 0), (6, 0, 0)), Lambertian(0.04))                # mur du fond
    white = Blackbody(6500, luminance=panel_luminance)
    s.add(quad((-1.2, 2.4, -1.4), (2.4, 0, 0), (0, 0, 2.78)), Light(white))            # plafond, normale −y
    s.add(quad((-1.5, 0.3, -2.8), (3.0, 0, 0), (0, 1.8, 0)), Light(white))            # derrière la caméra, normale +z
    s.add(quad((2.6, 0.2, -0.6), (0, 0, 1.2), (0, 0.12, 0)), Light(Blackbody(6500, luminance=4 * panel_luminance)))  # barre, −x
    # bulles
    soap = ThinFilm(1.33, 650.0, slope_nm=-520.0, swirl=0.45, swirl_freq=5.0)
    soap2 = ThinFilm(1.33, 420.0, slope_nm=-330.0, swirl=0.5, swirl_freq=7.0)
    s.add(Sphere((-0.62, 0.62, 0.25), 0.30), ThinSheet(soap) if films else Dielectric(1.0001))
    s.add(Sphere((-0.15, 1.02, 0.55), 0.17), ThinSheet(soap2) if films else Dielectric(1.0001))
    # vitres posées sur le sol, face à la caméra, inclinées de 20° vers l'arrière : elles
    # reflètent le panneau situé derrière la caméra
    bk7 = GLASSES["N-BK7"]
    plate = box((-0.20, 0.0, -0.006), (0.20, 0.50, 0.006)).transformed(_rot_x(20.0))
    s.add(plate.transformed(_rot_y(-8), (0.38, 0.0, 0.30)), Dielectric(bk7))
    s.add(plate.transformed(_rot_y(-8), (0.86, 0.0, 0.36)),
          Dielectric(bk7, coating=f(ThinFilm.quarter_wave(1.38, 550.0))))
    # flaque d'huile sur l'eau (lame d'eau mince posée sur le sol sombre)
    oil = ThinFilm(1.47, 560.0, slope_nm=0.0, swirl=0.6, swirl_freq=3.0)
    s.add(quad((-0.45, 0.004, -1.05), (0, 0, 0.47), (1.0, 0, 0)), Dielectric(1.333, coating=f(oil)))
    # cuivre oxydé : oxyde plus épais en bas
    oxide = ThinFilm(2.0, 140.0, slope_nm=-90.0, swirl=0.25, swirl_freq=8.0)
    s.add(Sphere((0.05, 0.20, -0.05), 0.20), Conductor("Cu", coating=f(oxide)))
    s.add(Sphere((-0.95, 0.13, -0.35), 0.13), Conductor("Cu", roughness=0.15, coating=f(oxide)))
    return s, Camera((0.0, 1.45, -2.1), (0.0, 0.32, 0.2), fov_y_deg=50)


def boite(**kw):
    """Boîte IKEA 365+ en verre, eau savonneuse, mousse, bulles irisées, gouttes, studio photo
    (millimètres ; pathtracer/tupperware.py et pathtracer/foam.py). Arguments : ceux de
    `tupperware.build` (level, foam, turbidity_per_m, backdrop, key, …)."""
    from .tupperware import build
    s, cam, _ = build(**kw)
    return s, cam


# Réglages du visualiseur par scène (rebonds : contacts avec la frontière et réflexions
# totales comptés, cf. renders/phase4_litho_depth.json). light_sampler (phase 4, outil 2) :
# l'arbre de sources seulement là où il paie à 1080p (lithophanie : efficacité ×2,2 à ×4,8) ;
# intérieur : variance ×0,87 pour +38 % de temps (perte), verrerie : une seule source.
VIEW_DEFAULTS = {"lithophanie": {"max_depth": 32, "light_sampler": "tree"},
                 "boîte": {"max_depth": 48, "light_sampler": "cdf", "sheet_cross_max": 16, "curve": "agx"},
                 "intérieur": {"max_depth": 12, "light_sampler": "cdf"},
                 "verrerie": {"max_depth": 16, "light_sampler": "cdf"},
                 "demo": {"max_depth": 16, "light_sampler": "cdf"},
                 "irisations": {"max_depth": 16, "light_sampler": "cdf"}}

SCENES = {"cornell": cornell_box, "vitrine": showcase, "polarisation": polarization_demo,
          "lithophanie": lithophane, "intérieur": interior, "verrerie": glassware, "demo": demo,
          "irisations": iridescence, "boîte": boite}
