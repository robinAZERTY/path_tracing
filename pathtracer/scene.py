"""
Description de scène et compilation en tables pour le GPU.

    scene = Scene(background=0.0)
    scene.add(Sphere((0, 1, 0), 1), Lambertian((0.8, 0.2, 0.2)))
    compiled = scene.compile()

Organisation GPU (dispositions identiques à shaders/scene.slang) :
- un maillage = une BLAS = une instance de la TLAS (InstanceID = indice d'objet) ;
  toutes les sphères analytiques = une BLAS d'AABB (primitives procédurales), dernière
  instance ;
- spectres : tous les spectres cuits sur la grille fine (4001 valeurs, 0,1 nm), le n° 0 est
  le spectre nul ; stockés pour le GPU à 1 nm (401 valeurs) quand l'interpolation à 1 nm
  reproduit la grille fine à 5·10⁻⁴ du maximum près (spectres lisses : tables 10× plus
  petites, tenant en cache), sinon à 0,1 nm (raies, données mesurées fines) ;
- `lights` : chaque triangle émissif et chaque sphère émissive, choisis en NEE
  proportionnellement à leur puissance (∫Le dλ × aire) ; `light_cdf` cumulée.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Mesh, Shape, Sphere
from .materials import (DIELECTRIC, FILM_DTYPE, FILM_SHIFT, FLAG_FILM, FLAG_NESTED, LIGHT, MATERIAL_DTYPE,
                        SPECTRUM_KEYS, Material)
from .spectral import LAMBDA_GRID, N_LAMBDA, Spectrum, as_spectrum

NO_LIGHT = 0xFFFFFFFF
OBJ_SMOOTH = 1          # maillage avec normales d'ombrage
OBJ_SPHERES = 2         # instance des sphères analytiques
LIGHT_TRIANGLE, LIGHT_SPHERE = 0, 1
COARSE_STEP = 10                         # 1 nm = 10 pas de la grille fine
N_COARSE = 401
SPEC_FINE = 0x80000000                   # bit de la poignée : spectre stocké à 0,1 nm
COARSE_TOL = 5e-4                        # erreur d'interpolation admise (relative au maximum)

OBJECT_DTYPE = np.dtype([("material", "<u4"), ("first_tri", "<u4"), ("light_base", "<u4"), ("flags", "<u4")])
SPHERE_DTYPE = np.dtype([("center_radius", "<f4", 4), ("material", "<u4"), ("light", "<u4"),
                         ("pad", "<u4", 2)])
LIGHT_DTYPE = np.dtype([("a", "<f4", 4), ("b", "<f4", 4), ("c", "<f4", 4), ("type", "<u4"),
                        ("emission", "<u4"), ("pmf", "<f4"), ("area", "<f4")])


@dataclass
class CompiledScene:
    spectra: np.ndarray              # (Ns, N_LAMBDA) float64, grille fine ; ligne 0 = 0
    spectrum_values: np.ndarray      # (Σn,) float32 : valeurs stockées pour le GPU
    spectrum_handles: np.ndarray     # (Ns,) uint32 : début | SPEC_FINE (shaders/spectrum.slang)
    materials: np.ndarray            # (Nm,) MATERIAL_DTYPE
    meshes: list                     # [(positions (V,3) f32, indices (T,3) u32)] pour les BLAS
    positions: np.ndarray            # (ΣV, 4) f32
    normals: np.ndarray              # (ΣV, 4) f32 (0 pour les maillages à facettes)
    indices: np.ndarray              # (3 ΣT,) u32, indices de sommets GLOBAUX
    objects: np.ndarray              # (Nmesh + 1,) OBJECT_DTYPE (dernier : sphères)
    spheres: np.ndarray              # (Nsph,) SPHERE_DTYPE
    lights: np.ndarray               # (Nl,) LIGHT_DTYPE
    light_cdf: np.ndarray            # (Nl,) f32
    background: int                  # n° de spectre de l'environnement
    material_objects: list = field(default_factory=list)   # Material Python par ligne
    background_spectrum: np.ndarray | None = None          # fond sur la grille fine (None : noir)
    lam_pdf: np.ndarray | None = None    # (LAM_BINS,) f32 : densité visée des λ (outil 1), par nm
    lam_inv: np.ndarray | None = None    # (LAM_INV_N + 1,) f32 : table F⁻¹ lue par le GPU
    light_emitter: np.ndarray | None = None   # (Nl,) u32 : objet émetteur de chaque source (arbre)
    films: np.ndarray | None = None  # (max(1, Nf),) FILM_DTYPE (itération 3, étape 3) ; ligne factice sans film
    n_films: int = 0

    @property
    def triangle_count(self) -> int:
        return len(self.indices) // 3

    @property
    def n_lights(self) -> int:
        return len(self.lights)


class Scene:
    def __init__(self, background=0.0):
        self.background = as_spectrum(background, kind="illuminant")
        if self.background.bake().min() < 0:
            raise ValueError("fond : radiance ≥ 0 requise")
        self.objects: list[tuple[Shape, Material]] = []

    def add(self, shape: Shape, material: Material) -> "Scene":
        if not isinstance(shape, Shape):
            raise TypeError("shape doit être une Sphere ou un Mesh")
        if not isinstance(material, Material):
            raise TypeError("material doit être un Material")
        self.objects.append((shape, material))
        return self

    @property
    def triangle_count(self) -> int:
        return sum(s.triangle_count for s, _ in self.objects if isinstance(s, Mesh))

    # ------------------------------------------------------------------
    def compile(self) -> CompiledScene:
        if not self.objects:
            raise ValueError("scène vide")
        spectra: list[np.ndarray] = [np.zeros(N_LAMBDA)]
        spec_index: dict[int, int] = {}

        def sid(s: Spectrum) -> int:
            if id(s) not in spec_index:
                spec_index[id(s)] = len(spectra)
                spectra.append(s.bake())
            return spec_index[id(s)]

        mats: list[Material] = []
        mat_index: dict[int, int] = {}

        def mid(m: Material) -> int:
            if id(m) not in mat_index:
                mat_index[id(m)] = len(mats)
                mats.append(m)
            return mat_index[id(m)]

        background = sid(self.background) if self.background.bake().max() > 0 else 0

        meshes, pos, nrm, idx, objects = [], [], [], [], []
        spheres, lights, power = [], [], []
        emitter, n_emit = [], 0            # n° d'émetteur (objet) de chaque source
        v_base = t_base = 0
        for shape, mat in self.objects:
            m = mid(mat)
            emissive = mat.kind == LIGHT
            mean_e = float(mat.emission.bake().mean()) if emissive else 0.0
            if isinstance(shape, Sphere):
                light = NO_LIGHT
                if emissive and mean_e > 0:
                    light = len(lights)
                    rec = np.zeros((), LIGHT_DTYPE)
                    rec["a"] = [*shape.center, shape.radius]
                    rec["type"], rec["emission"], rec["area"] = LIGHT_SPHERE, m, shape.area
                    lights.append(rec)
                    power.append(mean_e * shape.area)
                    emitter.append(n_emit)
                    n_emit += 1
                s = np.zeros((), SPHERE_DTYPE)
                s["center_radius"] = [*shape.center, shape.radius]
                s["material"], s["light"] = m, light
                spheres.append(s)
            elif isinstance(shape, Mesh):
                tris = shape.triangles()
                light_base = NO_LIGHT
                if emissive and mean_e > 0:
                    light_base = len(lights)
                    areas = shape.triangle_areas()
                    for k in range(len(tris)):
                        rec = np.zeros((), LIGHT_DTYPE)
                        rec["a"][:3] = tris[k, 0]
                        rec["b"][:3] = tris[k, 1] - tris[k, 0]
                        rec["c"][:3] = tris[k, 2] - tris[k, 0]
                        rec["type"], rec["emission"], rec["area"] = LIGHT_TRIANGLE, m, areas[k]
                        lights.append(rec)
                        power.append(mean_e * areas[k])
                        emitter.append(n_emit)
                    n_emit += 1
                obj = np.zeros((), OBJECT_DTYPE)
                obj["material"], obj["first_tri"], obj["light_base"] = m, t_base, light_base
                obj["flags"] = OBJ_SMOOTH if shape.normals is not None else 0
                objects.append(obj)
                meshes.append((shape.positions.astype(np.float32), shape.indices.astype(np.uint32)))
                pos.append(shape.positions)
                nrm.append(shape.normals if shape.normals is not None else np.zeros_like(shape.positions))
                idx.append(shape.indices + v_base)
                v_base += len(shape.positions)
                t_base += len(shape.indices)
            else:
                raise TypeError(type(shape))

        obj = np.zeros((), OBJECT_DTYPE)
        obj["material"], obj["light_base"], obj["flags"] = 0, NO_LIGHT, OBJ_SPHERES
        objects.append(obj)

        mat_table = np.zeros(len(mats), MATERIAL_DTYPE)
        for i, m in enumerate(mats):
            sp = m.spectra()
            mat_table[i]["kind"] = m.kind
            for key in SPECTRUM_KEYS:
                mat_table[i][key] = sid(sp[key]) if key in sp else 0
            mat_table[i]["alpha"] = m.alpha
            mat_table[i]["flags"] = m.flags()
        # volumes imbriqués : dès qu'un diélectrique a une priorité, tous en ont une (1 par défaut)
        dielectrics = [i for i, m in enumerate(mats) if m.kind == DIELECTRIC]
        if any(getattr(mats[i], "priority", None) is not None for i in dielectrics):
            if len(mats) >= 1 << 20:
                raise ValueError("volumes imbriqués : 2²⁰ matériaux au plus (n° rangé sur 20 bits)")
            for i in dielectrics:
                if mats[i].coating is not None:
                    raise ValueError("couche mince sur un diélectrique dans une scène à volumes imbriqués : hors périmètre")
                p = mats[i].priority if mats[i].priority is not None else 1
                mat_table[i]["flags"] |= FLAG_NESTED | (p << FILM_SHIFT)
        # couches minces : une ligne de FilmData par matériau traité, n° dans les flags
        films, film_ior = [], []
        for i, m in enumerate(mats):
            if getattr(m, "coating", None) is not None:
                mat_table[i]["flags"] |= FLAG_FILM | (len(films) << FILM_SHIFT)
                films.append(m.coating.record())
                film_ior.append(sid(m.coating.ior))

        power = np.asarray(power, dtype=float)
        pmf = power / power.sum() if len(power) else power
        cdf = np.cumsum(pmf)
        if len(cdf):
            cdf[-1] = 1.0
        lights_arr = np.array(lights, dtype=LIGHT_DTYPE).reshape(-1)
        lights_arr["pmf"] = pmf

        def stack4(parts):
            if not parts:
                return np.zeros((0, 4), np.float32)
            a = np.concatenate(parts)
            out = np.zeros((len(a), 4), np.float32)
            out[:, :3] = a
            return out

        lam_density = lambda_density(self.objects)
        lam_pdf = lam_density.astype(np.float32)
        lam_inv = lambda_inverse_table(lam_density)
        values, handles = pack_spectra(spectra)
        for key in SPECTRUM_KEYS:
            mat_table[key] = handles[mat_table[key]]
        for i, m in enumerate(mats):
            for key, raw in m.raw_fields().items():
                mat_table[i][key] = raw
        if len(lights_arr):
            lights_arr["emission"] = mat_table["emission"][lights_arr["emission"]]   # matériau → poignée
        film_table = np.zeros(max(1, len(films)), FILM_DTYPE)
        for j, (rec, h) in enumerate(zip(films, film_ior)):
            film_table[j] = rec
            film_table[j]["ior"] = handles[h]
        return CompiledScene(
            spectra=np.array(spectra), spectrum_values=values, spectrum_handles=handles,
            materials=mat_table, meshes=meshes,
            positions=stack4(pos), normals=stack4(nrm),
            indices=(np.concatenate(idx).astype(np.uint32).ravel() if idx else np.zeros(0, np.uint32)),
            objects=np.array(objects, dtype=OBJECT_DTYPE).reshape(-1),
            spheres=np.array(spheres, dtype=SPHERE_DTYPE).reshape(-1),
            lights=lights_arr, light_cdf=cdf.astype(np.float32),
            background=int(handles[background]), material_objects=mats,
            background_spectrum=spectra[background] if background else None,
            lam_pdf=lam_pdf, lam_inv=lam_inv, light_emitter=np.array(emitter, np.uint32),
            films=film_table, n_films=len(films))


LAM_BINS = 400                           # bins de 1 nm de la densité visée


def lambda_density(objects, uniform_mix: float = 0.05) -> np.ndarray:
    """Densité des λ (phase 4, outil 1), par nm, constante par bins de 1 nm :
    ∝ (Σ émission × aire des sources) × (x̄ + ȳ + z̄), mêlée à `uniform_mix` d'uniforme
    (défensif : p > 0 partout, donc estimateur sans biais même là où les sources n'émettent
    pas) ; intégrale 1 sur [380, 780] nm. Sans source émissive : uniforme. `objects` : liste
    (forme, matériau) d'une Scene. Reprise telle quelle de l'oracle du diagnostic."""
    from .spectral import LAMBDA_MAX, LAMBDA_MIN, cie_xyz_bar
    em = np.zeros_like(LAMBDA_GRID)
    for sh, m in objects:
        if m.kind == LIGHT:
            area = sh.area if isinstance(sh, Sphere) else float(sh.triangle_areas().sum())
            em += area * m.emission.bake()
    if not em.max() > 0:
        return np.full(LAM_BINS, 1.0 / (LAMBDA_MAX - LAMBDA_MIN))
    target = em * cie_xyz_bar(LAMBDA_GRID).sum(axis=1)
    edges = np.linspace(LAMBDA_MIN, LAMBDA_MAX, LAM_BINS + 1)
    idx = np.minimum(((LAMBDA_GRID - LAMBDA_MIN) / (LAMBDA_MAX - LAMBDA_MIN) * LAM_BINS).astype(int), LAM_BINS - 1)
    b = np.bincount(idx, weights=target, minlength=LAM_BINS) / np.bincount(idx, minlength=LAM_BINS)
    w = edges[1] - edges[0]
    b = b / (b.sum() * w)
    return (1.0 - uniform_mix) * b + uniform_mix / (LAMBDA_MAX - LAMBDA_MIN)


LAM_INV_N = 1024                         # cellules équiprobables de F⁻¹ (shaders/spectrum.slang)


def lambda_inverse_table(density: np.ndarray) -> np.ndarray:
    """Table GPU des λ selon les sources : inv[j] = F⁻¹(j / LAM_INV_N), j = 0 … LAM_INV_N
    (float32, strictement croissante, inv[0] = 380, inv[N] = 780), F étant la répartition
    (linéaire par morceaux) de la densité constante par bins `density`. Le shader interpole
    linéairement entre deux nœuds : la loi effectivement tirée est constante sur chaque cellule
    [inv[j], inv[j+1]], de densité (1/N) / (inv[j+1] − inv[j]), et c'est cette densité-là
    (calculée sur les mêmes float32) qui donne le poids : sans biais quel que soit l'écart à
    `density`."""
    from .spectral import LAMBDA_MAX, LAMBDA_MIN
    pdf = np.asarray(density, np.float64)
    edges = np.linspace(LAMBDA_MIN, LAMBDA_MAX, len(pdf) + 1)
    cdf = np.concatenate([[0.0], np.cumsum(pdf * np.diff(edges))])
    cdf /= cdf[-1]
    inv = np.interp(np.arange(LAM_INV_N + 1) / LAM_INV_N, cdf, edges).astype(np.float32)
    inv[0], inv[-1] = LAMBDA_MIN, LAMBDA_MAX
    if not (np.diff(inv) > 0).all():
        raise ValueError("table F⁻¹ des λ non strictement croissante (densité nulle ou trop piquée)")
    return inv


def pack_spectra(fine: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Valeurs concaténées (float32) et poignée (début | SPEC_FINE) de chaque spectre ;
    résolution 1 nm si l'interpolation linéaire à 1 nm reproduit la grille fine à COARSE_TOL
    du maximum près, sinon 0,1 nm. Le spectre n° 0 (nul) doit avoir la poignée 0."""
    coarse_grid = LAMBDA_GRID[::COARSE_STEP]
    values, handles, start = [], [], 0
    for v in fine:
        c = v[::COARSE_STEP]
        err = np.abs(np.interp(LAMBDA_GRID, coarse_grid, c) - v).max()
        coarse = err <= COARSE_TOL * max(float(np.abs(v).max()), 1e-30)
        values.append(c if coarse else v)
        handles.append(start | (0 if coarse else SPEC_FINE))
        start += len(values[-1])
    return np.concatenate(values).astype(np.float32), np.array(handles, dtype=np.uint32)
