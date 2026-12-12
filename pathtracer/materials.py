"""Matériaux (description) : cuisson en spectres + une ligne de la table `MaterialData`
lue par shaders/materials.slang. Aucune physique ici, seulement des validations.

Types (mêmes valeurs dans shaders/materials.slang, vérifiées par test_scene.py) :
- Lambertian(albedo)                      BRDF ρ/π
- Mirror(reflectance, roughness=0)        réflexion spéculaire R(λ) ; GGX si roughness > 0
- Dielectric(ior, roughness=0, absorption=None, medium=None, priority=None)
                                          (priority : volume imbriqué, scène « boîte »)
                                          Fresnel + Snell, verre dispersif si n dépend de λ ;
                                          microfacettes GGX si roughness > 0 ;
                                          Beer-Lambert e^{−σa d} à l'intérieur (absorption), OU
                                          milieu diffusant homogène (medium, phase 4)
- Medium(sigma_a, sigma_s, g=0)           milieu homogène (coefficients en unités⁻¹ de la
                                          scène), fonction de phase de Henyey-Greenstein
- Light(emission)                         émetteur lambertien NON réfléchissant ; triangles :
                                          côté de la normale seulement ; sphères : vers l'extérieur
- Conductor(metal | n=…, k=…, roughness=0)
                                          métal d'indice complexe n + ik (Fresnel complexe,
                                          polarisation elliptique en mode polarisé) ; GGX si
                                          roughness > 0 ; METALS : "Au", "Ag", "Cu", "Al"
- Polarizer(axis)                         feuille polarisante linéaire idéale (traversée sans
                                          déviation) : axe de transmission = axis projeté ⊥ au
                                          rayon ; transmittance ½ en mode non polarisé
- ThinFilm(ior, thickness_nm, …)          couche mince transparente (itération 3, étape 3) :
                                          interférences d'Airy ; se pose sur un Dielectric
                                          lisse ou un Conductor (coating=), ou forme une
                                          ThinSheet (film libre dans l'air : bulle de savon)
- ThinSheet(film)                         film libre, deux faces dans l'air : réflexion ou
                                          traversée sans déviation
"""
from __future__ import annotations

import numpy as np

from functools import lru_cache
from pathlib import Path

from .spectral import Spectrum, Tabulated, as_spectrum

LAMBERT, MIRROR, DIELECTRIC, LIGHT, CONDUCTOR, POLARIZER, THIN_SHEET = 0, 1, 2, 3, 4, 5, 6
FLAG_DISPERSIVE = 1
FLAG_MEDIUM = 2         # diélectrique rempli d'un milieu diffusant (shaders/medium.slang)
FLAG_FILM = 4           # couche mince : n° de la ligne de FilmData dans les bits FILM_SHIFT et au-delà
FILM_SHIFT = 8
FLAG_NESTED = 16        # volume imbriqué (scène « boîte ») : priorité dans les bits FILM_SHIFT et au-delà
PRIORITY_MAX = 254

ROUGHNESS_MIN = 1e-4

#: Disposition de shaders/scene.slang::MaterialData (8 × 4 octets). Diélectrique à milieu
#: (FLAG_MEDIUM) : albedo = poignée de σs, emission = poignée de σa, k = bits float de g
#: (champs inutilisés par un diélectrique : la table garde sa taille, le noyau sans milieu
#: est inchangé).
MATERIAL_DTYPE = np.dtype([("kind", "<u4"), ("albedo", "<u4"), ("emission", "<u4"), ("ior", "<u4"),
                           ("absorption", "<u4"), ("alpha", "<f4"), ("flags", "<u4"), ("k", "<u4")])
#: Clés de spectres d'un matériau (champs poignées de MaterialData)
SPECTRUM_KEYS = ("albedo", "emission", "ior", "absorption", "k")
#: Disposition de shaders/scene.slang::FilmData (32 octets) : poignée de n1(λ), épaisseur d0
#: (nm), pente (nm), amplitude des tourbillons, axe du drainage, fréquence des tourbillons
FILM_DTYPE = np.dtype([("ior", "<u4"), ("d0", "<f4"), ("slope", "<f4"), ("swirl", "<f4"),
                       ("axis", "<f4", 3), ("freq", "<f4")])

DATA_DIR = Path(__file__).resolve().parent / "data" / "nk"
#: Métaux fournis (pathtracer/data/nk/*.txt, sources dans l'en-tête de chaque fichier) :
#: Au, Ag, Cu : Johnson & Christy 1972 ; Al : McPeak et al. 2015 (refractiveindex.info, CC0)
METALS = ("Au", "Ag", "Cu", "Al")


@lru_cache(maxsize=None)
def metal_nk(name: str) -> tuple[Tabulated, Tabulated]:
    """(n(λ), k(λ)) tabulés d'un métal de METALS (interpolation linéaire en λ)."""
    if name not in METALS:
        raise ValueError(f"métal inconnu {name!r} ; disponibles : {', '.join(METALS)}")
    data = np.loadtxt(DATA_DIR / f"{name}.txt", comments="#")
    lam = data[:, 0] * 1000.0
    return Tabulated(lam, data[:, 1]), Tabulated(lam, data[:, 2])


class Material:
    kind: int = -1

    def spectra(self) -> dict[str, Spectrum]:
        """Spectres à cuire : clés parmi albedo, emission, ior, absorption."""
        return {}

    alpha: float = 0.0

    def flags(self) -> int:
        return 0

    def raw_fields(self) -> dict[str, np.uint32]:
        """Champs écrits tels quels dans MaterialData après les poignées (polariseur)."""
        return {}

    @property
    def is_emissive(self) -> bool:
        return self.kind == LIGHT

    coating: "ThinFilm | None" = None

    def aov_albedo(self) -> np.ndarray | float:
        """Albédo vu par le débruiteur (shaders/aov.slang), sur LAMBDA_GRID ou constante ;
        converti en RVB par pathtracer/denoise.py. Par défaut 1 (diélectriques : « either
        1 or … the Fresnel blend », documentation d'OIDN)."""
        return 1.0


def _check_roughness(r: float) -> float:
    r = float(r)
    if r != 0.0 and not (ROUGHNESS_MIN <= r <= 1.0):
        raise ValueError(f"rugosité α : 0 (lisse) ou dans [{ROUGHNESS_MIN}, 1]")
    return r


def _check_bounded(s: Spectrum, what: str):
    v = s.bake()
    if v.min() < 0 or v.max() > 1 + 1e-9:
        raise ValueError(f"{what} doit être dans [0, 1] pour tout λ")


class Lambertian(Material):
    kind = LAMBERT

    def __init__(self, albedo=0.8):
        self.albedo = as_spectrum(albedo)
        _check_bounded(self.albedo, "l'albédo")

    def spectra(self):
        return {"albedo": self.albedo}

    def aov_albedo(self):
        return self.albedo.bake()


class Mirror(Material):
    kind = MIRROR

    def __init__(self, reflectance=1.0, roughness: float = 0.0):
        self.reflectance = as_spectrum(reflectance)
        _check_bounded(self.reflectance, "la réflectance")
        self.alpha = _check_roughness(roughness)

    def spectra(self):
        return {"albedo": self.reflectance}

    def aov_albedo(self):
        return self.reflectance.bake()


class Medium:
    """Milieu homogène diffusant : σa(λ), σs(λ) ≥ 0 (unités⁻¹ de la scène : mm⁻¹ pour les
    scènes en mm), fonction de phase de Henyey-Greenstein de paramètre g ∈ ]−1, 1[ (g > 0 :
    diffusion vers l'avant). Se place dans un diélectrique : Dielectric(..., medium=Medium(...))."""

    def __init__(self, sigma_a=0.0, sigma_s=1.0, g: float = 0.0):
        self.sigma_a = as_spectrum(sigma_a, kind="illuminant")
        self.sigma_s = as_spectrum(sigma_s, kind="illuminant")
        a, sc = self.sigma_a.bake(), self.sigma_s.bake()
        if a.min() < 0 or sc.min() < 0:
            raise ValueError("σa ≥ 0 et σs ≥ 0 requis")
        if not sc.max() > 0:
            raise ValueError("σs nul partout : utiliser Dielectric(absorption=σa) (Beer-Lambert)")
        if not (a + sc).min() > 0:
            raise ValueError("σt = σa + σs doit être > 0 pour tout λ")
        self.g = float(g)
        if not -0.999 <= self.g <= 0.999:
            raise ValueError("g dans [−0,999 ; 0,999]")


class Dielectric(Material):
    kind = DIELECTRIC

    def __init__(self, ior=1.5, roughness: float = 0.0, absorption=None, medium: Medium | None = None,
                 coating: "ThinFilm | None" = None, priority: int | None = None):
        """priority (volumes imbriqués, shaders/integrator.slang, HAS_NESTED) : entier de 1 à
        PRIORITY_MAX ; dès qu'un diélectrique de la scène en a une, TOUS sont des volumes (priorité
        1 par défaut). Là où des volumes se chevauchent, le plus prioritaire l'emporte : l'eau
        (2) peut mordre dans le verre (3), une bulle d'air (4) dans l'eau. Deux volumes qui se
        chevauchent doivent avoir des priorités différentes, ou être le MÊME objet Dielectric
        (bords de Plateau d'une mousse : un seul volume d'eau). Sans priorité nulle part : milieu
        extérieur = air, code d'avant."""
        self.ior = as_spectrum(ior)
        n = self.ior.bake()
        if n.min() < 1.0:
            raise ValueError("indice de réfraction ≥ 1 requis (milieu extérieur : air)")
        self.alpha = _check_roughness(roughness)
        self.absorption = None if absorption is None else as_spectrum(absorption, kind="illuminant")
        if self.absorption is not None and self.absorption.bake().min() < 0:
            raise ValueError("σa ≥ 0 requis")
        if medium is not None and not isinstance(medium, Medium):
            raise TypeError("medium doit être un Medium")
        if medium is not None and absorption is not None:
            raise ValueError("absorption OU medium (le milieu porte son propre σa)")
        self.medium = medium
        self.coating = _check_coating(coating)
        if self.coating is not None and self.alpha > 0.0:
            raise ValueError("couche mince sur un diélectrique rugueux : hors périmètre (tirage GGX R/T inchangé)")
        if priority is not None:
            priority = int(priority)
            if not 1 <= priority <= PRIORITY_MAX:
                raise ValueError(f"priorité dans [1, {PRIORITY_MAX}]")
            if self.coating is not None:
                raise ValueError("couche mince sur un volume imbriqué : hors périmètre (Airy suppose l'air d'un côté)")
        self.priority = priority
        # Dispersif : les 4 λ ne suivent plus la même direction à la réfraction (héros seul)
        self.dispersive = bool(np.ptp(n) > 1e-7 * n.mean())

    def spectra(self):
        d = {"ior": self.ior}
        if self.absorption is not None:
            d["absorption"] = self.absorption
        if self.medium is not None:
            d["albedo"] = self.medium.sigma_s
            d["emission"] = self.medium.sigma_a
        return d

    def flags(self):
        return (FLAG_DISPERSIVE if self.dispersive else 0) | (FLAG_MEDIUM if self.medium is not None else 0)

    def raw_fields(self):
        if self.medium is None:
            return {}
        return {"k": np.array([self.medium.g], np.float32).view(np.uint32)[0]}


class Light(Material):
    kind = LIGHT

    def __init__(self, emission=1.0):
        self.emission = as_spectrum(emission, kind="illuminant")
        if self.emission.bake().min() < 0:
            raise ValueError("émission ≥ 0 requise")

    def spectra(self):
        return {"emission": self.emission}

    def aov_albedo(self):
        """Émission : sa couleur, normalisée en RVB par denoise.py (maximum 1)."""
        return self.emission.bake()


class Conductor(Material):
    """Métal : Conductor("Au") ou Conductor(n=…, k=…) (spectres ou constantes), rugosité GGX."""
    kind = CONDUCTOR

    def __init__(self, metal: str | None = None, *, n=None, k=None, roughness: float = 0.0,
                 coating: "ThinFilm | None" = None):
        if metal is not None:
            if n is not None or k is not None:
                raise ValueError("donner un métal OU (n, k)")
            n, k = metal_nk(metal)
        if n is None or k is None:
            raise ValueError("n et k requis")
        self.metal = metal
        self.n = as_spectrum(n, kind="illuminant")
        self.k = as_spectrum(k, kind="illuminant")
        if self.n.bake().min() <= 0 or self.k.bake().min() < 0:
            raise ValueError("n > 0 et k ≥ 0 requis")
        self.alpha = _check_roughness(roughness)
        self.coating = _check_coating(coating)

    def spectra(self):
        return {"ior": self.n, "k": self.k}

    def aov_albedo(self):
        """Réflectance à incidence normale : Fresnel ((n−1)² + k²) / ((n+1)² + k²), ou Airy
        à l'épaisseur d0 si le métal porte une couche mince."""
        n, k = self.n.bake(), self.k.bake()
        if self.coating is not None:
            from .spectral import LAMBDA_GRID
            return film_reflectance(1.0, self.coating.ior.bake(), n - 1j * k, self.coating.d0, LAMBDA_GRID, 1.0)
        return ((n - 1) ** 2 + k ** 2) / ((n + 1) ** 2 + k ** 2)


class Polarizer(Material):
    """Polariseur linéaire idéal (feuille mince, deux faces) : axe de transmission `axis`
    (monde, à donner dans le plan de la feuille). Feuille inclinée sur le rayon d : l'axe
    d'absorption n × axis éteint sa composante du champ, le champ transmis est ⊥ à cet axe
    et à d (modèle de Korger et al. 2013, celui de bsdfs/polarizer.cpp de Mitsuba 3).
    Traversée sans déviation (sommet spéculaire) ; arrête les rayons d'ombre comme tout objet."""
    kind = POLARIZER

    def __init__(self, axis=(1.0, 0.0, 0.0)):
        a = np.asarray(axis, dtype=float)
        if a.shape != (3,) or not np.linalg.norm(a) > 0:
            raise ValueError("axe (3,) non nul requis")
        self.axis = a / np.linalg.norm(a)

    def aov_albedo(self):
        return 0.5                                       # transmittance en lumière naturelle

    def raw_fields(self):
        bits = self.axis.astype(np.float32).view(np.uint32)
        return {"albedo": bits[0], "ior": bits[1], "absorption": bits[2]}


# ---------------------------------------------------------------------------------------
# Couches minces (itération 3, étape 3)
# ---------------------------------------------------------------------------------------
def film_reflectance(n0, n1, n2, d, lam, cos0):
    """Réflectance non polarisée d'Airy (numpy, complexes en n − ik) ; même formule que
    shaders/optics.slang::film_reflection (sert à l'albédo du débruiteur et au G-buffer)."""
    n0, n1, n2, d, lam, cos0 = np.broadcast_arrays(*(np.asarray(v) for v in (n0, n1, n2, d, lam, cos0)))
    s2 = (n0 * n0 * np.maximum(0.0, 1.0 - cos0 * cos0)).astype(complex)

    def nc(n):
        w = np.sqrt(np.asarray(n, complex) ** 2 - s2)
        return np.where(w.imag > 0, -w, w)

    a0, a1, a2 = (n0 * cos0).astype(complex), nc(n1), nc(n2)
    b0, b1, b2 = a0 / np.asarray(n0, complex) ** 2, a1 / np.asarray(n1, complex) ** 2, a2 / np.asarray(n2, complex) ** 2
    ph2 = np.exp(-2j * 2 * np.pi * d * a1 / lam)
    R = 0.0
    for x0, x1, x2 in ((a0, a1, a2), (b0, b1, b2)):
        r01, r12 = (x0 - x1) / (x0 + x1), (x1 - x2) / (x1 + x2)
        R = R + 0.5 * np.abs((r01 + r12 * ph2) / (1 + r01 * r12 * ph2)) ** 2
    return R


def _lattice_hash(ix, iy, iz):
    """shaders/materials.slang::film_lattice : hash2 (common.slang) de (ix, iy) puis de iz,
    en entiers 32 bits ; valeur dans [−1, 1)."""
    M = np.uint64(0xFFFFFFFF)

    def pcg(s):
        s = (s * np.uint64(747796405) + np.uint64(2891336453)) & M
        w = (((s >> ((s >> np.uint64(28)) + np.uint64(4))) ^ s) * np.uint64(277803737)) & M
        return s, ((w >> np.uint64(22)) ^ w) & M

    def hash2(a, b):
        s = (a * np.uint64(1664525) + b * np.uint64(1013904223) + np.uint64(0x9E3779B9)) & M
        s, _ = pcg(s)
        _, out = pcg(s)
        return out

    u = lambda i: (np.asarray(i, np.int64).astype(np.uint64)) & M
    h = hash2(hash2(u(ix), u(iy)), u(iz))
    return (h >> np.uint64(8)).astype(np.float64) * (2.0 / 16777216.0) - 1.0


def _value_noise(x):
    """Bruit de valeur 3D (réseau entier, interpolation trilinéaire en t²(3 − 2t)) ; x (..., 3)."""
    x = np.asarray(x, np.float64)
    i = np.floor(x)
    t = x - i
    t = t * t * (3.0 - 2.0 * t)
    i = i.astype(np.int64)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((t[..., 0] if dx else 1 - t[..., 0]) * (t[..., 1] if dy else 1 - t[..., 1])
                     * (t[..., 2] if dz else 1 - t[..., 2]))
                out = out + w * _lattice_hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz)
    return out


def film_fbm(x):
    """3 octaves de bruit de valeur, dans [−1, 1] (shaders/materials.slang::film_fbm)."""
    x = np.asarray(x, np.float64)
    return (_value_noise(x) + 0.5 * _value_noise(2.0 * x) + 0.25 * _value_noise(4.0 * x)) / 1.75


class ThinFilm:
    """Couche mince transparente d'indice n1(λ) ≥ 1. Épaisseur au point p de normale
    SORTANTE n (nm) :
        d = max(0, (d0 + slope · (n · axis)) · (1 + swirl · fbm(swirl_freq · p)))
    slope : drainage (bulle plus mince en haut si slope < 0 et axis vers le haut) ; swirl
    (dans [0, 1[) : tourbillons, bruit de valeur à 3 octaves en position MONDE (unités⁻¹ de la
    scène pour swirl_freq). Pas de longueur de cohérence : l'intégrale sur λ efface d'elle-même
    les franges des films épais en lumière large bande (README).

    gradient="position" (scène « boîte », films d'une mousse) : le drainage suit la HAUTEUR,
        d = max(0, (d0 + slope · ((p − origin) · axis)) · (1 + swirl · fbm(swirl_freq · p))),
    slope en nm par unité de longueur de la scène (négatif : plus mince en haut). Rangé dans
    FilmData sans changer sa taille : origine repliée dans d0, fréquence de signe négatif."""

    def __init__(self, ior=1.33, thickness_nm: float = 400.0, slope_nm: float = 0.0, axis=(0.0, 1.0, 0.0),
                 swirl: float = 0.0, swirl_freq: float = 1.0, gradient: str = "normal", origin=(0.0, 0.0, 0.0)):
        if gradient not in ("normal", "position"):
            raise ValueError("gradient : \"normal\" ou \"position\"")
        self.gradient = gradient
        self.origin = np.asarray(origin, dtype=float)
        if self.origin.shape != (3,):
            raise ValueError("origin (3,) requise")
        self.ior = as_spectrum(ior)
        if self.ior.bake().min() < 1.0:
            raise ValueError("indice du film ≥ 1 requis")
        self.d0 = float(thickness_nm)
        self.slope = float(slope_nm)
        if not self.d0 >= 0.0:
            raise ValueError("épaisseur ≥ 0 requise")
        a = np.asarray(axis, dtype=float)
        if a.shape != (3,) or not np.linalg.norm(a) > 0:
            raise ValueError("axe (3,) non nul requis")
        self.axis = a / np.linalg.norm(a)
        self.swirl = float(swirl)
        if not 0.0 <= self.swirl < 1.0:
            raise ValueError("swirl dans [0, 1[")
        self.swirl_freq = float(swirl_freq)
        if self.swirl > 0 and not self.swirl_freq > 0:
            raise ValueError("swirl_freq > 0 requise")

    @classmethod
    def quarter_wave(cls, ior=1.38, wavelength_nm: float = 550.0, **kw) -> "ThinFilm":
        """Antireflet quart d'onde à incidence normale (indice constant pris à λ)."""
        n = float(np.interp(wavelength_nm, *_grid_and(as_spectrum(ior))))
        return cls(ior, wavelength_nm / (4.0 * n), **kw)

    def thickness_at(self, p, n_out) -> np.ndarray:
        p = np.asarray(p, np.float64)
        n_out = np.asarray(n_out, np.float64)
        if self.gradient == "position":
            d = self.d0 + self.slope * ((p - self.origin) @ self.axis)
        else:
            d = self.d0 + self.slope * (n_out @ self.axis)
        if self.swirl > 0.0:
            d = d * (1.0 + self.swirl * film_fbm(self.swirl_freq * p))
        return np.maximum(d, 0.0)

    def record(self) -> np.ndarray:
        r = np.zeros((), FILM_DTYPE)
        d0, freq = self.d0, self.swirl_freq
        if self.gradient == "position":
            d0 = self.d0 - self.slope * float(self.origin @ self.axis)
            freq = np.copysign(abs(freq), -1.0)                 # bit de signe = drainage selon p
        r["d0"], r["slope"], r["swirl"], r["axis"], r["freq"] = d0, self.slope, self.swirl, self.axis, freq
        return r


def _grid_and(s: Spectrum):
    from .spectral import LAMBDA_GRID
    return LAMBDA_GRID, s.bake()


def _check_coating(c):
    if c is not None and not isinstance(c, ThinFilm):
        raise TypeError("coating doit être un ThinFilm")
    return c


class ThinSheet(Material):
    """Film libre dans l'air (bulle de savon) : les deux faces voient l'air ; réflexion
    d'Airy, ou traversée SANS déviation (transmission 1 − R). Sommet spéculaire."""
    kind = THIN_SHEET

    def __init__(self, film: ThinFilm):
        if not isinstance(film, ThinFilm):
            raise TypeError("ThinSheet(film) : film doit être un ThinFilm")
        self.coating = film
