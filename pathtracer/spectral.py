"""
Spectres, indices de réfraction et colorimétrie (repris de l'ancien moteur,
backup/projet_2026-12-07/pathtracer/spectral.py).

Le moteur est spectral : chaque chemin transporte 4 longueurs d'onde tirées sur le
spectre CONTINU [380, 780] nm. Toute grandeur dépendant de λ (albédo, émission,
indice n(λ), absorption σa(λ)) est décrite par un `Spectrum`, puis « cuite » sur une
grille de 4001 valeurs (pas de 0,1 nm) que le noyau lit par interpolation linéaire
(`spec_eval` de shaders/spectrum.slang).

Colorimétrie : fonctions CIE 1931 de Wyman, Sloan, Shirley (JCGT 2013, table 1),
MÊME formule analytique dans le noyau ; XYZ → sRGB linéaire (D65) balancé pour qu'un
spectre plat (illuminant E) donne (1, 1, 1).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Grille spectrale (mêmes valeurs dans shaders/spectrum.slang)
# ---------------------------------------------------------------------------
LAMBDA_MIN = 380.0
LAMBDA_MAX = 780.0
LAMBDA_RANGE = LAMBDA_MAX - LAMBDA_MIN
N_LAMBDA = 4001                                   # pas de 0,1 nm
LAMBDA_GRID = np.linspace(LAMBDA_MIN, LAMBDA_MAX, N_LAMBDA)

# CIE 1931 — Wyman, Sloan, Shirley 2013, table 1 : (α, β, γ, δ)
#   S(λ) = Σ α exp(−½ ((λ − β) (γ si λ < β sinon δ))²)
CIE_LOBES = {
    "x": ((0.362, 442.0, 0.0624, 0.0374), (1.056, 599.8, 0.0264, 0.0323), (-0.065, 501.1, 0.0490, 0.0382)),
    "y": ((0.821, 568.8, 0.0213, 0.0247), (0.286, 530.9, 0.0613, 0.0322)),
    "z": ((1.217, 437.0, 0.0845, 0.0278), (0.681, 459.0, 0.0385, 0.0725)),
}


def _lobes(lam, lobes):
    lam = np.asarray(lam, dtype=float)
    out = np.zeros_like(lam)
    for a, b, g, d in lobes:
        t = (lam - b) * np.where(lam < b, g, d)
        out += a * np.exp(-0.5 * t * t)
    return out


def cie_xyz_bar(lam_nm) -> np.ndarray:
    """Fonctions colorimétriques (x̄, ȳ, z̄) ; tableau (..., 3)."""
    lam = np.asarray(lam_nm, dtype=float)
    return np.stack([_lobes(lam, CIE_LOBES[c]) for c in "xyz"], axis=-1)


CMF_GRID = cie_xyz_bar(LAMBDA_GRID)
Y_INTEGRAL = float(np.trapezoid(CMF_GRID[:, 1], LAMBDA_GRID))
#: Facteur appliqué aux fonctions colorimétriques dans le noyau : une λ ~ U[380, 780]
#: contribue L(λ) x̄(λ) · CMF_SCALE (estimateur de ∫ L x̄ dλ / ∫ ȳ dλ) ; avec 4 λ par
#: chemin, moyenne des 4 contributions. Un spectre plat de valeur 1 donne Y = 1.
CMF_SCALE = LAMBDA_RANGE / Y_INTEGRAL

XYZ_TO_LINEAR_SRGB = np.array([
    [3.2406, -1.5372, -0.4986],
    [-0.9689, 1.8758, 0.0415],
    [0.0557, -0.2040, 1.0570],
])


def spectrum_to_xyz(values_on_grid) -> np.ndarray:
    """XYZ (normalisé : spectre plat de valeur 1 → Y = 1) d'un spectre donné sur LAMBDA_GRID."""
    v = np.asarray(values_on_grid, dtype=float)
    return np.trapezoid(v[:, None] * CMF_GRID, LAMBDA_GRID, axis=0) / Y_INTEGRAL


XYZ_WHITE_E = spectrum_to_xyz(np.ones(N_LAMBDA))
WHITE_BALANCE = 1.0 / (XYZ_TO_LINEAR_SRGB @ XYZ_WHITE_E)
#: Matrice XYZ → sRGB linéaire balancée sur l'illuminant E
XYZ_TO_SRGB_BALANCED = XYZ_TO_LINEAR_SRGB * WHITE_BALANCE[:, None]


def xyz_to_linear_srgb(xyz) -> np.ndarray:
    """XYZ (..., 3) → sRGB linéaire (..., 3), balancé sur l'illuminant E."""
    return np.asarray(xyz) @ XYZ_TO_SRGB_BALANCED.T


def linear_to_srgb(c) -> np.ndarray:
    """Courbe de transfert sRGB (entrée bornée à [0, 1])."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


# ---------------------------------------------------------------------------
# Spectres
# ---------------------------------------------------------------------------
class Spectrum(ABC):
    """Fonction de la longueur d'onde (nm)."""

    @abstractmethod
    def evaluate(self, lam_nm: np.ndarray) -> np.ndarray:
        ...

    def bake(self) -> np.ndarray:
        """Valeurs sur LAMBDA_GRID (N_LAMBDA,), float64."""
        v = np.asarray(self.evaluate(LAMBDA_GRID), dtype=float)
        if v.shape == ():
            v = np.full(N_LAMBDA, float(v))
        return np.ascontiguousarray(v)

    def __call__(self, lam_nm):
        return self.evaluate(np.asarray(lam_nm, dtype=float))

    def __mul__(self, k: float) -> "Spectrum":
        return Scaled(self, float(k))

    __rmul__ = __mul__


class Constant(Spectrum):
    """Spectre plat."""

    def __init__(self, value: float):
        self.value = float(value)

    def evaluate(self, lam_nm):
        return np.full(np.shape(lam_nm), self.value)

    def __repr__(self):
        return f"Constant({self.value})"


class Scaled(Spectrum):
    def __init__(self, base: Spectrum, factor: float):
        self.base, self.factor = base, factor

    def evaluate(self, lam_nm):
        return self.factor * self.base.evaluate(lam_nm)

    def __repr__(self):
        return f"{self.factor} * {self.base!r}"


class Tabulated(Spectrum):
    """Spectre échantillonné (pas quelconque) ; interpolation linéaire, valeurs extrêmes
    prolongées hors du domaine mesuré."""

    def __init__(self, lam_nm: Sequence[float], values: Sequence[float]):
        lam = np.asarray(lam_nm, dtype=float)
        val = np.asarray(values, dtype=float)
        order = np.argsort(lam)
        self.lam, self.values = lam[order], val[order]

    def evaluate(self, lam_nm):
        return np.interp(lam_nm, self.lam, self.values)


def _logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def rgb_basis(lam_nm) -> np.ndarray:
    """Partition de l'unité lisse (rouge, vert, bleu) : r + v + b = 1 pour tout λ.
    Un RGB (1, 1, 1) donne un spectre plat ; un RGB dans [0, 1] un spectre dans [0, 1]."""
    lam = np.asarray(lam_nm, dtype=float)
    blue = 1.0 - _logistic((lam - 490.0) / 8.0)
    red = _logistic((lam - 585.0) / 8.0)
    green = 1.0 - blue - red
    return np.stack([red, green, blue], axis=-1)


class RGBReflectance(Spectrum):
    """Réflectance (albédo) définie par un triplet RGB dans [0, 1]."""

    def __init__(self, rgb: Iterable[float]):
        self.rgb = np.asarray(list(rgb), dtype=float)
        if self.rgb.shape != (3,):
            raise ValueError("rgb doit contenir 3 valeurs")
        if np.any(self.rgb < 0) or np.any(self.rgb > 1):
            raise ValueError("une réflectance RGB doit être dans [0, 1]")

    def evaluate(self, lam_nm):
        return rgb_basis(lam_nm) @ self.rgb

    def __repr__(self):
        return f"RGBReflectance({tuple(self.rgb)})"


class RGBIlluminant(Spectrum):
    """Émission définie par un RGB positif (non borné) et une intensité."""

    def __init__(self, rgb: Iterable[float], intensity: float = 1.0):
        self.rgb = np.asarray(list(rgb), dtype=float)
        if self.rgb.shape != (3,) or np.any(self.rgb < 0):
            raise ValueError("rgb doit contenir 3 valeurs positives")
        self.intensity = float(intensity)

    def evaluate(self, lam_nm):
        return self.intensity * (rgb_basis(lam_nm) @ self.rgb)


class Blackbody(Spectrum):
    """Corps noir de Planck à T (K), normalisé pour que sa luminance Y vaille `luminance`."""

    H, C, KB = 6.62607015e-34, 2.99792458e8, 1.380649e-23

    def __init__(self, temperature_k: float, luminance: float = 1.0):
        self.T = float(temperature_k)
        self.luminance = float(luminance)
        self._norm = self.luminance / spectrum_to_xyz(self._planck(LAMBDA_GRID))[1]

    def _planck(self, lam_nm):
        lam = np.asarray(lam_nm, dtype=float) * 1e-9
        return (2 * self.H * self.C ** 2 / lam ** 5) / np.expm1(self.H * self.C / (lam * self.KB * self.T))

    def evaluate(self, lam_nm):
        return self._norm * self._planck(lam_nm)

    def __repr__(self):
        return f"Blackbody({self.T} K, Y={self.luminance})"


class D65(Tabulated):
    """Illuminant CIE D65 (table de la CIE au pas de 5 nm, data/cie_d65.txt, source en
    en-tête), interpolé linéairement, normalisé pour que sa luminance Y vaille `luminance`."""

    def __init__(self, luminance: float = 1.0):
        from pathlib import Path
        t = np.loadtxt(Path(__file__).with_name("data") / "cie_d65.txt")
        super().__init__(t[:, 0], t[:, 1])
        self.luminance = float(luminance)
        self.values = self.values * (self.luminance / spectrum_to_xyz(super().evaluate(LAMBDA_GRID))[1])

    def __repr__(self):
        return f"D65(Y={self.luminance})"


class GaussianLine(Spectrum):
    """Raie d'émission gaussienne : peak · exp(−½ ((λ − μ)/σ)²)."""

    def __init__(self, center_nm: float, sigma_nm: float, peak: float = 1.0):
        self.mu, self.sigma, self.peak = float(center_nm), float(sigma_nm), float(peak)

    def evaluate(self, lam_nm):
        return self.peak * np.exp(-0.5 * ((np.asarray(lam_nm, dtype=float) - self.mu) / self.sigma) ** 2)


# ---------------------------------------------------------------------------
# Indices de réfraction
# ---------------------------------------------------------------------------
class Sellmeier(Spectrum):
    """n²(λ) = 1 + Σ Bi λ² / (λ² − Ci), λ en µm (convention Schott)."""

    def __init__(self, B: Sequence[float], C: Sequence[float], name: str = ""):
        self.B = np.asarray(B, dtype=float)
        self.C = np.asarray(C, dtype=float)
        self.name = name

    def evaluate(self, lam_nm):
        l2 = (np.asarray(lam_nm, dtype=float) * 1e-3) ** 2
        n2 = 1.0 + sum(b * l2 / (l2 - c) for b, c in zip(self.B, self.C))
        return np.sqrt(n2)

    def __repr__(self):
        return f"Sellmeier({self.name or 'custom'})"


class Cauchy(Spectrum):
    """n(λ) = A + B / λ² + C / λ⁴ (λ en µm ; C = 0 par défaut)."""

    def __init__(self, A: float, B: float, C: float = 0.0):
        self.A, self.B, self.C = float(A), float(B), float(C)

    def evaluate(self, lam_nm):
        lam_um = np.asarray(lam_nm, dtype=float) * 1e-3
        return self.A + self.B / lam_um ** 2 + self.C / lam_um ** 4


#: Coefficients de Sellmeier (B1..B3, C1..C3 en µm²) du catalogue Zemax SCHOTT 2017-01-20b,
#: repris par refractiveindex.info (recopiés de l'ancien moteur) ; nd, Vd de contrôle.
GLASSES = {
    "N-BK7": Sellmeier((1.03961212, 0.231792344, 1.01046945),
                       (0.00600069867, 0.0200179144, 103.560653), "N-BK7"),
    "N-SF11": Sellmeier((1.73759695, 0.313747346, 1.89878101),
                        (0.013188707, 0.0623068142, 155.23629), "N-SF11"),
    "N-SK16": Sellmeier((1.34317774, 0.241144399, 0.994317969),
                        (0.00704687339, 0.0229005, 92.7508526), "N-SK16"),
    "F2": Sellmeier((1.34533359, 0.209073176, 0.937357162),
                    (0.00997743871, 0.0470450767, 111.886764), "F2"),
    "N-LASF9": Sellmeier((2.00029547, 0.298926886, 1.80691843),
                         (0.0121426017, 0.0538736236, 156.530829), "N-LASF9"),
}
GLASS_CATALOG_ND_VD = {
    "N-BK7": (1.5168, 64.17), "N-SF11": (1.78472, 25.68), "N-SK16": (1.62041, 60.32),
    "F2": (1.62004, 36.37), "N-LASF9": (1.85025, 32.17),
}
#: Raies de Fraunhofer (nm) pour nd et le nombre d'Abbe Vd = (nd − 1)/(nF − nC)
LINE_D, LINE_F, LINE_C = 587.5618, 486.1327, 656.2725


def abbe_number(index: Spectrum) -> float:
    nd, nf, nc = (float(index(l)) for l in (LINE_D, LINE_F, LINE_C))
    return (nd - 1.0) / (nf - nc)


def as_spectrum(value, *, kind: str = "reflectance") -> Spectrum:
    """float → Constant ; triplet → RGB (réflectance ou illuminant) ; Spectrum inchangé."""
    if isinstance(value, Spectrum):
        return value
    if np.isscalar(value):
        return Constant(float(value))
    if kind == "reflectance":
        return RGBReflectance(value)
    return RGBIlluminant(value)
