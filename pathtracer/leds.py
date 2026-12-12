"""LED RVB : spectres modélisés à partir de fiches techniques (phase 4, scène « lithophanie »).

Sources (lues le 2026-12-08) :
- WS2812B, Worldsemi, « LED Characteristics » à 12 mA (copie DigiKey,
  https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/8880/WS2812B.pdf, PDF créé le
  2019-06-04) : longueur d'onde dominante λd (min / typ / max) rouge 620 / 621 / 630 nm,
  vert 515 / 520 / 525 nm, bleu 465 / 471 / 475 nm ; intensité lumineuse IV rouge
  300 / 310 / 500 mcd, vert 600 / 780 / 1000 mcd, bleu 200 / 215 / 300 mcd. La fiche ne donne
  ni largeur spectrale ni courbe chiffrée.
- Largeurs : Würth Elektronik WL-SFTW 150141M173100 (LED RVB, puces AlInGaP + InGaN comme la
  WS2812B ; https://www.we-online.com/components/products/datasheet/150141M173100.pdf, révision
  du 2021-12-10), « Spectral Bandwidth Δλ » à 20 mA : bleu 20 nm, vert 35 nm, rouge 15 nm
  (valeurs typiques ; prises ici comme largeurs à mi-hauteur).
- Forme de raie : Y. Ohno, « Spectral design considerations for white LED color rendering »,
  Optical Engineering 44(11), 111302 (2005), éq. (5) :
      S(λ) = [g(λ) + 2 g⁵(λ)] / 3,   g(λ) = exp(−((λ − λ0)/Δλ0.5)²),
  λ0 : longueur d'onde de crête, Δλ0.5 : « half spectral width ». La largeur à mi-hauteur de
  ce modèle vaut 0,918 Δλ0.5 (calculée ici, FWHM_PER_HALF_WIDTH).
- Longueur d'onde dominante : longueur d'onde de la lumière monochromatique qui, mélangée à un
  stimulus achromatique spécifié, égale la couleur dans le diagramme xy de la CIE 1931 (CIE
  e-ILV 17-23-062) ; achromatique pris = illuminant E (x = y = 1/3), la référence la plus
  courante pour les LED (Luminus Devices, note « dominant wavelength »). Calcul avec les
  fonctions colorimétriques du moteur (lobes de Wyman 2013).
Le pic λ0 de chaque puce est ajusté pour que la longueur d'onde dominante du modèle égale la
valeur typique de la fiche. Toutes les valeurs sont TYPIQUES (dispersion de fabrication de ±5 nm
sur λd et de ±40 % sur IV d'après les bornes de la fiche).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from .spectral import LAMBDA_GRID, Spectrum, cie_xyz_bar

#: (g + 2 g⁵)/3 = 1/2 → g ; largeur à mi-hauteur = 2 √(−ln g) · Δλ0.5
def _fwhm_factor() -> float:
    lo, hi = 0.5, 1.0
    for _ in range(100):
        g = 0.5 * (lo + hi)
        if (g + 2 * g ** 5) / 3 < 0.5:
            lo = g
        else:
            hi = g
    return 2.0 * math.sqrt(-math.log(0.5 * (lo + hi)))


FWHM_PER_HALF_WIDTH = _fwhm_factor()
WHITE_E_XY = (1.0 / 3.0, 1.0 / 3.0)


class OhnoLED(Spectrum):
    """Raie d'une LED monochrome, modèle d'Ohno (2005, éq. 5), crête de hauteur `peak`."""

    def __init__(self, peak_nm: float, half_width_nm: float, peak: float = 1.0):
        self.l0, self.w, self.peak = float(peak_nm), float(half_width_nm), float(peak)

    @classmethod
    def from_fwhm(cls, peak_nm: float, fwhm_nm: float, peak: float = 1.0) -> "OhnoLED":
        return cls(peak_nm, fwhm_nm / FWHM_PER_HALF_WIDTH, peak)

    def evaluate(self, lam_nm):
        g = np.exp(-(((np.asarray(lam_nm, dtype=float) - self.l0) / self.w) ** 2))
        return self.peak * (g + 2.0 * g ** 5) / 3.0

    def __repr__(self):
        return f"OhnoLED({self.l0:.2f} nm, Δλ0.5 {self.w:.2f} nm)"


def chromaticity(spectrum_values: np.ndarray) -> tuple[float, float]:
    """(x, y) CIE 1931 d'un spectre donné sur LAMBDA_GRID."""
    xyz = np.trapezoid(spectrum_values[:, None] * cie_xyz_bar(LAMBDA_GRID), LAMBDA_GRID, axis=0)
    s = xyz.sum()
    return float(xyz[0] / s), float(xyz[1] / s)


def dominant_wavelength(spectrum: Spectrum) -> float:
    """Longueur d'onde dominante (nm) par rapport à l'illuminant E : point du lieu spectral
    (380–780 nm, pas 0,1 nm) dans la direction du point de couleur vu depuis E."""
    x, y = chromaticity(spectrum.bake())
    e = np.array(WHITE_E_XY)
    u = np.array([x, y]) - e
    cmf = cie_xyz_bar(LAMBDA_GRID)
    p = cmf[:, :2] / cmf.sum(axis=1, keepdims=True)              # lieu spectral (x, y)
    a, b = p[:-1], p[1:]
    seg = b - a
    # E + t u = a + s (b − a) : intersection de la demi-droite et de chaque segment du lieu
    den = u[0] * (-seg[:, 1]) - u[1] * (-seg[:, 0])
    rhs = a - e
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (rhs[:, 0] * (-seg[:, 1]) - rhs[:, 1] * (-seg[:, 0])) / den
        s = (u[0] * rhs[:, 1] - u[1] * rhs[:, 0]) / den
    ok = np.isfinite(t) & (t > 0) & (s >= 0) & (s <= 1)
    if not ok.any():
        raise ValueError("couleur pourpre : pas de longueur d'onde dominante (complémentaire)")
    i = int(np.flatnonzero(ok)[np.argmin(t[ok])])
    return float(LAMBDA_GRID[i] + s[i] * (LAMBDA_GRID[i + 1] - LAMBDA_GRID[i]))


def fit_peak(dominant_nm: float, fwhm_nm: float) -> float:
    """Crête λ0 du modèle d'Ohno de largeur `fwhm_nm` dont la longueur d'onde dominante vaut
    `dominant_nm` (dichotomie, à 1e-4 nm)."""
    lo, hi = dominant_nm - 40.0, dominant_nm + 40.0
    f = lambda l0: dominant_wavelength(OhnoLED.from_fwhm(l0, fwhm_nm)) - dominant_nm
    if f(lo) * f(hi) > 0:
        raise ValueError("pas de crête dans ±40 nm")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-4:
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class Chip:
    name: str
    dominant_nm: float          # fiche WS2812B (typique)
    fwhm_nm: float              # fiche Würth WL-SFTW (typique)
    intensity_mcd: float        # fiche WS2812B (typique, 12 mA)


WS2812B = (Chip("rouge", 621.0, 15.0, 310.0), Chip("vert", 520.0, 35.0, 780.0),
           Chip("bleu", 471.0, 20.0, 215.0))


def luminous_integral(spectrum: Spectrum) -> float:
    """∫ S(λ) ȳ(λ) dλ (nm) sur la grille du moteur."""
    return float(np.trapezoid(spectrum.bake() * cie_xyz_bar(LAMBDA_GRID)[:, 1], LAMBDA_GRID))


@functools.lru_cache(maxsize=None)
def _chip_shape(chip: Chip) -> OhnoLED:
    """Raie de crête 1 ajustée sur la fiche (mise en cache : la dichotomie coûte ~0,1 s)."""
    return OhnoLED.from_fwhm(fit_peak(chip.dominant_nm, chip.fwhm_nm), chip.fwhm_nm)


def luminance_y(spectrum: Spectrum) -> float:
    """Luminance Y au sens du moteur (spectre plat de valeur 1 → Y = 1)."""
    return luminous_integral(spectrum) / _Y_FLAT


def chip_spectra(chips=WS2812B, drive=(1.0, 1.0, 1.0), radiance_scale: float = 1.0) -> list[OhnoLED]:
    """Spectres de radiance des puces (même aire émissive, émission lambertienne) : la radiance
    est ∝ à l'intensité. Intensité lumineuse IV = 683 ∫ Ie(λ) ȳ dλ, donc à IV fixée la radiance
    spectrale est IV · S(λ) / ∫ S ȳ dλ. `drive` : commande de chaque puce (0..1, linéaire en
    puissance) ; `radiance_scale` : facteur commun (unités relatives : une puce de 1000 mcd à
    pleine commande a la luminance Y = radiance_scale, Y valant 1 pour un spectre plat de 1)."""
    out = []
    for c, d in zip(chips, drive):
        shape = _chip_shape(c)
        k = radiance_scale * d * c.intensity_mcd / 1000.0 / luminous_integral(shape) * _Y_FLAT
        out.append(OhnoLED(shape.l0, shape.w, k))
    return out


#: ∫ ȳ dλ d'un spectre plat de valeur 1 : avec ce facteur, une puce de 1000 mcd a la même
#: luminance Y (au sens du moteur : spectre plat 1 → Y = 1) qu'un spectre plat de valeur 1
_Y_FLAT = float(np.trapezoid(cie_xyz_bar(LAMBDA_GRID)[:, 1], LAMBDA_GRID))
