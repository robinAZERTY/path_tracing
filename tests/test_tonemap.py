"""Courbes d'affichage des noyaux tonemap : écrêtage + sRGB et AgX (scène « boîte »), contre une
copie numpy écrite d'après le code publié (B. Wrensch, « Minimal AgX Implementation », MIT)."""
import numpy as np
import pytest

from pathtracer import Renderer
from pathtracer.scenes import cornell_box
from pathtracer.spectral import XYZ_TO_SRGB_BALANCED

# matrices GLSL mat3 de l'original (remplies PAR COLONNES) : transposées pour numpy
_col = lambda v: np.array(v, float).reshape(3, 3).T
AGX_INSET = _col([0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                  0.0784335999999992, 0.878468636469772, 0.0784336,
                  0.0792237451477643, 0.0791661274605434, 0.879142973793104])
AGX_OUTSET = _col([1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                   -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                   -0.0990297440797205, -0.0989611768448433, 1.15107367264116])


def agx_ref(rgb):
    lo, hi = -12.47393, 4.026069
    v = rgb @ AGX_INSET.T
    v = (np.clip(np.log2(np.maximum(v, 1e-10)), lo, hi) - lo) / (hi - lo)
    x2 = v * v
    x4 = x2 * x2
    v = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232
    return np.clip(v @ AGX_OUTSET.T, 0.0, 1.0)


def srgb_ref(rgb):
    v = np.clip(rgb, 0.0, 1.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


@pytest.fixture(scope="module")
def rendered():
    s, cam = cornell_box()
    r = Renderer(s, cam, 48, 32, max_depth=4)
    r.render(8)
    return r


@pytest.mark.parametrize("exposure", [1.0, 3.0])
def test_curves_match_numpy(rendered, exposure):
    r = rendered
    lin = r.xyz() @ XYZ_TO_SRGB_BALANCED.T * exposure
    assert lin.max() > 1.5 and lin.min() < 0.05          # la plage couvre l'épaule et le pied
    r.exposure = exposure
    try:
        for curve, ref in (("clip", srgb_ref), ("agx", agx_ref)):
            r.curve = curve
            r.tonemap()
            out = r.output.to_numpy()[..., :3].astype(np.float64)
            np.testing.assert_allclose(out, ref(lin), atol=2e-4, err_msg=curve)
    finally:
        r.exposure, r.curve = 1.0, "clip"


def test_agx_reference_properties():
    """La copie numpy elle-même : neutre sur les gris, croissante, épaule sous 1 (pas d'écrêtage
    brutal), noir ↦ ≈ 0 ; valeur au gris moyen 0,18 publiée nulle part : seulement bornée."""
    g = np.geomspace(1e-4, 64.0, 200)[:, None] * np.ones(3)
    y = agx_ref(g)
    # matrices publiées arrondies : gris neutres à 2·10⁻⁴ près (écart mesuré)
    np.testing.assert_allclose(y[:, 0], y[:, 1], atol=5e-4)
    np.testing.assert_allclose(y[:, 0], y[:, 2], atol=5e-4)
    assert np.all(np.diff(y[:, 0]) >= -1e-9)
    assert y[-1, 0] > 0.95 and agx_ref(np.full((1, 3), 4.0))[0, 0] < 0.99
    assert agx_ref(np.zeros((1, 3)))[0, 0] < 0.01
    assert 0.35 < agx_ref(np.full((1, 3), 0.18))[0, 0] < 0.6


def test_bad_curve_refused():
    s, cam = cornell_box()
    with pytest.raises(ValueError):
        Renderer(s, cam, 8, 8, curve="aces")
