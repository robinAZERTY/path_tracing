"""Colorimétrie, spectres, indices de réfraction ; lecture des tables par le noyau."""
import numpy as np
import pytest

from pathtracer.spectral import (GLASS_CATALOG_ND_VD, GLASSES, LAMBDA_GRID, LINE_D, Blackbody,
                                 RGBReflectance, abbe_number, cie_xyz_bar, rgb_basis,
                                 spectrum_to_xyz, xyz_to_linear_srgb)


def test_cie_y_peak_near_555nm():
    assert cie_xyz_bar(555.0)[1] == pytest.approx(1.0, abs=0.01)


def test_flat_spectrum_is_white_with_unit_luminance():
    xyz = spectrum_to_xyz(np.ones_like(LAMBDA_GRID))
    assert xyz[1] == pytest.approx(1.0, rel=1e-12)
    assert xyz_to_linear_srgb(xyz) == pytest.approx([1.0, 1.0, 1.0], abs=1e-9)


def test_rgb_basis_is_partition_of_unity_and_bounded():
    b = rgb_basis(LAMBDA_GRID)
    assert np.allclose(b.sum(axis=1), 1.0)
    assert b.min() >= 0.0 and b.max() <= 1.0
    spec = RGBReflectance((0.2, 0.7, 0.4)).bake()
    assert 0.2 - 1e-9 <= spec.min() and spec.max() <= 0.7 + 1e-9


def test_blackbody_luminance_normalisation_and_warm_colour():
    xyz = spectrum_to_xyz(Blackbody(3000, luminance=2.0).bake())
    assert xyz[1] == pytest.approx(2.0, rel=1e-9)
    r, g, b = xyz_to_linear_srgb(xyz)
    assert r > g > b


@pytest.mark.parametrize("name", sorted(GLASS_CATALOG_ND_VD))
def test_sellmeier_matches_schott_nd_vd(name):
    """nd (raie d, 587,56 nm) et Vd publiés (catalogue Schott), ±2·10⁻⁵ et ±0,05."""
    nd, vd = GLASS_CATALOG_ND_VD[name]
    assert GLASSES[name](LINE_D) == pytest.approx(nd, abs=2e-5)
    assert abbe_number(GLASSES[name]) == pytest.approx(vd, abs=0.05)


def test_dispersion_is_normal():
    n = GLASSES["N-SF11"]
    assert n(450.0) > n(550.0) > n(650.0)


def test_kernel_table_lookup_matches_exact_spectra(device, kmod):
    """spec_eval du noyau = spectre exact à la précision de stockage : spectres lisses à 1 nm
    (erreur ≤ 5·10⁻⁴ du maximum), raie de 0,3 nm gardée à 0,1 nm (même interpolation que numpy)."""
    from pathtracer.renderer import _buffer
    from pathtracer.scene import pack_spectra
    from pathtracer.spectral import GaussianLine
    spectra = [GLASSES["N-SF11"], Blackbody(4000), RGBReflectance((0.9, 0.1, 0.4)), GaussianLine(589.3, 0.3, 5.0)]
    from pathtracer.scene import SPEC_FINE
    values, handles = pack_spectra([np.zeros_like(LAMBDA_GRID)] + [s.bake() for s in spectra])
    assert handles[0] == 0 and [bool(h & SPEC_FINE) for h in handles[1:]] == [False, False, False, True]
    bv = _buffer(device, values, "v")
    rng = np.random.default_rng(0)
    lam = rng.uniform(380.0, 780.0, (5000, 4)).astype(np.float32)
    lam[0] = [380.0, 780.0, 380.05, 779.99]
    lam[1:200] = rng.uniform(588.0, 590.5, (199, 4))                   # autour de la raie
    for sid, s in enumerate(spectra, start=1):
        got = kmod.t_spec(bv, int(handles[sid]), lam, _result="numpy")
        if sid == 4:
            ref = np.interp(lam.astype(float), LAMBDA_GRID, s.bake())
            assert np.allclose(got, ref, rtol=5e-4, atol=5e-6)    # float32 : λ à ~6·10⁻⁵ nm, pente raide
        else:
            exact = s(lam.astype(float))
            assert np.abs(got - exact).max() <= 5.2e-4 * np.abs(exact).max()


def test_kernel_cie_matches_python(kmod):
    lam = np.linspace(380.0, 780.0, 801).astype(np.float32)
    got = kmod.t_cie(lam, _result="numpy")
    assert np.allclose(got, cie_xyz_bar(lam.astype(float)), atol=2e-6)


def test_kernel_constants_match_python(kmod):
    from pathtracer import materials as M
    from pathtracer import scene as S
    from pathtracer.spectral import LAMBDA_MIN, LAMBDA_RANGE, N_LAMBDA
    assert tuple(kmod.t_material_kinds(_result="numpy")) == (M.LAMBERT, M.MIRROR, M.DIELECTRIC, M.LIGHT)
    assert tuple(kmod.t_flags(_result="numpy")) == (M.FLAG_DISPERSIVE, S.NO_LIGHT, S.OBJ_SMOOTH, S.OBJ_SPHERES)
    assert tuple(kmod.t_light_types(_result="numpy")) == (S.LIGHT_TRIANGLE, S.LIGHT_SPHERE)
    assert tuple(kmod.t_spec_layout(_result="numpy")) == (S.SPEC_FINE, S.N_COARSE)
    g = kmod.t_grid(_result="numpy")
    assert (g[0], g[1], int(g[2])) == (LAMBDA_MIN, LAMBDA_RANGE, N_LAMBDA)


def test_hero_wavelengths_equidistant_and_weyl_in_integers(kmod):
    """4 λ équidistantes couvrant le spectre ; décalage de Weyl exact même pour n ~ 10⁹
    (défaut de la phase 0 : en float32, λ quantifiées dès n ~ 10⁶)."""
    u = np.linspace(0.0, 0.999, 1000).astype(np.float32)
    lam = kmod.t_hero(u, _result="numpy")
    s = np.sort(lam, axis=1)
    assert np.allclose(np.diff(s, axis=1), 100.0, atol=1e-3)
    assert lam.min() >= 380.0 and lam.max() < 780.0
    n = np.arange(10**9, 10**9 + 4096, dtype=np.uint32)
    off = kmod.t_hero_offset(12345, n, _result="numpy")
    ref = ((12345 + n.astype(np.uint64) * 2654435769) % 2**32 >> 8) / 2**24
    assert np.allclose(off, ref, atol=1e-7)
    hist, _ = np.histogram(off, bins=16, range=(0, 1))
    assert hist.min() >= 4096 / 16 - 3                      # suite à faible discrépance
