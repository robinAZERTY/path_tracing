"""Scènes de la phase 4 : « lithophanie » (géométrie portée de l'ancien moteur, spectres
des LED WS2812B, bandeau : dispositions, flux, orientation des puces), « intérieur » (D65)
et « verrerie » (maillages de révolution)."""
import numpy as np
import pytest

from pathtracer import Light, scenes
from pathtracer import geometry as G
from pathtracer import leds as L
from pathtracer.spectral import D65, LAMBDA_GRID, GaussianLine, spectrum_to_xyz


def closed_and_outward(m: G.Mesh) -> float:
    """Vérifie que le maillage est fermé et orienté (chaque arête orientée apparaît une
    fois, son opposée aussi) ; renvoie le volume signé (> 0 : normales sortantes)."""
    f = m.indices
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = e[:, 0] * (len(m.positions) + 1) + e[:, 1]
    rev = e[:, 1] * (len(m.positions) + 1) + e[:, 0]
    assert len(np.unique(key)) == len(key), "arête orientée en double"
    assert np.isin(rev, key).all(), "maillage ouvert ou mal orienté"
    t = m.triangles()
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def test_heightfield_solid_closed_volume_and_counts():
    x = np.array([1.0, 2.0, 3.5, 4.0])
    y = np.array([0.5, 1.0, 2.0])
    rng = np.random.default_rng(1)
    z = 0.5 + rng.random((3, 4))
    m = G.heightfield_solid(x, y, z, bounds=(0.0, 0.0, 5.0, 3.0), base=0.0)
    vol = closed_and_outward(m)
    # volume exact : intégrale de la surface triangulée (prolongée en bandes plates)
    xx = np.r_[0.0, x, 5.0]
    yy = np.r_[0.0, y, 3.0]
    zz = np.pad(z, 1, mode="edge")
    ref = 0.0
    for i in range(len(yy) - 1):
        for j in range(len(xx) - 1):
            a, b, c, d = zz[i, j], zz[i, j + 1], zz[i + 1, j], zz[i + 1, j + 1]
            ref += (xx[j + 1] - xx[j]) * (yy[i + 1] - yy[i]) * ((a + b + d) + (a + d + c)) / 6.0
    assert vol == pytest.approx(ref, rel=1e-12)
    H, W = 5, 6
    ring = 2 * (H + W) - 4
    assert m.triangle_count == 2 * (H - 1) * (W - 1) + 3 * ring
    with pytest.raises(ValueError):
        G.heightfield_solid(x, y, z, bounds=(1.5, 0.0, 5.0, 3.0))
    with pytest.raises(ValueError):
        G.heightfield_solid(x, y, -z)


def test_capsule_transform_merge():
    c = G.capsule((0, 0, 0), (3, 0, 0), 0.5, 24, 6)
    vol = closed_and_outward(c)
    exact = np.pi * 0.25 * 3 + 4 / 3 * np.pi * 0.125
    assert 0.95 * exact < vol < exact                      # polyèdre inscrit
    R = np.diag([1.0, -1.0, -1.0])                        # rotation de 180° autour de x
    t = c.transformed(R, (1, 2, 3))
    assert closed_and_outward(t) == pytest.approx(vol)
    M = np.diag([-1.0, 1.0, 1.0])                         # symétrie : orientation gardée
    assert closed_and_outward(c.transformed(M)) == pytest.approx(vol)
    both = G.merge([c, t])
    assert both.triangle_count == 2 * c.triangle_count
    assert closed_and_outward(both) == pytest.approx(2 * vol)


def test_dominant_wavelength_of_lines_and_fit():
    for lam in (470.0, 589.0, 630.0):
        assert L.dominant_wavelength(GaussianLine(lam, 0.5)) == pytest.approx(lam, abs=0.05)
    for chip in L.WS2812B:
        led = L._chip_shape(chip)
        assert L.dominant_wavelength(led) == pytest.approx(chip.dominant_nm, abs=1e-3)
        v = led.bake()
        above = LAMBDA_GRID[v >= 0.5 * v.max()]
        assert above[-1] - above[0] == pytest.approx(chip.fwhm_nm, abs=1.5)   # grille du moteur


def test_chip_spectra_follow_datasheet_intensities():
    s = L.chip_spectra(drive=(1.0, 0.5, 0.0), radiance_scale=2.0)
    y = [L.luminance_y(v) for v in s]
    assert y[0] == pytest.approx(2.0 * 0.310, rel=1e-9)
    assert y[1] == pytest.approx(2.0 * 0.5 * 0.780, rel=1e-9)
    assert y[2] == 0.0


def _emitters(scene):
    return [(sh, m) for sh, m in scene.objects if isinstance(m, Light)]


@pytest.mark.parametrize("layout,n,colors", [("dos", 10, "blanc"), ("dos", 200, "blanc"),
                                            ("pourtour", 50, "blanc"), ("pourtour", 200, "arc-en-ciel")])
def test_strip_flux_orientation_and_spacing(layout, n, colors):
    s, cam = scenes.lithophane(n_leds=n, layout=layout, colors=colors, step=40)
    em = _emitters(s)
    flux = sum(np.pi * L.luminance_y(m.emission) * sh.triangle_areas().sum() for sh, m in em)
    tube = G.capsule((5.0, 37.25, 17.5), (94.5, 37.25, 17.5), 1.5, 24, 6)
    assert flux == pytest.approx(np.pi * 40.0 * tube.triangle_areas().sum(), rel=1e-6)
    chips = G.merge([sh for sh, _ in em])
    t = chips.triangles()
    nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]
    assert (np.sign(nz) == (-1 if layout == "dos" else 1)).all()
    lit = sum(c > 0 for dr in scenes._led_drives(n, colors) for c in dr)
    assert chips.triangle_count == 2 * lit
    centres = t.mean(axis=1)[:, :2]
    if layout == "pourtour":                               # hors de la fenêtre 99,5 × 74,5
        inside = (centres[:, 0] > 0) & (centres[:, 0] < 99.5) & (centres[:, 1] > 0) & (centres[:, 1] < 74.5)
        assert not inside.any()
    pts = (scenes._grid_layout(n, 99.5, 74.5) if layout == "dos" else scenes._ring_layout(n, 99.5, 74.5)[0])
    p = np.array([q for q, _ in pts])
    dmin = np.min(np.linalg.norm(p[:, None] - p[None], axis=-1) + 1e9 * np.eye(n))
    assert len(p) == n and dmin >= scenes.LED_PACKAGE[0]


def test_tube_variant_matches_old_scene_geometry():
    s, cam = scenes.lithophane(light="tube", step=3)
    piece = s.objects[0][0]
    assert piece.triangle_count == 228502                  # ancienne scène, pas de 3
    # (fermeture et orientation : testées sur un petit champ de hauteurs, même code)
    lo, hi = piece.bounds()
    assert np.allclose(lo, [0, 0, -2.9]) and np.allclose(hi, [99.5, 74.5, 0])
    with pytest.raises(ValueError):
        scenes.lithophane(layout="plafond")


def test_lathe_closed_volume_and_shading_normals():
    # cône de rayon 1 et de hauteur 2, parcouru dans les deux sens : V = 2π/3
    for prof in ([(0, 0), (1, 0), (0, 2)], [(0, 2), (1, 0), (0, 0)]):
        flat = G.lathe(prof, 256, center=(1, 2, 3), smooth=False)
        v = closed_and_outward(flat)
        assert v == pytest.approx(2 * np.pi / 3, rel=2e-4)
        sm = G.lathe(prof, 256, center=(1, 2, 3), smooth=True)   # arêtes vives dédoublées
        t = sm.triangles()
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        assert float(np.einsum("ij,ij->i", t[:, 0] - (1, 2, 3), fn).sum() / 6) == pytest.approx(v)
        assert (np.einsum("ij,ij->i", fn, sm.normals[sm.indices].mean(axis=1)) > 0).all()
    with pytest.raises(ValueError):
        G.lathe([(0.5, 0), (1, 0), (0, 1)])


def test_d65_table_and_normalisation():
    d = D65(3.0)
    assert spectrum_to_xyz(d.bake())[1] == pytest.approx(3.0, rel=1e-9)
    ratio = d(np.array([450.0, 560.0, 700.0])) / d(560.0)
    assert ratio == pytest.approx([117.008 / 100, 1.0, 71.6091 / 100], rel=1e-6)   # table CIE
    x, y, z = spectrum_to_xyz(d.bake())
    assert (x / (x + y + z), y / (x + y + z)) == pytest.approx((0.3127, 0.3290), abs=5e-4)


@pytest.mark.parametrize("name", ["intérieur", "verrerie"])
def test_other_scenes_build_and_render(name):
    from pathtracer import Renderer
    s, cam = scenes.SCENES[name]()
    r = Renderer(s, cam, 32, 24, max_depth=8)
    r.render(4)
    y = r.xyz()[..., 1]
    assert np.isfinite(y).all() and y.mean() > 0
