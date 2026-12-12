"""Échantillonnage spectral : λ continues, 4 λ par chemin, décalage par pixel."""
import numpy as np
import pytest

from pathtracer import GLASSES, Camera, Dielectric, GaussianLine, Light, Renderer, Scene, Sphere, quad
from pathtracer.scenes import cornell_box
from pathtracer.spectral import LAMBDA_GRID, cie_xyz_bar, spectrum_to_xyz


def _chroma(xyz):
    m = xyz.reshape(-1, 3).mean(axis=0)
    return m / m.sum()


def test_no_global_colour_sweep_in_progressive_mode():
    """Défaut corrigé dans l'ancien moteur : le 1er échantillon de TOUS les pixels tombait
    dans la même tranche spectrale (image entière teintée). Avec le décalage spectral par
    pixel, la chromaticité moyenne est juste dès le 1er échantillon (16 graines)."""
    scene, cam = cornell_box()
    r = Renderer(scene, cam, 64, 64, seed=100)
    r.render(256)
    ref = _chroma(r.xyz())
    chroma = []
    for seed in range(16):
        r.reset(seed=seed)
        r.render(1)
        chroma.append(_chroma(r.xyz()))
    chroma = np.array(chroma)
    assert np.abs(chroma.mean(axis=0) - ref).max() < 0.012
    assert np.abs(chroma - ref).max() < 0.08            # aucune image isolée teintée


def test_narrow_emission_line_is_resolved():
    """Raie gaussienne σ = 0,3 nm à 589,3 nm (raie D du sodium) : luminance rendue = ∫ ȳ L dλ
    / ∫ ȳ dλ exacte (la table à 0,1 nm résout la raie)."""
    line = GaussianLine(589.3, 0.3, 50.0)
    lam = np.linspace(380, 780, 400_001)
    exact_Y = np.trapezoid(cie_xyz_bar(lam)[:, 1] * line(lam), lam) / np.trapezoid(cie_xyz_bar(LAMBDA_GRID)[:, 1], LAMBDA_GRID)
    s = Scene(background=0.0).add(quad((-5, -5, 0), (0, 10, 0), (10, 0, 0)), Light(line))    # normale −z
    r = Renderer(s, Camera((0, 0, -2), (0, 0, 0), fov_y_deg=30), 32, 32)
    r.render(4096)
    assert r.xyz()[..., 1].mean() == pytest.approx(exact_Y, rel=0.02)


def test_dispersive_glass_converges_per_pixel():
    """Vue entièrement à travers une sphère N-SF11 dans un environnement blanc : CHAQUE pixel
    converge vers le blanc (défaut de l'ancien moteur : héros limité à ¼ du spectre par pixel,
    pixels teintés après abandon des λ secondaires)."""
    s = Scene(background=1.0).add(Sphere((0, 0, 0), 1.0), Dielectric(GLASSES["N-SF11"]))
    r = Renderer(s, Camera((0, 0, -3), (0, 0, 0), fov_y_deg=12), 12, 12, max_depth=32)
    r.render(1024)
    white = spectrum_to_xyz(np.ones_like(LAMBDA_GRID))
    px = r.xyz().reshape(-1, 3)
    assert np.allclose(px.mean(axis=0), white, rtol=0.01)
    chroma = px / px.sum(axis=1, keepdims=True)
    err = np.abs(chroma - white / white.sum()).max(axis=1)
    assert np.median(err) < 0.01 and err.max() < 0.03



def _blue_minus_red(lam):
    """Contraste spectral : +1 sur [380, 500] nm, −120/130 sur [650, 780] nm (moyenne nulle
    pour un spectre plat). Un four blanc ou la luminance seule voient mal les erreurs de
    pondération ENTRE λ d'un même chemin ; ce contraste les voit."""
    return np.where(lam < 500, 1.0, np.where(lam > 650, -120.0 / 130.0, 0.0))


def _edge_scene(roughness):
    s = Scene(background=0.0).add(Sphere((0, 0, 0), 1.0), Dielectric(GLASSES["N-SF11"], roughness=roughness))
    return s.add(quad((-6.0, -5, 4), (0, 10, 0), (4.0, 0, 0)), Light(1.0))   # x ∈ [−6, −2], normale −z


def _reflection_scene():
    s = Scene(background=0.0).add(Sphere((0, 0, 0), 1.0), Dielectric(GLASSES["N-SF11"]))
    return s.add(quad((-10, -10, -5.5), (20, 0, 0), (0, 20, 0)), Light(1.0))  # derrière la sonde, normale +z


@pytest.mark.parametrize("scene, origin, n_fixed, margin", [
    # réfraction lisse : la sortie dépend de λ (≈ λ < 645 nm voient la source, les autres le noir)
    pytest.param(lambda: _edge_scene(0.0), (0.6, 0.0, -5.0), 1000, 2e-3, id="bord_lisse"),
    # frontière rugueuse dispersive : héros seul dès l'interaction
    pytest.param(lambda: _edge_scene(0.02), (0.6, 0.0, -5.0), 1000, 2e-3, id="bord_rugueux"),
    # réflexion externe vers une grande source : poids R(λk)/R(héros) des λ secondaires
    pytest.param(_reflection_scene, (0.3, 0.0, -5.0), 10000, 0.0, id="reflexion"),
])
def test_dispersive_glass_weights_each_wavelength(scene, origin, n_fixed, margin):
    """Rayon fixe sur une sphère N-SF11 : contraste bleu − rouge de l'estimateur à 4 λ
    continues = même contraste reconstitué par des sondes à λ FIXÉE (tranches de 2 nm ;
    `margin` couvre la discontinuité en λ du bord de source). Détecte les λ secondaires
    gardées après réfraction (lisse ou rugueuse) et l'oubli des poids de réflexion R(λk)/R0,
    que les fours blancs ne voient pas (toutes les λ y voient la même radiance)."""
    r = Renderer(scene(), max_depth=16)
    d = (0.0, 0.0, 1.0)
    lams = 381.0 + 2.0 * np.arange(200)
    g = _blue_minus_red(lams)
    fixed = [r.probe(origin, d, n_fixed, seed=k, wavelength=float(l)).per_path() for k, l in enumerate(lams)]
    ref = np.mean(g * np.array([f.mean() for f in fixed]))
    ref_se = np.sqrt(np.sum((g * np.array([f.std(ddof=1) for f in fixed])) ** 2) / n_fixed) / len(lams)
    p = r.probe(origin, d, 1 << 21, seed=7)
    m, se = p.mean_se(0.25 * np.sum(p.L * _blue_minus_red(p.lam), axis=1))
    assert ref > 0.003                                                   # signal présent
    assert abs(m - ref) <= 4 * np.hypot(se, ref_se) + margin
