"""Débruiteur OIDN branché sur le Renderer (pathtracer/denoise.py) : chaîne exacte sur une
image constante, déterminisme, chemin sans copie = chemin par copie, convergence vers la
référence. Seuls tests qui chargent OIDN (un périphérique CUDA par session, images ≤ 64 px).
"""
import numpy as np
import pytest

from pathtracer import Lambertian, Renderer, Scene, quad
from pathtracer import oidn
from pathtracer.scenes import cornell_box

pytestmark = pytest.mark.skipif(not oidn.available(), reason="OIDN absent : python tools/get_oidn.py")

RGB = np.array([3.0, 0.5, 1.2])          # HDR (> 1) et non gris : détecte écrêtage et permutations
#: OIDN 2.5.1 déforme les BORDS d'une image constante (jusqu'à 67 % sur la première ligne avec
#: AOV, 3 % sans, mêmes valeurs sur CPU et CUDA ; intérieur ≤ 0,8 %) : la comparaison exacte
#: porte sur l'intérieur, à 8 pixels des bords.
IN = np.s_[8:-8, 8:-8]
ALBEDO = np.array([0.5, 0.25, 0.8])
NORMAL = np.array([0.0, 0.6, -0.8])


def synthetic(r: Renderer, noise: float, seed: int = 0, count: int = 4):
    """Écrit dans les accumulateurs une image de couleur RGB (bruit multiplicatif gaussien
    d'écart relatif `noise` par pixel et par canal), d'albédo et de normale constants."""
    h, w = r.height, r.width
    rng = np.random.default_rng(seed)
    rgb = RGB * (1.0 + noise * rng.standard_normal((h, w, 3)))
    xyz = rgb @ np.linalg.inv(r.m_work).T
    acc = np.concatenate([xyz * count, np.full((h, w, 1), count)], axis=-1)
    r.accum.copy_from_numpy(acc.astype(np.float32))
    for k, v in (("albedo", ALBEDO), ("normal", NORMAL)):
        a = np.zeros((h, w, 4), np.float32)
        a[..., :3] = v * count
        r.aux[k].copy_from_numpy(a)
    r.sample_count += count                  # le débruité en cache est périmé
    return rgb


@pytest.fixture(scope="module")
def flat():
    return Scene().add(quad((-1, -1, 0), (2, 0, 0), (0, 2, 0)), Lambertian(0.5))


@pytest.mark.parametrize("demodulate", [False, True])
def test_constant_image_is_preserved(flat, demodulate):
    """Image constante bruitée (±10 %) : à l'intérieur, la moyenne de chaque canal est
    conservée à 2 % près (OIDN n'est pas linéaire : −1,2 % mesuré sur le canal R, en fast,
    avec ou sans démodulation) et le bruit diminue ; sans bruit, chaque pixel intérieur reste la
    constante à 2 % près (mesuré : 1,3 % en fast). Détecte les canaux permutés, un écrêtage
    (débruitage après le tonemap), une remodulation oubliée."""
    r = Renderer(flat, None, 64, 64, denoise="fast", demodulate=demodulate)
    noisy = synthetic(r, 0.1)[IN]
    out = r.denoised_rgb()[IN]
    assert np.abs(out.mean(axis=(0, 1)) / RGB - 1).max() < 0.02, out.mean(axis=(0, 1))
    assert (out.std(axis=(0, 1)) < 0.5 * noisy.std(axis=(0, 1))).all()
    synthetic(r, 0.0)
    out = r.denoised_rgb()[IN]
    assert np.abs(out / RGB - 1).max() < 0.02


def test_signed_image_is_preserved(flat):
    """Image signée constante (cas de S1..S3) : parties positive et négative débruitées
    séparément, chaque pixel intérieur conservé à 6 % près (mesuré 4,1 % : les deux parties
    sont des couleurs pures, avec des canaux nuls)."""
    r = Renderer(flat, None, 64, 64, denoise="fast")
    synthetic(r, 0.0)
    signed = np.array([-1.0, 0.5, 2.0])
    out = r.denoise_signed(np.broadcast_to(signed, (64, 64, 3)))[IN]
    assert np.abs(out / signed - 1).max() < 0.06


def test_deterministic_and_shared_equals_copy(flat):
    """Deux débruitages de la même entrée : mêmes bits ; chemin sans copie (tampons D3D12
    importés) = chemin par la mémoire centrale, au bit près."""
    a = Renderer(flat, None, 64, 48, denoise="high")
    b = Renderer(flat, None, 64, 48, denoise="high", denoise_path="copy")
    for r in (a, b):
        synthetic(r, 0.3, seed=4)
    x = a.denoised_rgb()
    a.denoise_now()
    assert np.array_equal(x, a.denoised_rgb())
    assert np.array_equal(x, b.denoised_rgb())


def test_oidn_inputs_are_the_accumulated_aov():
    """Les tampons d'entrée d'OIDN (albédo, normale) sont les moyennes accumulées par le
    noyau (Renderer.aov()), à l'arrondi float32 près ; la couleur est le RVB linéaire de
    xyz() (sans exposition)."""
    s, cam = cornell_box()
    r = Renderer(s, cam, 48, 32, denoise="fast", seed=3)
    r.render(8)
    a, n = r.aov()
    assert np.abs(r.albedo() - a).max() < 1e-6 and np.abs(r.normal() - n).max() < 1e-6
    rgb = np.maximum(r.xyz() @ r.m_work.T, 0.0)
    assert np.abs(r.denoiser.read("color") - rgb).max() < 1e-5 * max(1.0, rgb.max())


def rel_mse(x, ref):
    return float(np.mean((x - ref) ** 2 / (ref ** 2 + 1e-2)))


def test_denoised_converges_to_reference():
    """Cornell 64 × 48 : erreur relative (Y) du débruité « high » contre une référence brute à
    8192 spp, décroissante de 4 à 256 spp, toujours sous celle de l'image brute (graines 1 à
    5 : 0,022–0,047 à 4 spp, 0,0055–0,0068 à 256 spp ; brut 0,44–2,9 puis 0,019–0,021)."""
    scene, cam = cornell_box()
    ref = Renderer(scene, cam, 64, 48, seed=100)
    ref.render(8192)
    Y = ref.xyz()[..., 1]
    r = Renderer(scene, cam, 64, 48, seed=1, denoise="high")
    errs, raw, done = [], [], 0
    for spp in (4, 16, 64, 256):
        r.render(spp - done)
        done = spp
        errs.append(rel_mse(r.denoised_xyz()[..., 1], Y))
        raw.append(rel_mse(r.xyz()[..., 1], Y))
    assert all(b < a for a, b in zip(errs, errs[1:])), errs
    assert all(e < 0.5 * b for e, b in zip(errs, raw)), (errs, raw)
    assert errs[-1] < 0.01


def test_reset_invalidates_denoised():
    """Après `reset`, une nouvelle accumulation au même nombre de spp (images d'une vidéo, caméra
    déplacée) est débruitée à nouveau : même résultat qu'un Renderer neuf, pas l'ancien."""
    from pathtracer import Camera
    s, cam = cornell_box()
    cam2 = Camera((0.3, 0.9, -2.6), (0.0, 0.9, 0.0), fov_y_deg=cam.fov_y_deg)
    r = Renderer(s, cam, 48, 32, denoise="fast", seed=3)
    r.render(8)
    first = r.denoised_rgb().copy()
    r.camera = cam2
    r.reset(seed=3)
    r.render(8)
    again = r.denoised_rgb()
    fresh = Renderer(s, cam2, 48, 32, denoise="fast", seed=3)
    fresh.render(8)
    assert np.abs(again - first).max() > 1e-3                       # l'image a bien changé
    np.testing.assert_allclose(again, fresh.denoised_rgb(), rtol=1e-5, atol=1e-6)
