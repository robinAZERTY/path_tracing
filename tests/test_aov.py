"""AOV du débruiteur (shaders/aov.slang) : albédo et normale accumulés par le noyau, et
interrupteur `denoise` (le rendu brut ne change pas). Aucun de ces tests ne charge OIDN.

Règle vérifiée (documentation du filtre RT d'OIDN) : premier sommet non spéculaire ; albédo
d'un Lambert = ρ ; normale d'ombrage en espace monde, tournée vers le rayon ; à travers un
miroir lisse : R × albédo de ce qu'il réfléchit ; à travers un verre lisse : mélange de
Fresnel (le reflet part dans le fond noir, d'albédo nul).
"""
import numpy as np
import pytest

from pathtracer import (Camera, Dielectric, Lambertian, Light, Mesh, Mirror, Renderer, Scene, Sphere,
                        quad)
from pathtracer import denoise as dn
from pathtracer.scenes import SCENES, slab

from conftest import unit

# Caméra NON alignée sur les axes : espace vue ≠ espace monde
CAM = Camera((1.3, 0.7, -4.0), (0.2, 0.1, 0.0), fov_y_deg=30)


def plane(n, size=40.0, normals=None) -> Mesh:
    """Grand carré centré à l'origine, de normale géométrique n (u × v ∝ n)."""
    n = unit(n)
    u = unit(np.cross(n, (0.0, 1.0, 0.0) if abs(n[1]) < 0.9 else (1.0, 0.0, 0.0)))
    v = np.cross(n, u)
    m = quad(-0.5 * size * (u + v), size * u, size * v)
    assert np.allclose(unit(np.cross(m.positions[1] - m.positions[0], m.positions[3] - m.positions[0])), n)
    if normals is not None:
        m = Mesh(m.positions, m.indices, np.tile(unit(normals), (4, 1)))
    return m


def aov_render(scene, cam=CAM, w=32, h=24, spp=4, **kw):
    r = Renderer(scene, cam, w, h, denoise="fast", seed=5, **kw)
    r.render(spp)
    return r.aov()


N0 = unit((0.3, 0.4, -1.0))                      # vers la caméra (côté −z)


@pytest.mark.parametrize("albedo", [0.37, (0.2, 0.5, 0.8)])
def test_lambert_albedo_is_rho(albedo):
    """Albédo d'un Lambert = ρ : exactement pour un ρ constant (blanc balancé sur E) ; pour un
    ρ RVB, son RVB recalculé (CIE → sRGB balancé), proche du triplet de départ."""
    mat = Lambertian(albedo)
    a, n = aov_render(Scene().add(plane(N0), mat))
    expected = dn.material_rgb(Scene().add(plane(N0), mat).compile(), dn.working_matrix("srgb"))[0, :3]
    if np.isscalar(albedo):
        assert np.allclose(expected, albedo, atol=1e-6)
    else:
        assert np.allclose(expected, albedo, atol=0.03)          # base RGB → spectre → RVB : 0,023 mesuré
    assert np.abs(a - expected).max() < 1e-6


def test_plane_normals_unit_and_geometric_in_world_space():
    _, n = aov_render(Scene().add(plane(N0), Lambertian(0.5)))
    assert np.abs(np.linalg.norm(n, axis=-1) - 1).max() < 1e-6
    assert np.abs(n - N0).max() < 1e-6                           # monde (pas vue), tournée vers la caméra
    # Vu de dos : normale tournée vers le rayon (−n de la forme)
    _, n = aov_render(Scene().add(plane(-N0), Lambertian(0.5)))
    assert np.abs(n - N0).max() < 1e-6


def test_shading_normal_not_geometric():
    """Normale d'ombrage (sommets) inclinée de ~17° sur la face : l'AOV porte la normale
    d'ombrage, comme le demande OIDN."""
    ns = unit(N0 + np.array([0.3, 0.0, 0.0]))
    _, n = aov_render(Scene().add(plane(N0, normals=ns), Lambertian(0.5)))
    assert np.abs(n - ns).max() < 1e-5


def test_sphere_normals_match_geometry():
    """Sphère analytique : normale moyenne de chaque pixel entièrement couvert = moyenne de
    (p − c)/r sur 8 × 8 points du pixel (calcul numpy), à 5 erreurs-types près (dispersion
    de la normale dans le pixel / √spp : les pixels du bord varient plus) ; longueur ≈ 1."""
    c, rad, w = np.array([0.1, -0.2, 0.3]), 1.0, 48
    cam = Camera((0.8, 0.9, -3.5), tuple(c), fov_y_deg=40)
    _, n = aov_render(Scene().add(Sphere(tuple(c), rad), Lambertian(0.5)), cam, w, w, spp=64)
    pos, right, up, fwd = cam.basis(w, w)
    k = (np.arange(8) + 0.5) / 8
    jx, jy = np.meshgrid(k, k)
    px, py = np.meshgrid(np.arange(w), np.arange(w))
    ndc_x = 2 * (px[..., None, None] + jx) / w - 1
    ndc_y = 1 - 2 * (py[..., None, None] + jy) / w
    d = unit(fwd + ndc_x[..., None] * right + ndc_y[..., None] * up)
    oc = pos - c
    b = d @ oc
    disc = b * b - (oc @ oc - rad * rad)
    # pixel entièrement couvert : test sur la grille 9 × 9 des coins (bords du pixel compris)
    kc = np.linspace(0.0, 1.0, 9)
    cx, cy = np.meshgrid(kc, kc)
    dc = unit(fwd + (2 * (px[..., None, None] + cx) / w - 1)[..., None] * right
              + (1 - 2 * (py[..., None, None] + cy) / w)[..., None] * up)
    bc = dc @ oc
    full = (bc * bc - (oc @ oc - rad * rad) > 0).all(axis=(2, 3))
    t = -b - np.sqrt(np.maximum(disc, 0))
    normal = (pos + t[..., None] * d - c) / rad
    expected = normal.mean(axis=(2, 3))
    se = normal.std(axis=(2, 3)) / np.sqrt(64) + 1e-5
    assert full.sum() > 0.3 * w * w
    z = np.abs(n - expected) / se
    assert z[full].max() < 5.0 and np.abs(n - expected)[full].mean() < 2e-3
    assert np.abs(np.linalg.norm(n[full], axis=-1) - 1).max() < 0.01


def mirror_scene(mirror):
    """Caméra vers +z ; plan incliné (normale (0, 1, −1)/√2) qui renvoie les rayons vers le
    haut ; plafond Lambert ρ = 0,6 en y = 3 (normale −y)."""
    s = Scene()
    s.add(plane((0, 1, -1)), mirror)
    s.add(quad((-50, 3, -50), (100, 0, 0), (0, 0, 100)), Lambertian(0.6))     # normale −y
    return s, Camera((0, 0, -4), (0, 0, 0), fov_y_deg=10)


def test_smooth_mirror_shows_what_it_reflects():
    s, cam = mirror_scene(Mirror(0.5))
    a, n = aov_render(s, cam)
    assert np.abs(a - 0.3).max() < 1e-6                         # R × ρ
    assert np.abs(n - (0, -1, 0)).max() < 1e-6                  # normale du plafond


def test_rough_threshold():
    """Miroir GGX α = 0,05 : sommet non spéculaire par défaut (albédo R, normale du miroir) ;
    traité comme spéculaire avec aov_rough_threshold = 0,1."""
    s, cam = mirror_scene(Mirror(0.5, roughness=0.05))
    a, n = aov_render(s, cam)
    assert np.abs(a - 0.5).max() < 1e-6 and np.abs(n - unit((0, 1, -1))).max() < 1e-6
    a, n = aov_render(s, cam, spp=16, aov_rough_threshold=0.1)
    assert abs(a.mean() - 0.3) < 0.01 and np.abs(n.mean(axis=(0, 1)) - (0, -1, 0)).max() < 0.02


def test_smooth_glass_fresnel_blend():
    """Lame de verre n = 1,5 lisse devant un mur Lambert ρ = 0,6, incidence quasi normale :
    albédo moyen = ρ T, T = (1 − R)/(1 + R) (réflexions multiples, R = 0,04) ; normale
    moyenne = T × normale du mur (les reflets sortent vers le fond : normale nulle)."""
    s = Scene()
    s.add(slab((0, 0, 0), (5, 0, 0), (0, 5, 0), 0.1), Dielectric(1.5))
    s.add(quad((-50, -50, 2), (0, 100, 0), (100, 0, 0)), Lambertian(0.6))     # normale −z
    w, h, spp = 32, 24, 64
    a, n = aov_render(s, Camera((0, 0, -4), (0, 0, 0), fov_y_deg=8), w, h, spp=spp)
    R = 0.04
    T = (1 - R) / (1 + R)
    se = 0.6 * np.sqrt(T * (1 - T) / (w * h * spp))
    assert abs(a[..., 1].mean() - 0.6 * T) < 4 * se + 1e-4
    assert np.allclose(a[..., 0], a[..., 1]) and np.allclose(a[..., 2], a[..., 1])
    assert abs(n[..., 2].mean() + T) < 4 * se / 0.6 + 1e-4 and np.abs(n[..., :2]).max() < 1e-6


def test_light_and_background():
    """Source vue de face : couleur normalisée de l'émission, normale vers la caméra ; fond
    uniforme : sa couleur normalisée, normale nulle."""
    a, n = aov_render(Scene().add(plane(N0), Light(3.0)))
    assert np.abs(a - 1.0).max() < 1e-6 and np.abs(n - N0).max() < 1e-6
    s = Scene(background=0.5).add(Sphere((0, 0, -50), 1), Lambertian(0.5))   # derrière la caméra
    a, n = aov_render(s)
    assert np.abs(a - 1.0).max() < 1e-6 and np.abs(n).max() == 0.0


@pytest.mark.parametrize("polarized", [False, True])
def test_switch_keeps_raw_render_bit_identical(polarized):
    """La variante avec AOV accumule exactement les mêmes échantillons que le rendu brut ;
    denoise=None n'alloue rien de plus. Même chose après bascule à chaud."""
    s, cam = SCENES["vitrine"]()
    raw = Renderer(s, cam, 40, 24, seed=2, polarized=polarized)
    aov = Renderer(s, cam, 40, 24, seed=2, polarized=polarized, denoise="high")
    assert raw.aux is None and raw.denoiser is None
    for r in (raw, aov):
        r.render(8)
    assert np.array_equal(raw.accum.to_numpy(), aov.accum.to_numpy())
    raw.denoise = "fast"                                         # bascule : remise à zéro
    assert raw.sample_count == 0
    raw.render(8)
    assert np.array_equal(raw.accum.to_numpy(), aov.accum.to_numpy())
    assert np.array_equal(raw.aov()[0], aov.aov()[0]) and np.array_equal(raw.aov()[1], aov.aov()[1])
