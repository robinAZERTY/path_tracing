"""Volumes imbriqués à priorités (scène « boîte » ; shaders/integrator.slang, HAS_NESTED).

Références exactes :
- empilement de lames parallèles (air | verre | eau | air) au-dessus d'un émetteur plan
  infini : transmittance incohérente de l'empilement, interface par interface, avec la
  réflectance NON polarisée de chaque interface n₁/n₂ (le modèle du mode non polarisé) et
  e^{−σ d / cos θ} dans chaque couche ; incidence normale et oblique. L'eau mord dans le verre
  (priorité plus basse) : la seule interface vue est verre/eau ;
- bulle d'air dans l'eau ;
- objets d'un MÊME matériau qui se chevauchent : un seul volume (épaisseur de l'union), et les
  fausses interfaces ne comptent pas dans max_depth ;
- fours blancs (verre dispersif contenant de l'eau contenant une bulle d'air) : L = 1, polarisé
  ou non.
"""
import math

import numpy as np
import pytest
from conftest import assert_close
from refs import ref_fresnel

from pathtracer import GLASSES, Dielectric, Light, Renderer, Scene, Sphere, ThinFilm, box, quad
from pathtracer import polarization as P
from pathtracer.materials import FLAG_NESTED

HALF = 400.0


def probe(scene, o, d, n=300_000, seed=1, **kw):
    r = Renderer(scene, max_depth=kw.pop("max_depth", 64), polarized=kw.pop("polarized", False),
                 analyzer=kw.pop("analyzer", None))
    up = (0.0, 0.0, 1.0) if abs(np.asarray(d, float)[1]) > 0.99 * np.linalg.norm(d) else (0.0, 1.0, 0.0)
    return r.probe(o, d, n, seed=seed, up=up, **kw)


def slab(y0, y1):
    return box((-HALF, y0, -HALF), (HALF, y1, HALF))


def emitter(s, y):
    s.add(quad((-HALF, y, -HALF), (0, 0, 2 * HALF), (2 * HALF, 0, 0)), Light(1.0))     # normale +y


# --- empilement incohérent : élément (R avant, T avant, R arrière, T arrière) ---
def interface(c, n_i, n_t):
    r = float(ref_fresnel(c, n_i, n_t))
    return (r, 1 - r, r, 1 - r)          # réciprocité : même R des deux côtés (angles liés par Snell)


def layer(tau):
    return (0.0, tau, 0.0, tau)


def combine(a, b):
    raf, taf, rab, tab = a
    rbf, tbf, rbb, tbb = b
    d = 1.0 - rab * rbf
    return (raf + taf * tab * rbf / d, taf * tbf / d, rbb + tbb * tbb * rab / d, tbb * tab / d)


def stack_transmittance(cos0, layers):
    """layers : [(n, σ, épaisseur)] de haut en bas, air au-dessus et au-dessous."""
    s2 = 1.0 - cos0 * cos0
    ns = [1.0] + [n for n, _, _ in layers] + [1.0]
    cos = [math.sqrt(1.0 - s2 / (n * n)) for n in ns]
    el = interface(cos[0], ns[0], ns[1])
    for k, (n, sig, d) in enumerate(layers, start=1):
        el = combine(el, layer(math.exp(-sig * d / cos[k])))
        el = combine(el, interface(cos[k], ns[k], ns[k + 1]))
    return el[1]


def test_flag_matches_kernel(kmod):
    assert int(kmod.t_film_layout()[3]) == FLAG_NESTED


@pytest.mark.parametrize("theta", [0.0, 40.0])
def test_glass_over_water_stack_exact(theta):
    """Verre (priorité 3, σ = 0,3) posé sur de l'eau (priorité 2, σ = 0,5) qui mord de 0,05 dans
    le verre : seule l'interface verre/eau existe, et la partie mordue compte comme du verre."""
    s = Scene(background=0.0)
    s.add(slab(0.0, 1.0), Dielectric(1.5, absorption=0.3, priority=3))
    s.add(slab(-1.0, 0.05), Dielectric(1.333, absorption=0.5, priority=2))
    emitter(s, -1.5)
    t = math.radians(theta)
    d = np.array([math.sin(t), -math.cos(t), 0.0])
    p = probe(s, -3.0 * d / abs(d[1]), d, wavelength=550.0)                  # départ à y = 3
    m, se = p.mean()
    exact = stack_transmittance(math.cos(t), [(1.5, 0.3, 1.0), (1.333, 0.5, 1.0)])
    assert_close(m, se, exact, tol=1e-5)
    # sans imbrication (lame d'air entre les deux), l'écart serait de plusieurs %
    wrong = stack_transmittance(math.cos(t), [(1.5, 0.3, 1.0), (1.0, 0.0, 0.0), (1.333, 0.5, 1.0)])
    assert abs(exact - wrong) > 20 * se


def test_air_bubble_in_water_exact():
    """Lame d'air (priorité 4, n = 1) DANS une lame d'eau (priorité 2) : quatre interfaces eau/air."""
    s = Scene(background=0.0)
    s.add(slab(-2.0, 0.0), Dielectric(1.333, absorption=0.2, priority=2))
    s.add(slab(-1.2, -0.7), Dielectric(1.0, priority=4))
    emitter(s, -2.5)
    t = math.radians(25.0)
    d = np.array([math.sin(t), -math.cos(t), 0.0])
    p = probe(s, (0.0, 3.0, 0.0), d, wavelength=500.0)
    m, se = p.mean()
    exact = stack_transmittance(math.cos(t), [(1.333, 0.2, 0.7), (1.0, 0.0, 0.5), (1.333, 0.2, 0.8)])
    assert_close(m, se, exact, tol=1e-5)


def test_overlapping_same_material_is_one_volume():
    """Dix lames d'un MÊME matériau (n = 1, σ = 0,4) qui se chevauchent : e^{−σ × épaisseur de
    l'union}, avec max_depth = 2 (entrée, sortie) : les 18 fausses interfaces ne comptent pas."""
    water = Dielectric(1.0, absorption=0.4, priority=2)
    s = Scene(background=0.0)
    for k in range(10):                                        # aucune face confondue
        s.add(slab(-1.0 - 0.1 * k, -0.13 * k), water)         # union : y ∈ [−1,9 ; 0]
    emitter(s, -3.0)
    p = probe(s, (0.0, 2.0, 0.0), (0.0, -1.0, 0.0), n=100_000, max_depth=2)
    m, se = p.mean()
    # chaque traversée décale l'origine de 5e-5 (1 + |p|) ≈ 1e-4 (common.slang, offset_point),
    # parcouru sans absorption : 20 traversées × 1e-4 × σ ≈ 8e-4 relatif (mesuré : +7,5e-4)
    assert m == pytest.approx(math.exp(-0.4 * 1.9), rel=1.5e-3)
    assert se < 1e-6                                           # n = 1 : aucun choix aléatoire


def test_index_matched_interfaces_are_false():
    """Lames alternées de DEUX matériaux de même indice (1,5, sans milieu ni absorption), qui se
    chevauchent : entre elles, l'interface n'existe pas (fausse, hors de max_depth). Avec
    max_depth = 2, seules l'entrée et la sortie comptent, sans aller-retour interne :
    T = (1 − R)², R = ((n − 1)/(n + 1))² (sans la règle : chemin arrêté, T ≈ 0)."""
    a_mat = Dielectric(1.5, priority=2)
    b_mat = Dielectric(1.5, priority=3)
    s = Scene(background=0.0)
    for k in range(6):                                         # union : y ∈ [−1,2 ; 0]
        s.add(slab(-0.25 - 0.19 * k, -0.19 * k), a_mat if k % 2 == 0 else b_mat)
    emitter(s, -3.0)
    p = probe(s, (0.0, 2.0, 0.0), (0.0, -1.0, 0.0), wavelength=600.0, max_depth=2)
    m, se = p.mean()
    R = (0.5 / 2.5) ** 2
    assert_close(m, se, (1.0 - R) ** 2)


def test_lower_priority_inside_higher_is_invisible():
    """Une lame d'eau (2) entièrement dans le verre (3) n'existe pas : même résultat que le verre seul."""
    s = Scene(background=0.0)
    s.add(slab(-1.0, 0.0), Dielectric(1.5, absorption=0.3, priority=3))
    s.add(slab(-0.7, -0.3), Dielectric(1.333, absorption=5.0, priority=2))
    emitter(s, -1.5)
    p = probe(s, (0.0, 2.0, 0.0), (0.0, -1.0, 0.0), wavelength=600.0)
    m, se = p.mean()
    assert_close(m, se, stack_transmittance(1.0, [(1.5, 0.3, 1.0)]), tol=1e-5)


def nested_furnace(dispersive=True):
    s = Scene(background=1.0)
    glass = Dielectric(GLASSES["N-SF11"] if dispersive else 1.52, priority=1)
    s.add(Sphere((0.0, 0.0, 0.0), 1.0), glass)
    s.add(Sphere((0.25, 0.1, 0.0), 0.7), Dielectric(1.333, priority=2))     # eau dans le verre
    s.add(Sphere((0.75, 0.3, 0.1), 0.25), Dielectric(1.0, priority=3))      # bulle à cheval eau / verre
    return s


@pytest.mark.parametrize("dispersive", [False, True])
def test_furnace_nested(dispersive):
    s = nested_furnace(dispersive)
    for o, d in (((0.3, 0.2, -3.0), (0, 0, 1)), ((-3.0, 0.25, 0.05), (1, 0, 0))):
        p = probe(s, o, d, n=200_000, max_depth=256)
        m, se = p.mean()
        assert_close(m, se, 1.0, tol=3e-4)


@pytest.mark.parametrize("analyzer", [P.NO_FILTER, P.linear(30.0)])
def test_polarized_furnace_nested(analyzer):
    s = nested_furnace(False)
    p = probe(s, (0.3, 0.2, -3.0), (0, 0, 1), n=200_000, max_depth=256, polarized=True, analyzer=analyzer)
    m, se = p.mean()
    assert_close(m, se, 1.0 if analyzer is P.NO_FILTER else 0.5, tol=3e-4)


def test_validation():
    with pytest.raises(ValueError):
        Dielectric(1.5, priority=0)
    with pytest.raises(ValueError):
        Dielectric(1.5, priority=255)
    with pytest.raises(ValueError):
        Dielectric(1.5, coating=ThinFilm(1.38, 100.0), priority=2)
    s = Scene().add(Sphere((0, 0, 0), 1), Dielectric(1.5, coating=ThinFilm(1.38, 100.0)))
    s.add(Sphere((3, 0, 0), 1), Dielectric(1.33, priority=2))
    with pytest.raises(ValueError):
        s.compile()
