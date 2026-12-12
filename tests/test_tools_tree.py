"""Phase 4, outil 2 : arbre de sources avec cônes d'orientation (pathtracer/lighttree.py).

Partie Python (constructeur et importance de référence en numpy, float64) :
- structure : chaque source dans une seule feuille, piste de bits → sa feuille, boîtes et
  cônes des nœuds contenant ceux des enfants, puissance = somme ;
- pmf de l'arbre (référence numpy) : somme = 1 en des points et normales aléatoires ;
- importance nulle ⇒ source VRAIMENT inatteignable (contrôle exact : triangle entièrement
  derrière son côté émissif, ou entièrement sous l'horizon du point ; sphère sous l'horizon),
  pour les feuilles et pour chaque nœud (toutes ses sources).
La partie GPU (pmf du noyau = référence, tirage, MIS, absence de biais) suit dans ce fichier."""
import numpy as np
import pytest

from pathtracer import scenes
from pathtracer.lighttree import build_light_tree, importance, importance_all, tree_pmf_all
from pathtracer.scene import LIGHT_SPHERE, LIGHT_TRIANGLE


@pytest.fixture(scope="module", params=[("intérieur", 1), ("intérieur", 8), ("pourtour", 4)],
                ids=["intérieur", "intérieur-feuilles8", "pourtour-feuilles4"])
def tree_and_scene(request):
    name, leaf_size = request.param
    if name == "intérieur":
        s, _ = scenes.interior()
    else:
        s, _ = scenes.lithophane(n_leds=50, layout="pourtour", step=20)
    c = s.compile()
    return build_light_tree(c, leaf_size=leaf_size), c


def _leaf_lights(tree, i):
    """Sources de la feuille i."""
    f = int(tree.nodes[i]["child_or_light"])
    return [int(l) for l in tree.perm[f: f + int(tree.nodes[i]["count"])]]


def _leaf_of(tree, light):
    """Feuille atteinte en suivant la piste de bits de `light` (bit k : choix au niveau k)."""
    i, trail = 0, int(tree.bit_trails[light])
    while not tree.nodes[i]["leaf"]:
        i = int(tree.nodes[i]["child_or_light"]) if trail & 1 else i + 1
        trail >>= 1
    return i


def _children(tree, i):
    return i + 1, int(tree.nodes[i]["child_or_light"])


def _angle(a, b):
    return np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))


def test_structure(tree_and_scene):
    tree, c = tree_and_scene
    nodes = tree.nodes
    leaves = np.nonzero(nodes["leaf"])[0]
    lights_in_leaves = sum((_leaf_lights(tree, i) for i in leaves), [])
    assert sorted(lights_in_leaves) == list(range(c.n_lights))                # chaque source dans une feuille
    for i in leaves:
        members = _leaf_lights(tree, i)
        assert len(set(c.light_emitter[members].tolist())) == 1                # un seul émetteur par feuille
        assert nodes[i]["phi"] == pytest.approx(c.lights["pmf"][members].astype(float).sum(), rel=1e-5)
    for l in range(c.n_lights):
        assert l in _leaf_lights(tree, _leaf_of(tree, l))
    for i in np.nonzero(~nodes["leaf"].astype(bool))[0]:
        for j in _children(tree, i):
            assert np.all(nodes[j]["bmin"] >= nodes[i]["bmin"] - 1e-6 * (1 + np.abs(nodes[i]["bmin"])))
            assert np.all(nodes[j]["bmax"] <= nodes[i]["bmax"] + 1e-6 * (1 + np.abs(nodes[i]["bmax"])))
            th_i, th_j = np.arccos(np.clip(nodes[i]["cos_o"], -1, 1)), np.arccos(np.clip(nodes[j]["cos_o"], -1, 1))
            if nodes[i]["cos_o"] > -1.0:                                     # cône parent ⊇ cône enfant
                assert _angle(nodes[i]["w"], nodes[j]["w"]) + th_j <= th_i + 1e-4
            assert nodes[i]["cos_e"] <= nodes[j]["cos_e"] + 1e-7
        a, b = _children(tree, i)
        assert nodes[i]["phi"] == pytest.approx(nodes[a]["phi"] + nodes[b]["phi"], rel=1e-5)
    assert tree.depth < 32                                                   # piste de bits sur 32 bits


def _random_points(c, k, rng):
    """Points dans la boîte des sources élargie, normales aléatoires (et quelques normales nulles)."""
    lo = np.min([c.lights["a"][:, :3].min(0), (c.lights["a"][:, :3] + c.lights["b"][:, :3]).min(0)], axis=0)
    hi = np.max([c.lights["a"][:, :3].max(0), (c.lights["a"][:, :3] + c.lights["b"][:, :3]).max(0)], axis=0)
    span = np.maximum(hi - lo, 1e-3)
    p = lo - 0.2 * span + rng.random((k, 3)) * 1.4 * span
    n = rng.normal(size=(k, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n[: k // 8] = 0.0
    return p, n


def test_pmf_sums_to_one(tree_and_scene):
    tree, c = tree_and_scene
    rng = np.random.default_rng(1)
    p, n = _random_points(c, 64, rng)
    for pi, ni in zip(p, n):
        pmf = tree_pmf_all(tree, pi, ni)
        if pmf.sum() > 0:
            assert pmf.sum() == pytest.approx(1.0, abs=1e-6)        # choix dans une feuille : rapports float32
            assert pmf.min() >= 0.0


def _reachable(c, l, p, n):
    """Exact : la source l peut-elle éclairer p (côté émissif ET au-dessus de l'horizon de n) ?
    Triangle convexe : tester les sommets suffit (conditions linéaires)."""
    L = c.lights[l]
    if L["type"] == LIGHT_SPHERE:
        ctr, r = L["a"][:3].astype(float), float(L["a"][3])
        return not np.any(n) or np.dot(ctr - p, n) > -r
    a = L["a"][:3].astype(float)
    verts = np.array([a, a + L["b"][:3], a + L["c"][:3]])
    nl = np.cross(L["b"][:3].astype(float), L["c"][:3].astype(float))
    emits = np.any((p - verts) @ nl > 0.0)                           # p du côté émissif d'un point au moins
    above = (not np.any(n)) or np.any((verts - p) @ n > 0.0)
    return bool(emits and above)


def test_zero_importance_only_if_unreachable(tree_and_scene):
    tree, c = tree_and_scene
    rng = np.random.default_rng(2)
    p, n = _random_points(c, 48, rng)
    nodes = tree.nodes
    # sources sous chaque nœud
    below = {}
    for i in range(len(nodes) - 1, -1, -1):
        if nodes[i]["leaf"]:
            below[i] = _leaf_lights(tree, i)
        else:
            a, b = _children(tree, i)
            below[i] = below[a] + below[b]
    zeros = 0
    for k, (pi, ni) in enumerate(zip(p, n)):
        imp = importance_all(nodes, pi, ni)
        if k < 2:                                    # version vectorisée = version scalaire
            ref = np.array([importance(nodes[i], pi, ni) for i in range(len(nodes))])
            np.testing.assert_allclose(imp, ref, rtol=1e-12, atol=0)
        reach = np.array([_reachable(c, l, pi, ni) for l in range(c.n_lights)])
        for i in np.nonzero(imp == 0.0)[0]:
            zeros += 1
            assert not reach[below[i]].any(), (i, pi, ni)
    assert zeros > 0                                                         # le test mord


# --- partie GPU (shaders/lights.slang, LIGHT_TREE) ------------------------------------------

def _tree_buffers(device, tree, c):
    from pathtracer.renderer import _buffer
    return (_buffer(device, tree.nodes, "nodes"), _buffer(device, tree.gpu_index(), "trails"),
            _buffer(device, c.lights, "lights"))


def test_gpu_importance_and_pmf_match_numpy(tree_and_scene, device, kmod):
    """Importance de chaque nœud et pmf de chaque source : noyau (float32) = référence numpy."""
    tree, c = tree_and_scene
    bn, bt, bl = _tree_buffers(device, tree, c)
    rng = np.random.default_rng(3)
    p, n = _random_points(c, 12, rng)
    nn, nl = len(tree.nodes), c.n_lights
    for pi, ni in zip(p, n):
        P = np.tile(pi.astype(np.float32), (nn, 1))
        N = np.tile(ni.astype(np.float32), (nn, 1))
        got = kmod.t_node_importance(bn, np.arange(nn, dtype=np.uint32), P, N, _result="numpy")
        ref = importance_all(tree.nodes, pi.astype(np.float32), ni.astype(np.float32))
        assert np.allclose(got, ref, rtol=2e-4, atol=1e-5 * ref.max())
        Pl, Nl = np.tile(pi.astype(np.float32), (nl, 1)), np.tile(ni.astype(np.float32), (nl, 1))
        got = kmod.t_tree_pmf(bn, bt, bl, np.arange(nl, dtype=np.uint32), Pl, Nl, _result="numpy")
        ref = tree_pmf_all(tree, pi.astype(np.float32), ni.astype(np.float32))
        assert np.allclose(got, ref, rtol=2e-3, atol=1e-6)


def test_gpu_sample_is_the_inverse_of_the_pmf(tree_and_scene, device, kmod):
    """u stratifié : la descente (u réutilisé) découpe [0, 1) en intervalles de longueur pmf,
    un par source : fréquences = pmf à 1/N près ; la pmf rendue au tirage = tree_pmf."""
    tree, c = tree_and_scene
    bn, bt, bl = _tree_buffers(device, tree, c)
    rng = np.random.default_rng(4)
    p, n = _random_points(c, 24, rng)
    N = 1 << 17
    u = ((np.arange(N) + 0.5) / N).astype(np.float32)
    checked = 0
    for pi, ni in zip(p[16:], n[16:]):                          # normales non nulles
        P = np.tile(pi.astype(np.float32), (N, 1))
        Nn = np.tile(ni.astype(np.float32), (N, 1))
        out = kmod.t_tree_sample(bn, bt, bl, int(c.n_lights), P, Nn, u, _result="numpy")
        light, pmf = out[:, 0].astype(np.int64), out[:, 1]
        if pmf.max() == 0.0:
            continue
        checked += 1
        assert (pmf > 0).all()
        again = kmod.t_tree_pmf(bn, bt, bl, light.astype(np.uint32), P, Nn, _result="numpy")
        assert np.allclose(pmf, again, rtol=1e-5, atol=0)
        ref = tree_pmf_all(tree, pi.astype(np.float32), ni.astype(np.float32))
        freq = np.bincount(light, minlength=c.n_lights) / N
        assert np.abs(freq - ref).max() <= 2.0 / N + 2e-3 * ref.max()
    assert checked >= 4


@pytest.mark.parametrize("leaf", [1, 4])
def test_tree_quad_light_exact(leaf):
    """Carré source → plan diffus (quadrature indépendante de test_lights), choix par l'arbre.
    Deux sources puissantes qui ne comptent pas : un carré tourné vers +z au-dessus (cône) et une
    sphère SOUS le sol (horizon : sa pmf ne dépend que de la normale d'importance ; la MIS doit
    prendre la même normale que le tirage). Le carré source est un maillage de 3 triangles
    d'aires inégales (0,5, 1,5, 2 a²) : avec leaf = 4, ils partagent une feuille (choix ∝
    puissance dans la feuille)."""
    import math
    from pathtracer import Light, Mesh, Renderer, Scene, Sphere, quad
    from test_lights import _irradiance_from_square, floor
    from conftest import assert_close
    rho, Le, h, a = 0.8, 2.0, 1.5, 0.75
    s = Scene(background=0.0).add(*floor(rho))
    v = [(-a, -a, h), (a, -a, h), (a, a, h), (-a, a, h), (-0.5 * a, -a, h)]
    s.add(Mesh(v, [(0, 3, 4), (4, 2, 1), (4, 3, 2)]), Light(Le))                 # normale −z
    s.add(quad((-a, -a, h + 3.0), (2 * a, 0, 0), (0, 2 * a, 0)), Light(50.0))   # vers +z : jamais vue du sol
    s.add(Sphere((0.5, 0.0, -1.0), 0.3), Light(20.0))                            # sous le sol (100 × 100)
    o = np.array([2.5, 0.3, 0.8])
    r = Renderer(s, max_depth=64, light_sampler="tree", light_tree_leaf=leaf)
    if leaf > 1:
        assert r.light_tree.nodes["count"].max() == 3
    assert_close(*r.probe(o, -o, 200_000, seed=1).mean(), rho / math.pi * Le * _irradiance_from_square(h, a), tol=1e-4)


@pytest.mark.parametrize("case", ["deux_sources", "verre_rugueux"])
def test_tree_nee_is_unbiased(case):
    """NEE par l'arbre + MIS (normale d'importance du sommet précédent) = chemins sans NEE ;
    verre rugueux : NEE depuis l'intérieur de la boule (normale d'importance côté air)."""
    import math
    from pathtracer import GLASSES, Dielectric, Renderer
    from test_lights import RAYS, glass_scene, two_lights
    if case == "deux_sources":
        s = two_lights("AB")
        rays = [((3.0, 0.0, 1.0), (0, 0, 0)), ((-2.0, 1.0, 2.0), (-0.5, -0.2, 0))]
    else:
        s = glass_scene(Dielectric(GLASSES["N-BK7"], roughness=0.3))
        rays = RAYS[:2]
    for o, t in rays:
        d = np.subtract(t, o)
        m1, e1 = Renderer(s, max_depth=64, light_sampler="tree").probe(o, d, 300_000, seed=7).mean()
        m0, e0 = Renderer(s, max_depth=64, use_nee=False).probe(o, d, 1_000_000, seed=8).mean()
        assert abs(m0 - m1) <= 4 * math.hypot(e0, e1) + 1e-9, (o, m0, m1, e0, e1)
