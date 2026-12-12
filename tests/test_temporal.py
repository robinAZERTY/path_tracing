"""Régime temporel du visualiseur (itération 3, pathtracer/temporal.py, shaders/temporal.slang).

Tests exacts :
- caméra immobile, sans plafond ni filtre : l'historique est l'accumulation, au bit près ;
- à l'arrêt, l'accumulation exacte ne contient que les échantillons d'après l'arrêt : elle
  est identique au bit près au rendu `Renderer.render` de la même graine ;
- reprojection : un champ LINÉAIRE des coordonnées de pixel, mis dans l'historique, ressort
  exactement interpolé (la lecture bilinéaire est exacte sur un champ linéaire) au pixel où
  la caméra précédente voyait le point ; rotation pure : historique valide sauf au bord entrant ;
- rejet : matériau, normale ou plan différents dans le G-buffer précédent → historique oublié ;
- filtre à trous sur une image constante : sortie = entrée (poids normalisés).

À travers le verre (étape 2) :
- point vu dans un miroir plan et à travers une lame de verre à faces parallèles = point
  analytique (réflexion ; Snell aller et retour) ;
- historique retrouvé (champ linéaire des coordonnées, lecture bilinéaire après l'affinage
  sous-pixel) = position où la caméra précédente voit le même point, calculée par Newton sur
  le point vu ANALYTIQUE (miroir : recoupée par la projection de l'image miroir) : < 0,03 px
  quand ses 4 voisins bilinéaires sont sur la même chaîne, < 1 px au bord de la chaîne
  (voisins rejetés) ; la reprojection de la surface seule tombe à plus de 2 pixels (médiane,
  miroir) ;
- clé différente dans le G-buffer précédent → historique oublié ;
- pixels non spéculaires : mêmes bits avec ou sans le suivi de la chaîne.
"""
import numpy as np
import pytest

from pathtracer import Camera, Dielectric, Lambertian, Light, Mirror, Renderer, Scene, Sphere, quad
from pathtracer.temporal import TemporalFilter

W, H = 64, 48
BIG = 1e6                       # échantillons fictifs de l'historique injecté


def plane_scene():
    """Grand sol diffus (un seul matériau) éclairé par une sphère : remplit l'image."""
    s = Scene(background=0.0)
    s.add(quad((-50, 0, -50), (0, 0, 100), (100, 0, 0)), Lambertian(0.5))
    s.add(Sphere((0.0, 30.0, 0.0), 3.0), Light(2.0))
    return s


CAM_A = Camera((0.3, 2.0, -3.0), (0.1, 0.0, 1.0), fov_y_deg=40)
CAM_B = Camera((0.45, 2.1, -2.9), (0.2, 0.05, 1.1), fov_y_deg=40)          # translation + rotation


def frames(tf, cams, spp, moving):
    r = tf.r
    for cam in cams:
        enc = r.device.create_command_encoder()
        enc = tf.step(enc, cam, spp, moving)
        r.device.submit_command_buffer(enc.finish())
    r.device.wait()


def project(cam, pts, w, h):
    """Coordonnées continues (centre du pixel k en k) de points monde, même formule que
    temporal.slang (project)."""
    pos, right, up, fwd = cam.basis(w, h)
    v = pts - pos
    z = v @ fwd
    nx = (v @ right) / (right @ right * z)
    ny = (v @ up) / (up @ up * z)
    return (nx + 1) * 0.5 * w - 0.5, (1 - ny) * 0.5 * h - 0.5


def inject(tf, name, values):
    """Écrit `values` (H, W, 4) dans la texture `name` de la DERNIÈRE image (lue comme
    « précédente » par l'image suivante)."""
    last = 1 - tf.cur
    tex = {"hist": tf.hist, "gnrm": tf.gnrm, "gpos": tf.gpos, "mom": tf.mom, "vnrm": tf.vnrm}[name][last]
    tex.copy_from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    tf.r.device.wait()


# ---------------------------------------------------------------------------------------
def test_render_target_default_same_bits():
    a = Renderer(plane_scene(), CAM_A, W, H, seed=3)
    b = Renderer(plane_scene(), CAM_A, W, H, seed=3)
    a.render(4)
    b.render(4, target=b.accum)
    assert np.array_equal(a.accum.to_numpy(), b.accum.to_numpy())


def test_still_history_is_the_accumulation_bit_exact():
    r = Renderer(plane_scene(), CAM_A, W, H, seed=5)
    tf = TemporalFilter(r, n_max=None, spatial=None)
    frames(tf, [CAM_A] * 6, 2, moving=False)
    hist = tf.hist[1 - tf.cur].to_numpy()
    assert np.array_equal(hist, r.accum.to_numpy())
    assert np.all(hist[..., 3] == 12)


def test_exact_accumulation_after_motion_matches_plain_render():
    """Mouvement puis arrêt : l'accumulation exacte = rendu ordinaire de la graine d'après
    l'arrêt (aucun échantillon d'avant l'arrêt), au bit près."""
    r = Renderer(plane_scene(), CAM_A, W, H, seed=7)
    tf = TemporalFilter(r, spatial="atrous")
    frames(tf, [CAM_B, CAM_A, CAM_B], 2, moving=True)
    frames(tf, [CAM_A] * 5, 2, moving=False)
    ref = Renderer(plane_scene(), CAM_A, W, H, seed=8)            # graine + 1 à l'arrêt
    for _ in range(5):
        ref.render(2, chunk=2)
    assert r.sample_count == ref.sample_count == 10
    assert np.array_equal(r.accum.to_numpy(), ref.accum.to_numpy())


def test_reprojection_of_a_linear_field_is_exact():
    r = Renderer(plane_scene(), CAM_A, W, H, seed=9)
    tf = TemporalFilter(r, n_max=None, spatial=None)
    frames(tf, [CAM_A], 1, moving=True)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    inject(tf, "hist", np.stack([xx * BIG, yy * BIG, np.full_like(xx, BIG), np.full_like(xx, BIG)], -1))
    frames(tf, [CAM_B], 1, moving=True)
    h = tf.read("hist")
    gpos = tf.read("gpos")
    assert np.all(gpos[..., 3] > 0), "le sol doit remplir l'image"
    ex, ey = project(CAM_A, gpos[..., :3], W, H)
    inside = (ex >= 0) & (ex <= W - 1) & (ey >= 0) & (ey <= H - 1)
    assert inside.mean() > 0.6
    n = h[..., 3]
    assert np.allclose(n[inside], BIG + 1, rtol=1e-6)        # float32 : ulp de 1e6 = 0,0625
    # la contribution de l'image courante (1 échantillon sur 1e6+1) est sous 1e-5 pixel
    assert np.abs(h[..., 0] / n - ex)[inside].max() < 2e-3
    assert np.abs(h[..., 1] / n - ey)[inside].max() < 2e-3


def test_pure_rotation_keeps_history_except_entering_border():
    r = Renderer(plane_scene(), CAM_A, W, H, seed=10)
    tf = TemporalFilter(r, n_max=None, spatial=None)
    cam_r = Camera(CAM_A.position, (0.45, 0.0, 1.0), fov_y_deg=40)             # lacet seul
    frames(tf, [CAM_A], 1, moving=True)
    inject(tf, "hist", np.concatenate([np.zeros((H, W, 3)), np.full((H, W, 1), BIG)], -1))
    frames(tf, [cam_r], 1, moving=True)
    n = tf.read("hist")[..., 3]
    ex, ey = project(CAM_A, tf.read("gpos")[..., :3], W, H)
    seen = (ex >= 0) & (ex <= W - 1) & (ey >= 0) & (ey <= H - 1)
    unseen = (ex < -1) | (ex > W) | (ey < -1) | (ey > H)
    assert seen.mean() > 0.5 and unseen.any()
    assert np.allclose(n[seen], BIG + 1, rtol=1e-6)
    assert np.all(n[unseen] == 1)


@pytest.mark.parametrize("what", ["material", "normal", "plane"])
def test_history_rejected_when_surface_differs(what):
    r = Renderer(plane_scene(), CAM_A, W, H, seed=12)
    tf = TemporalFilter(r, n_max=None, spatial=None)
    frames(tf, [CAM_A] * 3, 1, moving=False)                 # historique : 3 échantillons
    last = 1 - tf.cur
    region = (slice(10, 30), slice(20, 40))
    if what == "material":
        g = tf.gnrm[last].to_numpy().copy()
        g[region + (3,)] += 1.0                              # autre n° de matériau
        inject(tf, "gnrm", g)
    elif what == "normal":
        g = tf.gnrm[last].to_numpy().copy()
        g[region + (slice(0, 3),)] = (1.0, 0.0, 0.0)          # normale à 90°
        inject(tf, "gnrm", g)
    else:
        g = tf.gpos[last].to_numpy().copy()
        g[region + (1,)] += 0.5                              # 0,5 au-dessus du sol (t ≈ 3 à 6)
        inject(tf, "gpos", g)
    frames(tf, [CAM_A], 1, moving=False)
    n = tf.read("hist")[..., 3]
    mask = np.zeros((H, W), bool)
    mask[region] = True
    assert np.all(n[mask] == 1)
    assert np.all(n[~mask] == 4)


def test_cap_limits_history_while_moving():
    r = Renderer(plane_scene(), CAM_A, W, H, seed=13)
    tf = TemporalFilter(r, n_max=4, spatial=None)
    frames(tf, [CAM_A] * 10, 2, moving=True)                  # caméra fixe mais « en mouvement »
    n = tf.read("hist")[..., 3]
    assert np.allclose(n, 8.0, rtol=1e-6)                     # 4 images × 2 spp
    assert np.allclose(tf.read("mom")[..., 2], 4.0, rtol=1e-6)


def test_atrous_preserves_a_constant_image():
    s = plane_scene()
    s.add(Sphere((0.2, 0.5, 1.0), 0.5), Lambertian(0.8))      # bords, autre matériau
    r = Renderer(s, CAM_A, W, H, seed=14)
    tf = TemporalFilter(r, spatial=None)
    frames(tf, [CAM_A], 1, moving=True)
    c = np.zeros((H, W, 4), np.float32)
    c[..., :3] = (0.3, 0.5, 0.7)
    c[..., 3] = 0.01
    tf.col.copy_from_numpy(c)
    tf.cur = 1 - tf.cur                                       # G-buffer de la dernière image
    enc = r.device.create_command_encoder()
    tf._atrous(enc, CAM_A)
    r.device.submit_command_buffer(enc.finish())
    r.device.wait()
    out = tf.filtered.to_numpy()[..., :3].astype(np.float64)
    assert np.abs(out / c[..., :3] - 1).max() < 1e-6


def test_gbuffer_points_lie_on_the_plane_and_face_the_camera():
    r = Renderer(plane_scene(), CAM_A, W, H, seed=15)
    tf = TemporalFilter(r, spatial=None)
    frames(tf, [CAM_A], 1, moving=True)
    gpos, gnrm = tf.read("gpos"), tf.read("gnrm")
    assert np.abs(gpos[..., 1]).max() < 1e-5
    assert np.allclose(gnrm[..., :3], (0.0, 1.0, 0.0), atol=1e-6)
    ex, ey = project(CAM_A, gpos[..., :3], W, H)              # chaque point retombe sur son pixel
    yy, xx = np.mgrid[0:H, 0:W]
    assert np.abs(ex - xx).max() < 1e-3 and np.abs(ey - yy).max() < 1e-3


# ---------------------------------------------------------------------------------------
# À travers le verre (étape 2)
# ---------------------------------------------------------------------------------------
WALL_Z = 6.0
SLAB = (0.2, 0.3)               # lame de verre : faces y = 0,2 et y = 0,3
N_GLASS = 1.5


def mirror_scene():
    """Sol miroir (matériau 0), mur diffus z = 6 (matériau 1) vu dans le miroir."""
    s = Scene(background=0.0)
    s.add(quad((-50, 0, -50), (0, 0, 100), (100, 0, 0)), Mirror(1.0))
    s.add(quad((-50, -50, WALL_Z), (100, 0, 0), (0, 100, 0)), Lambertian(0.5))
    s.add(Sphere((0.0, 30.0, 0.0), 3.0), Light(2.0))
    return s


def slab_scene():
    """Sol diffus (matériau 0) sous une lame de verre d'indice 1,5 (matériau 1)."""
    s = Scene(background=0.0)
    s.add(quad((-50, 0, -50), (0, 0, 100), (100, 0, 0)), Lambertian(0.5))
    glass = Dielectric(N_GLASS)
    s.add(quad((-50, SLAB[1], -50), (0, 0, 100), (100, 0, 0)), glass)        # normale +y
    s.add(quad((-50, SLAB[0], -50), (100, 0, 0), (0, 0, 100)), glass)        # normale −y
    s.add(Sphere((0.0, 30.0, 0.0), 3.0), Light(2.0))
    return s


MIRROR_KEY = 1 + 256 * 1                    # mur, 1 interface réfléchie
SLAB_KEY = 0 + 256 * (2 + 16 * 0b11)        # sol, 2 interfaces transmises
CAM_GA = Camera((0.3, 1.0, -3.0), (0.1, 0.4, 1.0), fov_y_deg=40)
CAM_GB = Camera((0.45, 1.05, -2.95), (0.15, 0.42, 1.0), fov_y_deg=40)
CAM_SA = Camera((0.2, 1.6, -1.5), (0.0, 0.0, 0.5), fov_y_deg=40)
CAM_SB = Camera((0.3, 1.65, -1.45), (0.05, 0.0, 0.55), fov_y_deg=40)


def pixel_rays(cam, w, h, xx=None, yy=None):
    """Rayons du G-buffer (centre des pixels, ou coordonnées continues xx, yy) : origine,
    directions unitaires (..., 3)."""
    pos, right, up, fwd = cam.basis(w, h)
    if xx is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    nx = 2 * (xx + 0.5) / w - 1
    ny = 1 - 2 * (yy + 0.5) / h
    d = fwd + nx[..., None] * right + ny[..., None] * up
    return np.asarray(pos, float), d / np.linalg.norm(d, axis=-1, keepdims=True)


def seen_mirror(cam, xx=None, yy=None):
    """Point du mur vu dans le miroir y = 0 (réflexion), longueur du trajet."""
    o, d = pixel_rays(cam, W, H, xx, yy)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = -o[1] / d[..., 1]
        p0 = o + t0[..., None] * d
        dr = d * (1, -1, 1)
        t1 = (WALL_Z - p0[..., 2]) / dr[..., 2]
    return p0 + t1[..., None] * dr, t0 + t1


def seen_slab(cam, xx=None, yy=None):
    """Point du sol vu à travers la lame : Snell à l'entrée, sortie parallèle au rayon."""
    o, d = pixel_rays(cam, W, H, xx, yy)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (SLAB[1] - o[1]) / d[..., 1]
        p1 = o + t0[..., None] * d
        eta = 1 / N_GLASS
        cos_i = -d[..., 1]
        cos_t = np.sqrt(1 - eta ** 2 * (1 - cos_i ** 2))
        dt = eta * d + (eta * cos_i - cos_t)[..., None] * np.array([0.0, 1.0, 0.0])
        t1 = (SLAB[0] - SLAB[1]) / dt[..., 1]
        p2 = p1 + t1[..., None] * dt
        t2 = -SLAB[0] / d[..., 1]
    return p2 + t2[..., None] * d, t0 + t1 + t2


def true_position(seen, cam, target, x, y, iterations=6):
    """Position continue (x, y) où `cam` voit le point analytique `target` (N, 3) : Newton
    (jacobien par différences finies, moindres carrés 3 × 2)."""
    x, y = x.astype(np.float64).copy(), y.astype(np.float64).copy()
    e = 1e-3
    for _ in range(iterations):
        p0 = seen(cam, x, y)[0]
        jx = (seen(cam, x + e, y)[0] - p0) / e
        jy = (seen(cam, x, y + e)[0] - p0) / e
        r = target - p0
        a00, a01, a11 = (jx * jx).sum(-1), (jx * jy).sum(-1), (jy * jy).sum(-1)
        b0, b1 = (jx * r).sum(-1), (jy * r).sum(-1)
        det = a00 * a11 - a01 ** 2
        x += (a11 * b0 - a01 * b1) / det
        y += (a00 * b1 - a01 * b0) / det
    return x, y


def glass_step(scene_fn, cam_a, cam_b, seed, through_glass=True):
    """Image A, champ linéaire des coordonnées injecté dans l'historique, image B ;
    renvoie le filtre et la clé du G-buffer de A."""
    r = Renderer(scene_fn(), cam_a, W, H, seed=seed)
    tf = TemporalFilter(r, n_max=None, spatial=None, through_glass=through_glass)
    frames(tf, [cam_a], 1, moving=True)
    key_a = tf.read("vnrm")[..., 3]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    inject(tf, "hist", np.stack([xx * BIG, yy * BIG, np.full_like(xx, BIG), np.full_like(xx, BIG)], -1))
    frames(tf, [cam_b], 1, moving=True)
    return tf, key_a


@pytest.mark.parametrize("case", ["miroir", "lame"])
def test_history_through_glass_follows_the_seen_point(case):
    scene_fn, seen, key, cam_a, cam_b = {
        "miroir": (mirror_scene, seen_mirror, MIRROR_KEY, CAM_GA, CAM_GB),
        "lame": (slab_scene, seen_slab, SLAB_KEY, CAM_SA, CAM_SB)}[case]
    tf, key_a = glass_step(scene_fn, cam_a, cam_b, seed=21)
    vp, vn = tf.read("vpos"), tf.read("vnrm")
    chain = vn[..., 3] == key
    assert chain.mean() > 0.3
    # point vu = point analytique
    p_b, len_b = seen(cam_b)
    assert np.abs(vp[..., :3] - p_b)[chain].max() < 2e-3
    assert np.abs(vp[..., 3] - len_b)[chain].max() < 2e-3
    # historique retrouvé : position continue (hx, hy) dans l'image A
    h = tf.read("hist")
    n = h[..., 3]
    found = chain & (n > BIG / 2)
    assert found.sum() > 0.9 * chain.sum()
    hx, hy = h[..., 0] / n, h[..., 1] / n
    # position vraie dans A (Newton sur le point vu analytique), départ : position trouvée
    tx, ty = np.full((H, W), np.nan), np.full((H, W), np.nan)
    tx[found], ty[found] = true_position(seen, cam_a, vp[..., :3][found], hx[found], hy[found])
    # pixels dont les 4 voisins bilinéaires de la position vraie sont dans A, sur la chaîne
    inside = found & (tx >= 0) & (tx <= W - 1) & (ty >= 0) & (ty <= H - 1)
    x0 = np.clip(np.floor(np.nan_to_num(tx)), 0, W - 2).astype(int)
    y0 = np.clip(np.floor(np.nan_to_num(ty)), 0, H - 2).astype(int)
    interior = inside.copy()
    for dy in (0, 1):
        for dx in (0, 1):
            interior &= key_a[y0 + dy, x0 + dx] == key
    assert interior.sum() > 0.8 * chain.sum()
    err = np.hypot(hx - tx, hy - ty)
    assert err[interior].max() < 0.03                         # affinage au 1er ordre (lame : 0,012 px)
    assert err[inside].max() < 1.0                            # bord de la chaîne
    if case == "miroir":
        # contrôle indépendant de Newton : projection de l'image miroir dans A ; tout point vu
        # dans le champ de A est retrouvé ; la surface seule (étape 1) en tombe loin
        ex, ey = project(cam_a, vp[..., :3] * (1, -1, 1), W, H)
        in_a = chain & (ex >= 0) & (ex <= W - 1) & (ey >= 0) & (ey <= H - 1)
        assert np.all(found[in_a])
        assert np.abs(np.hypot(tx - ex, ty - ey)[found]).max() < 1e-3
        sx, sy = project(cam_a, tf.read("gpos")[..., :3], W, H)
        assert np.median(np.hypot(sx - ex, sy - ey)[in_a]) > 2.0


def test_history_through_glass_rejected_when_key_differs():
    """Clé changée (une interface de plus) dans la moitié gauche du G-buffer précédent :
    les pixels qui y retrouvaient leur historique le perdent, les autres le gardent."""
    r = Renderer(mirror_scene(), CAM_GA, W, H, seed=22)
    tf = TemporalFilter(r, n_max=None, spatial=None)
    frames(tf, [CAM_GA], 1, moving=True)
    last = 1 - tf.cur
    g = tf.vnrm[last].to_numpy().copy()
    left = np.zeros((H, W), bool)
    left[:, : W // 2] = True
    g[..., 3][left & (g[..., 3] == MIRROR_KEY)] += 256.0
    inject(tf, "vnrm", g)
    inject(tf, "hist", np.concatenate([np.zeros((H, W, 3)), np.full((H, W, 1), BIG)], -1))
    frames(tf, [CAM_GB], 1, moving=True)
    vp, vn = tf.read("vpos"), tf.read("vnrm")
    chain = vn[..., 3] == MIRROR_KEY
    ex, ey = project(CAM_GA, vp[..., :3] * (1, -1, 1), W, H)
    in_y = (ey >= 0) & (ey <= H - 1)
    gone = chain & in_y & (ex >= 0) & (ex < W // 2 - 1.5)
    kept = chain & in_y & (ex > W // 2 + 0.5) & (ex <= W - 1)
    assert gone.sum() > 100 and kept.sum() > 100
    n = tf.read("hist")[..., 3]
    assert np.all(n[gone] == 1)
    assert np.all(n[kept] > BIG / 2)


def test_non_specular_pixels_unchanged_by_glass_tracking():
    """Mêmes images avec et sans suivi de la chaîne : historique identique au bit près hors des
    pixels dont le premier impact est spéculaire ; filtre à trous : mêmes bits sur ces pixels
    à entrée égale, sur UNE itération (la variance lissée en 3 × 3, comme à l'étape 1, ignore
    les matériaux : dès l'itération suivante, celle des pixels du miroir, qui change avec le
    suivi, déborde sur leurs voisins)."""
    tfs = []
    for tg in (False, True):
        r = Renderer(mirror_scene(), CAM_GA, W, H, seed=23)
        tf = TemporalFilter(r, n_max=8, spatial=None, through_glass=tg)
        frames(tf, [CAM_GA, CAM_GB, CAM_GA, CAM_GB], 1, moving=True)
        tfs.append(tf)
    g0, g1 = (tf.read("gnrm")[..., 3] for tf in tfs)
    k0, k1 = (tf.read("vnrm")[..., 3] for tf in tfs)
    assert np.array_equal(g0, g1)
    assert np.array_equal(k0, g0)                                     # sans suivi : clé = matériau
    diffuse = g0 == 1
    assert diffuse.mean() > 0.3 and (k1 != g1).mean() > 0.3          # les deux cas présents
    h0, h1 = (tf.read("hist") for tf in tfs)
    assert np.array_equal(h0[diffuse], h1[diffuse])
    col = tfs[0].col.to_numpy()
    out = []
    for tf in tfs:
        tf.col.copy_from_numpy(col)
        tf.cur = 1 - tf.cur                                           # G-buffer de la dernière image
        tf.iterations = 1
        enc = tf.r.device.create_command_encoder()
        tf._atrous(enc, CAM_GB)
        tf.r.device.submit_command_buffer(enc.finish())
        tf.r.device.wait()
        out.append(tf.filtered.to_numpy())
    assert np.array_equal(out[0][diffuse], out[1][diffuse])
    assert not np.array_equal(out[0][~diffuse], out[1][~diffuse])    # le miroir, lui, change
