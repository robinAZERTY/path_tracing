"""Références indépendantes du noyau (numpy, float64), réécrites depuis les formes publiées.
Microfacettes : Walter, Marschner, Li, Torrance (EGSR 2007) ; normales visibles : Heitz
(JCGT 2018). Repris de l'ancien tests/test_rough.py."""
import math

import numpy as np


def ref_fresnel_sp(c, n_i, n_t):
    """(|rs|², |rp|²) pour un cosinus incident c > 0, de n_i vers n_t (1 en réflexion totale)."""
    c = np.asarray(c, dtype=float)
    s2 = (n_i / n_t) ** 2 * (1 - c * c)
    ct = np.sqrt(np.clip(1 - s2, 0, None))
    rs = (n_i * c - n_t * ct) / (n_i * c + n_t * ct)
    rp = (n_t * c - n_i * ct) / (n_t * c + n_i * ct)
    tir = s2 >= 1
    return np.where(tir, 1.0, rs * rs), np.where(tir, 1.0, rp * rp)


def ref_fresnel(c, n_i, n_t):
    rs2, rp2 = ref_fresnel_sp(c, n_i, n_t)
    return 0.5 * (rs2 + rp2)


def ref_D(c, a):
    """Éq. 33 : α² χ⁺(cos) / (π cos⁴ (α² + tan²)²)."""
    c = np.asarray(c, dtype=float)
    cc = np.where(c > 0, c, 1.0)
    t2 = (1 - cc * cc) / (cc * cc)
    return np.where(c > 0, a * a / (np.pi * cc ** 4 * (a * a + t2) ** 2), 0.0)


def ref_G1(c, a):
    """Éq. 34 (sans χ⁺) : 2 / (1 + √(1 + α² tan²θ))."""
    c2 = np.asarray(c, dtype=float) ** 2
    return 2.0 / (1.0 + np.sqrt(1.0 + a * a * (1 - c2) / np.where(c2 > 0, c2, 1e-300)))


def ref_bsdf(wo, wi, n_o, n_t, a):
    """(f, pdf) du diélectrique rugueux pour des tableaux (..., 3) locaux, wo.z > 0 (côté n_o).
    Réflexion : h_r ∝ wo + wi ; f = F G D / (4 |wo.n||wi.n|) (éq. 20) ; pdf = Dv/(4 wo.h).
    Transmission : h_t ∝ −(n_o wo + n_t wi) (éq. 16) ; f = |wo.h||wi.h|/(|wo.n||wi.n|)
    · n_t² (1 − F) G D / (n_o wo.h + n_t wi.h)² (éq. 21) ; pdf = Dv n_t² |wi.h| /
    (n_o wo.h + n_t wi.h)² (1 − F) (éq. 17). Dv = G1(wo) (wo.h) D(h) / wo.z (Heitz 2018)."""
    wo = np.asarray(wo, dtype=float)
    wi = np.asarray(wi, dtype=float)
    refl = wi[..., 2] > 0
    hr = wo + wi
    ht = -(n_o * wo + n_t * wi)
    h = np.where(refl[..., None], hr, ht)
    h = h / np.linalg.norm(h, axis=-1, keepdims=True)
    h = np.where(h[..., 2:3] < 0, -h, h)
    oh = np.sum(wo * h, -1)
    ih = np.sum(wi * h, -1)
    on, inn = wo[..., 2], wi[..., 2]
    valid = (oh > 0) & np.where(refl, ih > 0, ih < 0)
    F = ref_fresnel(np.clip(oh, 1e-12, 1), n_o, n_t)
    D = ref_D(h[..., 2], a)
    G = ref_G1(on, a) * ref_G1(inn, a)
    Dv = ref_G1(on, a) * np.clip(oh, 0, None) * D / on
    with np.errstate(divide="ignore", invalid="ignore"):
        den = (n_o * oh + n_t * ih) ** 2
        fr = F * G * D / (4 * np.abs(on * inn))
        pr = Dv * F / (4 * np.abs(oh))
        ft = np.abs(oh * ih) / np.abs(on * inn) * n_t ** 2 * (1 - F) * G * D / den
        pt = Dv * n_t ** 2 * np.abs(ih) / den * (1 - F)
    f = np.where(valid, np.where(refl, fr, ft), 0.0)
    p = np.where(valid, np.where(refl, pr, pt), 0.0)
    return np.nan_to_num(f), np.nan_to_num(p)


def ref_mirror(wo, wi, a):
    """(f, pdf) du miroir rugueux (réflectance 1) : f = D G / (4 cos_o cos_i), pdf = Dv/(4 wo.h)."""
    wo = np.asarray(wo, dtype=float)
    wi = np.asarray(wi, dtype=float)
    h = wo + wi
    h = h / np.linalg.norm(h, axis=-1, keepdims=True)
    oh = np.sum(wo * h, -1)
    on, inn = wo[..., 2], wi[..., 2]
    valid = (on > 0) & (inn > 0)
    D = ref_D(h[..., 2], a)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = D * ref_G1(on, a) * ref_G1(inn, a) / (4 * on * inn)
        p = ref_G1(on, a) * oh * D / on / (4 * oh)
    return np.nan_to_num(np.where(valid, f, 0.0)), np.nan_to_num(np.where(valid, p, 0.0))


def ref_albedo(cos_o, n_o, n_t, a, nu=3000, nphi=720):
    """∫ (f_R + f_T)|cos_i| dω_i par quadrature, chaque lobe intégré dans un repère polaire
    centré sur sa direction spéculaire (ψ = π u², resserré au centre) : indépendant du tirage."""
    so = math.sqrt(1 - cos_o * cos_o)
    wo = np.array([so, 0.0, cos_o])
    total = 0.0
    s2 = (n_o / n_t) ** 2 * so * so
    centers = [np.array([-so, 0.0, cos_o])]
    centers.append(np.array([-so * n_o / n_t, 0.0, -math.sqrt(1 - s2)]) if s2 < 1 else np.array([0.0, 0.0, -1.0]))
    u = (np.arange(nu) + 0.5) / nu
    psi = np.pi * u * u
    dpsi = 2 * np.pi * u / nu
    phi = (np.arange(nphi) + 0.5) / nphi * 2 * np.pi
    P, PH = np.meshgrid(psi, phi, indexing="ij")
    W = (np.sin(P) * dpsi[:, None]) * (2 * np.pi / nphi)
    for k, c in enumerate(centers):
        t = np.cross(c, [0.0, 1.0, 0.0])
        t /= np.linalg.norm(t)
        b = np.cross(c, t)
        d = (np.cos(P)[..., None] * c + (np.sin(P) * np.cos(PH))[..., None] * t
             + (np.sin(P) * np.sin(PH))[..., None] * b)
        f, _ = ref_bsdf(np.broadcast_to(wo, d.shape), d, n_o, n_t, a)
        lobe = (d[..., 2] > 0) if k == 0 else (d[..., 2] < 0)
        total += np.sum(np.where(lobe, f * np.abs(d[..., 2]), 0.0) * W)
    return total


def ref_mirror_albedo(cos_o, a, nu=3000, nphi=720):
    """∫ f_R |cos_i| dω_i du miroir rugueux (réflectance 1), même quadrature."""
    so = math.sqrt(1 - cos_o * cos_o)
    wo = np.array([so, 0.0, cos_o])
    c = np.array([-so, 0.0, cos_o])
    u = (np.arange(nu) + 0.5) / nu
    psi = np.pi * u * u
    dpsi = 2 * np.pi * u / nu
    phi = (np.arange(nphi) + 0.5) / nphi * 2 * np.pi
    P, PH = np.meshgrid(psi, phi, indexing="ij")
    W = (np.sin(P) * dpsi[:, None]) * (2 * np.pi / nphi)
    t = np.cross(c, [0.0, 1.0, 0.0])
    t /= np.linalg.norm(t)
    b = np.cross(c, t)
    d = (np.cos(P)[..., None] * c + (np.sin(P) * np.cos(PH))[..., None] * t
         + (np.sin(P) * np.sin(PH))[..., None] * b)
    f, _ = ref_mirror(np.broadcast_to(wo, d.shape), d, a)
    return float(np.sum(f * np.clip(d[..., 2], 0, None) * W))


def local_dir(theta, phi):
    return np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])


def sphere_histogram(dirs, nz=40, nphi=24):
    """Effectifs par case d'angle solide égal (nz cases en z × nphi en φ)."""
    z = np.clip(dirs[:, 2], -1, 1 - 1e-12)
    ph = np.mod(np.arctan2(dirs[:, 1], dirs[:, 0]), 2 * np.pi)
    obs = np.zeros((nz, nphi))
    np.add.at(obs, (np.minimum(((z + 1) / 2 * nz).astype(int), nz - 1),
                    np.minimum((ph / (2 * np.pi) * nphi).astype(int), nphi - 1)), 1)
    return obs


def expected_histogram(pdf_fn, n, nz=40, nphi=24, q=12):
    """N ∫_case pdf dω (quadrature q × q par case) pour la grille de sphere_histogram."""
    zz = -1 + (np.arange(nz * q) + 0.5) * 2 / (nz * q)
    pp = (np.arange(nphi * q) + 0.5) * 2 * np.pi / (nphi * q)
    Z, P = np.meshgrid(zz, pp, indexing="ij")
    s = np.sqrt(1 - Z * Z)
    wi = np.stack([s * np.cos(P), s * np.sin(P), Z], -1)
    cell = (2 / (nz * q)) * (2 * np.pi / (nphi * q))
    return (pdf_fn(wi) * cell).reshape(nz, q, nphi, q).sum(axis=(1, 3)) * n


# ---------------------------------------------------------------------------
# Milieux (phase 4)
# ---------------------------------------------------------------------------
def ref_hg(c, g):
    """Henyey-Greenstein (ApJ 93, 70, 1941), forme de pbrt-v4 §11.3.1 ; c = cos de l'angle
    entre directions de propagation (g > 0 : vers l'avant)."""
    c = np.asarray(c, dtype=float)
    den = 1.0 + g * g - 2.0 * g * c
    return (1.0 - g * g) / (4.0 * math.pi * den * np.sqrt(den))


def h_function(omega, n=128, iters=20000, tol=1e-14):
    """Fonction H de Chandrasekhar (diffusion isotrope, *Radiative Transfer*, 1950) par
    itération de 1/H(μ) = √(1−ϖ) + (ϖ/2) ∫ μ' H(μ')/(μ + μ') dμ' sur n points de
    Gauss-Legendre (repris de l'ancien tests/test_media.py)."""
    x, w = np.polynomial.legendre.leggauss(n)
    mu, w = 0.5 * (x + 1), 0.5 * w
    K = mu[None, :] / (mu[:, None] + mu[None, :]) * w[None, :]
    H = np.ones(n)
    for _ in range(iters):
        Hn = 1.0 / (np.sqrt(1 - omega) + 0.5 * omega * K @ H)
        done = np.abs(Hn - H).max() < tol
        H = Hn
        if done:
            break
    return mu, w, H


def semi_infinite_albedo(omega, mu0):
    """Albédo directionnel A(μ0) = 1 − √(1−ϖ) H(μ0) d'un milieu semi-infini isotrope
    d'indice 1 ; sous un ciel uniforme de radiance 1, c'est la radiance réfléchie vers μ0
    (réciprocité)."""
    mu, w, H = h_function(omega)
    h0 = 1.0 / (np.sqrt(1 - omega) + 0.5 * omega * np.sum(w * mu * H / (mu0 + mu)))
    return 1.0 - np.sqrt(1.0 - omega) * h0


def slab_transmitted_radiance(sigma_t, sigma_s, g, mu_v, order, n_y=96, n_mu=192, n_phi=96):
    """Radiance vue à travers une lame d'indice 1 et d'épaisseur 1 posée sur un émetteur
    lambertien plan infini de radiance 1 (fond noir au-dessus), dans une direction de visée
    de cosinus mu_v (vers le bas). order = 0 : transmission directe e^{−σt/μ} ; order = 1 :
    + diffusion simple, exacte (chemins à une seule diffusion) :
      L1 = ∫₀¹ (dy/μ) σs e^{−σt y/μ} ∫∫ p(cos Θ) e^{−σt (1−y)/μ'} dμ' dφ,
    y = profondeur sous la face supérieure, μ' ∈ ]0, 1] cosinus de la direction diffusée
    (vers le bas), cos Θ = sinθ sinθ' cos φ + μ μ'. Quadrature de Gauss-Legendre en y et μ',
    trapèzes (périodiques) en φ."""
    L0 = math.exp(-sigma_t / mu_v)
    if order == 0:
        return L0
    xy, wy = np.polynomial.legendre.leggauss(n_y)
    y, wy = 0.5 * (xy + 1), 0.5 * wy
    xm, wm = np.polynomial.legendre.leggauss(n_mu)
    mp, wm = 0.5 * (xm + 1), 0.5 * wm
    phi = (np.arange(n_phi) + 0.5) * (2 * math.pi / n_phi)
    s_v = math.sqrt(max(0.0, 1 - mu_v * mu_v))
    s_p = np.sqrt(1 - mp * mp)
    cos_t = s_v * s_p[:, None] * np.cos(phi)[None, :] + mu_v * mp[:, None]       # (μ', φ)
    ang = ref_hg(cos_t, g).sum(axis=1) * (2 * math.pi / n_phi)                    # ∫ p dφ (μ')
    att = np.exp(-sigma_t * (1 - y)[:, None] / mp[None, :])                       # (y, μ')
    inner = (att * (ang * wm)[None, :]).sum(axis=1)
    L1 = np.sum(wy * sigma_s * np.exp(-sigma_t * y / mu_v) * inner) / mu_v
    return L0 + L1
