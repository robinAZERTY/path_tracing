// Milieu homogène diffusant à l'intérieur d'un diélectrique (phase 4).
//
// Stockage (pathtracer/materials.py) : un diélectrique portant FLAG_MEDIUM range la poignée de
// σs dans `albedo`, celle de σa dans `emission` et les bits float de g dans `k` (champs
// inutilisés par un diélectrique). Le noyau sans milieu (HAS_MEDIA = false) n'en lit rien.
//
// Fonction de phase de Henyey et Greenstein (ApJ 93, 70, 1941), forme de pbrt-v4 (§11.3.1) :
//   p(θ) = (1 − g²) / (4π (1 + g² − 2 g cos θ)^{3/2}),
// θ étant l'angle entre la direction de propagation incidente et la direction diffusée
// (g > 0 : vers l'avant). Tirage par inversion de la fonction de répartition
//   F(cos θ) = (1 − g²)/(2g) · [1/√(1 + g² − 2g cos θ) − 1/(1 + g)] :
//   cos θ = (1 + g² − ((1 − g²)/(1 − g + 2 g u))²) / (2g).
import common;
import spectrum;
import scene;

static const uint FLAG_MEDIUM = 2;
static const float HG_ISOTROPIC_EPS = 1e-3;     // |g| plus petit : diffusion isotrope (pas de 0/0)

bool has_medium(MaterialData m) { return (m.flags & FLAG_MEDIUM) != 0; }

// Coefficients aux 4 λ du chemin, lus une fois à l'entrée dans le milieu
struct MediumCoeffs
{
    float4 ss;          // σs(λ)
    float4 st;          // σt(λ) = σa + σs
    float g;
};

MediumCoeffs medium_coeffs(SceneData s, MaterialData m, float4 lam)
{
    MediumCoeffs c;
    c.ss = spec_eval(s.spectra, m.albedo, lam);
    c.st = c.ss + spec_eval(s.spectra, m.emission, lam);
    c.g = asfloat(m.k);
    return c;
}

// Densité de la fonction de phase (angle solide) ; cos_t entre les directions de propagation
float hg_eval(float cos_t, float g)
{
    float denom = 1.0 + g * g - 2.0 * g * cos_t;
    return (1.0 - g * g) / (4.0 * PI * denom * sqrt(denom));
}

// cos θ tiré selon HG
float hg_sample_cos(float g, float u)
{
    if (abs(g) < HG_ISOTROPIC_EPS)
        return 1.0 - 2.0 * u;
    float sq = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
    return clamp((1.0 + g * g - sq * sq) / (2.0 * g), -1.0, 1.0);
}

// Nouvelle direction de propagation autour de d (unitaire) ; poids f/pdf = 1
float3 hg_sample(float3 d, float g, float u1, float u2)
{
    float c = hg_sample_cos(g, u1);
    float sn = sqrt(max(0.0, 1.0 - c * c));
    float phi = TWO_PI * u2;
    Frame f = Frame(d);
    return f.to_world(float3(sn * cos(phi), sn * sin(phi), c));
}

// ---------------------------------------------------------------------------
// Variante de MESURE seulement (tools/polar_volume.py, README phase 4) : diffusion de
// Rayleigh (petites particules), fonction de phase p = 3 (1 + cos²θ) / (16π) et matrice de
// Mueller de Rayleigh (Chandrasekhar, *Radiative Transfer*, 1950), dans la base dont l'axe x
// est ⊥ au plan de diffusion (vérifié par tools/polar_volume.py : diffusion simple à 90° →
// lumière entièrement polarisée ⊥ au plan de diffusion) :
//   M = m₀₀ [[1, a, 0, 0], [a, 1, 0, 0], [0, 0, c, 0], [0, 0, 0, c]],
//   a = (1 − cos²θ)/(1 + cos²θ) (lumière diffusée polarisée ⊥ au plan), c = 2 cos θ/(1 + cos²θ).
// PHASE_TEST (constante d'édition de liens, pathtracer/device.py) : 0 = Henyey-Greenstein
// (production, seule valeur utilisée par le moteur), 1 = Rayleigh polarisé, 2 = Rayleigh
// dépolarisé (même fonction de phase, covecteur réduit à r₀).
extern static const uint PHASE_TEST;

// cos θ tiré selon (3/8)(1 + c²) : racine réelle de c³ + 3c − q = 0, q = 8u − 4 (Cardano)
float rayleigh_sample_cos(float u)
{
    float q = 8.0 * u - 4.0;
    float s = sqrt(0.25 * q * q + 1.0);
    float c = sign(0.5 * q + s) * pow(abs(0.5 * q + s), 1.0 / 3.0)
            + sign(0.5 * q - s) * pow(abs(0.5 * q - s), 1.0 / 3.0);
    return clamp(c, -1.0, 1.0);
}

float3 rayleigh_sample(float3 d, float u1, float u2)
{
    float c = rayleigh_sample_cos(u1);
    float sn = sqrt(max(0.0, 1.0 - c * c));
    float phi = TWO_PI * u2;
    Frame f = Frame(d);
    return f.to_world(float3(sn * cos(phi), sn * sin(phi), c));
}
