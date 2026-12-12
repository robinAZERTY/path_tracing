// Spectres : longueurs d'onde « hero » (Wilkie et al., EGSR 2014), tables cuites,
// fonctions colorimétriques CIE 1931 (Wyman, Sloan, Shirley, JCGT 2(2), 2013).
import common;

static const float LAMBDA_MIN = 380.0;
static const float LAMBDA_RANGE = 400.0;
static const uint N_LAMBDA = 4001;           // grille fine : pas de 0,1 nm (pathtracer/spectral.py)

// Spectre cuit : poignée (handle) = début dans le tampon de valeurs | SPEC_FINE ; grille
// régulière sur [380, 780] nm de 401 valeurs (1 nm) ou, avec SPEC_FINE, 4001 (0,1 nm). Les
// spectres lisses sont stockés à 1 nm (1,6 Ko : tient en cache), les autres (raies, données
// fines) à 0,1 nm ; choix fait par pathtracer/scene.py (erreur d'interpolation ≤ 5·10⁻⁴ du
// maximum). La poignée 0 désigne le spectre nul. Pas de table d'index : une lecture dépendante
// de moins par évaluation (mesuré : tools/bench.py, README).
static const uint SPEC_FINE = 0x80000000u;
static const uint N_COARSE = 401;

struct SpectrumTable
{
    StructuredBuffer<float> values;
};

// 4 longueurs d'onde équidistantes ; u ∈ [0, 1) fixe le héros (composante x)
float4 hero_wavelengths(float u)
{
    return LAMBDA_MIN + LAMBDA_RANGE * frac(u + float4(0.0, 0.25, 0.5, 0.75));
}

// --- λ selon les spectres des sources (phase 4, outil 1) ---------------------------------
// Table de F⁻¹ (pathtracer/scene.py, `lambda_inverse_table`) : inv[j] = F⁻¹(j/N), j = 0..N, pour la
// densité cible (spectres des sources × (x̄ + ȳ + z̄), 5 % d'uniforme). Tirage : cellule
// j = ⌊uN⌋ (probabilité 1/N), λ uniforme dans [inv[j], inv[j+1]] ; la densité EXACTE de ce
// tirage est donc p(λ) = (1/N) / (inv[j+1] − inv[j]) (constante par cellule ; elle suit la
// cible à la résolution de la table, sans approximation du poids). Deux lectures par λ, sans
// recherche (une recherche dichotomique dans la CDF par bins coûtait +8 % sur la lithophanie).
static const uint LAM_INV_N = 1024;

// λ ← F⁻¹(u) par la table
float lambda_from_table(StructuredBuffer<float> inv, float u)
{
    float x = u * float(LAM_INV_N);
    uint j = min(uint(x), LAM_INV_N - 1);
    float a = inv[j];
    return a + (x - float(j)) * (inv[j + 1] - a);
}

// Poids (1/400) / p(λ) = (N/400) · (inv[j+1] − inv[j]), j la cellule qui contient λ :
// fonction de λ SEULE (dichotomie sans branche, 10 pas pour N = 1024), pour qu'aucune valeur
// du tirage (u, graine du pixel) ne reste vivante pendant le chemin : un registre de plus
// coûtait +7 % sur la lithophanie (mesuré). Arrondi : un λ tiré tout en haut de sa cellule peut
// tomber exactement sur inv[j+1] et recevoir le poids de la cellule suivante ; en float, cette
// valeur reçoit de toute façon la masse des deux cellules (écart relatif ~ ulp/Δ, négligeable).
float lambda_weight_from_table(StructuredBuffer<float> inv, float lam)
{
    uint j = 0;                                    // invariant : inv[j] ≤ λ (inv[0] = 380)
    [unroll]
    for (uint step = LAM_INV_N / 2; step > 0; step >>= 1)
        if (inv[j + step] <= lam) j += step;
    return (float(LAM_INV_N) / LAMBDA_RANGE) * (inv[j + 1] - inv[j]);
}

// 4 λ par chemin : λ_k = F⁻¹(frac(u + k/4)). La rotation se fait DANS L'ESPACE DE LA CDF :
// la loi du quadruplet est alors invariante par permutation circulaire (chacune des 4 λ
// aurait pu être le héros, comme avec hero_wavelengths), ce que suppose la MIS spectrale des
// milieux (integrator.slang, mis_update) ; chaque λ_k a pour densité marginale p(λ_k).
float4 source_wavelengths(StructuredBuffer<float> inv, float u)
{
    float4 uk = frac(u + float4(0.0, 0.25, 0.5, 0.75));
    return float4(lambda_from_table(inv, uk.x), lambda_from_table(inv, uk.y),
                  lambda_from_table(inv, uk.z), lambda_from_table(inv, uk.w));
}

// Poids wl_k = (1/400) / p(λ_k) des 4 λ, qui ramènent l'estimateur à celui du tirage
// uniforme. Calculés APRÈS le chemin, à partir des λ (pas de float4 ni de u vivants pendant
// le chemin : pression de registres).
float4 source_wavelength_weights(StructuredBuffer<float> inv, float4 lam)
{
    return float4(lambda_weight_from_table(inv, lam.x), lambda_weight_from_table(inv, lam.y),
                  lambda_weight_from_table(inv, lam.z), lambda_weight_from_table(inv, lam.w));
}

// Décalage du héros pour l'échantillon n d'un pixel : décalage aléatoire propre au pixel
// + suite de Weyl calculée en ENTIERS modulo 2³² (en float32, 0,618·n perd sa partie
// fractionnaire dès n ~ 10⁶ : λ quantifiées, ±3 % de luminance mesurés en phase 0).
float hero_offset(uint pixel_seed, uint sample_index)
{
    uint u = pixel_seed + sample_index * 2654435769u;     // 2³²·(√5 − 1)/2
    return float(u >> 8) * (1.0 / 16777216.0);
}

// Valeur d'un spectre cuit aux 4 λ, interpolation linéaire
float spec_lerp(StructuredBuffer<float> values, uint start, uint n, float lam)
{
    float last = float(n - 1);
    float x = clamp((lam - LAMBDA_MIN) * (last / LAMBDA_RANGE), 0.0, last);
    uint i = min(uint(x), n - 2);
    uint base = start + i;
    float a = values[base];
    return a + (x - float(i)) * (values[base + 1] - a);
}

float spec_eval1(SpectrumTable t, uint handle, float lam)
{
    return spec_lerp(t.values, handle & ~SPEC_FINE, (handle & SPEC_FINE) != 0 ? N_LAMBDA : N_COARSE, lam);
}

float4 spec_eval(SpectrumTable t, uint handle, float4 lam)
{
    uint start = handle & ~SPEC_FINE;
    uint n = (handle & SPEC_FINE) != 0 ? N_LAMBDA : N_COARSE;
    return float4(spec_lerp(t.values, start, n, lam.x), spec_lerp(t.values, start, n, lam.y),
                  spec_lerp(t.values, start, n, lam.z), spec_lerp(t.values, start, n, lam.w));
}

float4 cie_lobe(float4 lam, float a, float b, float g, float d)
{
    float4 t = (lam - b) * select(lam < b, float4(g), float4(d));
    return a * exp(-0.5 * t * t);
}
float4 cie_x(float4 l) { return cie_lobe(l, 0.362, 442.0, 0.0624, 0.0374) + cie_lobe(l, 1.056, 599.8, 0.0264, 0.0323) + cie_lobe(l, -0.065, 501.1, 0.0490, 0.0382); }
float4 cie_y(float4 l) { return cie_lobe(l, 0.821, 568.8, 0.0213, 0.0247) + cie_lobe(l, 0.286, 530.9, 0.0613, 0.0322); }
float4 cie_z(float4 l) { return cie_lobe(l, 1.217, 437.0, 0.0845, 0.0278) + cie_lobe(l, 0.681, 459.0, 0.0385, 0.0725); }

// Mesure XYZ d'une radiance aux 4 λ (moyenne des 4 estimateurs) ; cmf_scale = 400 / ∫ȳ
float3 measure_xyz(float4 L, float4 lam, float cmf_scale)
{
    return cmf_scale * 0.25 * float3(dot(L, cie_x(lam)), dot(L, cie_y(lam)), dot(L, cie_z(lam)));
}
