// Diagnostic du bruit (phase 4, étape 3 ; pathtracer/diag.py, tools/diag_eval.py).
// Point d'entrée séparé `render_diag`, jamais utilisé par le moteur. Oracles :
// - λ denses (lam_passes = 4) : le même chemin (mêmes nombres aléatoires) est évalué à
//   4 quadruplets de λ décalés de 1/16 de la plage : 16 λ stratifiées. Valable seulement si
//   la géométrie des chemins ne dépend pas de λ (pas de dispersion, σ et albédos gris) :
//   vérifié côté Python ;
// - λ selon les sources (lam_source = 1) : héros u ~ U[0, 1), λ_k = F⁻¹(frac(u + k/4)), F
//   fonction de répartition d'une densité constante par morceaux (diag.py) ; chaque λ_k a
//   pour densité marginale p(λ_k), d'où le poids (1/400) / p(λ_k) par rapport au tirage uniforme ;
// - dédoublement (split = K > 1) : K continuations indépendantes après la 1re diffusion dans
//   un milieu (même préfixe rejoué, puis re-graine, integrator.slang, DIAG_SPLIT) ;
// - toutes les sources (constante DIAG_ALL_LIGHTS, integrator.slang) ;
// - compteurs de NEE par classe de face (DIAG_COUNT) : (tirés, visibles, Y apporté) par pixel ;
// - part caustique (DIAG_CLASS) : émission atteinte par tirage après diffus puis spéculaire(s).
import common;
import spectrum;
import sampling;
import scene;
import throughput;
import integrator;
import aov;

struct DiagParams
{
    float3 cam_pos;
    float3 cam_right;
    float3 cam_up;
    float3 cam_fwd;
    uint2 size;
    uint sample_base;
    uint spp;
    uint seed;
    float cmf_scale;
    Settings cfg;
    uint lam_passes;        // 1, ou 4 (λ denses)
    uint split;             // K ≥ 1
    uint lam_source;        // 1 : λ selon la densité tabulée
    uint n_bins;            // bins de 1 nm de la densité (400)
    uint2 tile_origin;      // lancement par tuiles (oracles coûteux : délai de garde de Windows)
    uint2 tile_size;
};

// λ ← F⁻¹(u) pour une densité constante par bins de largeur LAMBDA_RANGE / n (cdf : n + 1 valeurs)
float sample_lambda(StructuredBuffer<float> cdf, StructuredBuffer<float> pdf, uint n, float u, out float p)
{
    uint lo = 0, hi = n;                       // cdf[lo] ≤ u < cdf[hi]
    while (hi - lo > 1)
    {
        uint mid = (lo + hi) / 2;
        if (cdf[mid] <= u) lo = mid; else hi = mid;
    }
    p = pdf[lo];                               // par nm
    float w = LAMBDA_RANGE / float(n);
    float t = p > 0.0 ? (u - cdf[lo]) / (p * w) : 0.5;
    return LAMBDA_MIN + w * (float(lo) + clamp(t, 0.0, 1.0));
}

float3 diag_sample(uint2 pix, uint sample_index, DiagParams P, SceneData s,
                   StructuredBuffer<float> cdf, StructuredBuffer<float> pdf, inout float3 caustic)
{
    uint pix_id = pix.y * P.size.x + pix.x;
    uint rng0 = hash2(hash2(pix_id, P.seed), sample_index);
    uint pix_seed = hash2(hash2(pix_id, 0xA511E9B3u), P.seed);
    float u = hero_offset(pix_seed, sample_index);
    float2 jit = float2(rnd(rng0), rnd(rng0));
    float2 ndc = float2(2.0 * (float(pix.x) + jit.x) / float(P.size.x) - 1.0,
                        1.0 - 2.0 * (float(pix.y) + jit.y) / float(P.size.y));
    float3 d = normalize(P.cam_fwd + ndc.x * P.cam_right + ndc.y * P.cam_up);
    float3 acc = float3(0.0);
    for (uint q = 0; q < P.lam_passes; q++)
    {
        float uq = u + float(q) / float(4 * P.lam_passes);
        float4 lam, wl = float4(1.0);
        if (P.lam_source != 0)
        {
            float4 uk = frac(uq + float4(0.0, 0.25, 0.5, 0.75));
            float4 p;
            lam = float4(sample_lambda(cdf, pdf, P.n_bins, uk.x, p.x), sample_lambda(cdf, pdf, P.n_bins, uk.y, p.y),
                         sample_lambda(cdf, pdf, P.n_bins, uk.z, p.z), sample_lambda(cdf, pdf, P.n_bins, uk.w, p.w));
            wl = select(p > 0.0, (1.0 / LAMBDA_RANGE) / p, float4(0.0));
        }
        else
            lam = hero_wavelengths(uq);
        for (uint k = 0; k < P.split; k++)
        {
            uint rng = rng0;                                     // même préfixe rejoué
            diag_split_key = P.split > 1 ? k + 1 : 0;
            ScalarWeight w0 = ScalarWeight.start(float4(1.0, 0.0, 0.0, 0.0), float3(1.0, 0.0, 0.0));
            NoAov none;
            float4 L = trace_path<ScalarWeight, NoAov>(s, P.cfg, P.cam_pos, d, lam, w0, rng, none);
            acc += measure_xyz(L * wl, lam, P.cmf_scale);
            if ((DIAG & DIAG_CLASS) != 0)
                caustic += measure_xyz(diag_caustic * wl, lam, P.cmf_scale) / float(P.lam_passes * P.split);
        }
    }
    return acc / float(P.lam_passes * P.split);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void render_diag(uint3 tid: SV_DispatchThreadID, uniform DiagParams P, uniform SceneData scene,
                 StructuredBuffer<float> lam_cdf, StructuredBuffer<float> lam_pdf, RWTexture2D<float4> accum,
                 RWStructuredBuffer<float4> nee_stats, RWStructuredBuffer<float4> caustic_accum)
{
    if (any(tid.xy >= P.tile_size)) return;
    uint2 pix = tid.xy + P.tile_origin;
    if (any(pix >= P.size)) return;
    for (uint c = 0; c < 4; c++)
        diag_nee[c] = float4(0.0);
    float3 sum = float3(0.0);
    float3 caustic = float3(0.0);
    for (uint k = 0; k < P.spp; k++)
        sum += diag_sample(pix, P.sample_base + k, P, scene, lam_cdf, lam_pdf, caustic);
    accum[pix] = accum[pix] + float4(sum, float(P.spp));
    // écrit dans tous les modes (zéro hors DIAG_CLASS) : éliminé par le compilateur, ce
    // paramètre fait planter le premier lancement (violation d'accès côté hôte, constaté)
    {
        uint j = pix.y * P.size.x + pix.x;
        caustic_accum[j] = caustic_accum[j] + float4(caustic, float(P.spp));
    }
    if ((DIAG & DIAG_COUNT) != 0)
    {
        uint i = 4 * (pix.y * P.size.x + pix.x);
        for (uint c = 0; c < 4; c++)
            nee_stats[i + c] = nee_stats[i + c] + diag_nee[c];
    }
}
