// Points d'entrée : render (accumulation XYZ), probe (chemins depuis un rayon donné,
// pour les tests), tonemap (XYZ → sRGB pour l'affichage). render_pol et probe_pol : mêmes
// noyaux en mode polarisé (poids StokesWeight, analyseur de la caméra).
// Débruitage (phase 3) : render_aov / render_aov_pol (même accumulation + albédo et
// normale, aov.slang), resolve (moyenne XYZ → RVB linéaire HDR dans les tampons lus par
// OIDN, avant toute exposition), remodulate, tonemap_rgb (affichage du RVB débruité).
//
// Analyseur : covecteur (a0, a1, a2, a3) dans la base d'axe x = d × haut (droite de l'image,
// comme l'intégrateur `stokes` de Mitsuba 3) et y = haut ; la caméra mesure a·S. Sans
// filtre (1, 0, 0, 0) ; polariseur linéaire d'angle θ (depuis l'horizontale, vers le
// haut) ½ (1, cos 2θ, sin 2θ, 0) ; circulaire droit ½ (1, 0, 0, 1).
import common;
import spectrum;
import scene;
import throughput;
import integrator;
import aov;

struct RenderParams
{
    float3 cam_pos;
    float3 cam_right;       // déjà mis à l'échelle de tan(fov/2)·aspect
    float3 cam_up;          // déjà mis à l'échelle de tan(fov/2)
    float3 cam_fwd;
    uint2 size;
    uint sample_base;       // indice du premier échantillon de ce lancement
    uint spp;               // échantillons par pixel dans ce lancement
    uint seed;              // graine (renouvelée à chaque remise à zéro)
    float cmf_scale;
    Settings cfg;
    float4 analyzer;        // mode polarisé seulement
};

// Phase 4, outil 1 (constante d'édition de liens, pathtracer/device.py) : λ tirées selon les
// spectres des sources (spectrum.slang, source_wavelengths) au lieu du tirage uniforme.
// false : code éliminé, mêmes bits qu'avant l'outil (table : SceneData.lam_inv).
extern static const bool LAM_SOURCE;

// Axe x de la base de l'analyseur pour un rayon d (vecteur haut de la caméra : up)
float3 analyzer_axis(float3 d, float3 up) { return normalize(cross(d, up)); }

float3 sample_pixel<W : IPathWeight, A : IAov>(uint2 pix, uint sample_index, RenderParams p, SceneData s,
                                              inout A aov)
{
    uint pix_id = pix.y * p.size.x + pix.x;
    uint rng = hash2(hash2(pix_id, p.seed), sample_index);
    uint pix_seed = hash2(hash2(pix_id, 0xA511E9B3u), p.seed);
    float4 lam;
    if (LAM_SOURCE)
        lam = source_wavelengths(s.lam_inv, hero_offset(pix_seed, sample_index));
    else
        lam = hero_wavelengths(hero_offset(pix_seed, sample_index));

    float2 jit = float2(rnd(rng), rnd(rng));
    float2 ndc = float2(2.0 * (float(pix.x) + jit.x) / float(p.size.x) - 1.0,
                        1.0 - 2.0 * (float(pix.y) + jit.y) / float(p.size.y));
    float3 d = normalize(p.cam_fwd + ndc.x * p.cam_right + ndc.y * p.cam_up);
    W w0 = W.start(p.analyzer, analyzer_axis(d, p.cam_up));
    float4 L = trace_path<W, A>(s, p.cfg, p.cam_pos, d, lam, w0, rng, aov);
    if (LAM_SOURCE)
        L *= source_wavelength_weights(s.lam_inv, lam);   // (1/400)/p(λ_k)
    return measure_xyz(L, lam, p.cmf_scale);
}

void render_impl<W : IPathWeight>(uint2 pix, RenderParams p, SceneData scene, RWTexture2D<float4> accum)
{
    if (any(pix >= p.size)) return;
    float3 sum = float3(0.0);
    for (uint k = 0; k < p.spp; k++)
    {
        NoAov none;
        sum += sample_pixel<W, NoAov>(pix, p.sample_base + k, p, scene, none);
    }
    accum[pix] = accum[pix] + float4(sum, float(p.spp));
}

struct AovParams
{
    float3 background_rgb;  // couleur normalisée du fond (aov.slang)
    float rough_threshold;  // α en dessous duquel un GGX compte comme spéculaire
};

// Même accumulation que render_impl, plus les sommes d'albédo et de normale (mêmes
// échantillons : le nombre d'échantillons est celui de accum.w)
void render_aov_impl<W : IPathWeight>(uint2 pix, RenderParams p, SceneData scene, AovParams ap,
                                      StructuredBuffer<float4> material_rgb, RWTexture2D<float4> accum,
                                      RWTexture2D<float4> aux_albedo, RWTexture2D<float4> aux_normal)
{
    if (any(pix >= p.size)) return;
    float3 sum = float3(0.0);
    float3 sum_a = float3(0.0);
    float3 sum_n = float3(0.0);
    for (uint k = 0; k < p.spp; k++)
    {
        FirstHitAov aov = FirstHitAov(material_rgb, ap.background_rgb, ap.rough_threshold);
        sum += sample_pixel<W, FirstHitAov>(pix, p.sample_base + k, p, scene, aov);
        sum_a += aov.final_albedo();
        sum_n += aov.normal;
    }
    accum[pix] = accum[pix] + float4(sum, float(p.spp));
    aux_albedo[pix] = aux_albedo[pix] + float4(sum_a, 0.0);
    aux_normal[pix] = aux_normal[pix] + float4(sum_n, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void render_aov(uint3 tid: SV_DispatchThreadID, uniform RenderParams p, uniform SceneData scene,
                uniform AovParams ap, StructuredBuffer<float4> material_rgb, RWTexture2D<float4> accum,
                RWTexture2D<float4> aux_albedo, RWTexture2D<float4> aux_normal)
{
    render_aov_impl<ScalarWeight>(tid.xy, p, scene, ap, material_rgb, accum, aux_albedo, aux_normal);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void render_aov_pol(uint3 tid: SV_DispatchThreadID, uniform RenderParams p, uniform SceneData scene,
                    uniform AovParams ap, StructuredBuffer<float4> material_rgb, RWTexture2D<float4> accum,
                    RWTexture2D<float4> aux_albedo, RWTexture2D<float4> aux_normal)
{
    render_aov_impl<StokesWeight>(tid.xy, p, scene, ap, material_rgb, accum, aux_albedo, aux_normal);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void render(uint3 tid: SV_DispatchThreadID, uniform RenderParams p, uniform SceneData scene,
            RWTexture2D<float4> accum)
{
    render_impl<ScalarWeight>(tid.xy, p, scene, accum);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void render_pol(uint3 tid: SV_DispatchThreadID, uniform RenderParams p, uniform SceneData scene,
                RWTexture2D<float4> accum)
{
    render_impl<StokesWeight>(tid.xy, p, scene, accum);
}

struct ProbeParams
{
    float3 origin;
    float3 dir;             // unitaire
    uint n;
    uint base;              // indice global du premier chemin de ce lancement
    uint seed;
    float fixed_lambda;     // > 0 : les 4 λ valent cette longueur d'onde
    Settings cfg;
    float4 analyzer;        // mode polarisé : covecteur dans la base (dir × up, up)
    float3 up;
};

// Un chemin par fil depuis (origin, dir) ; écrit L(λ) et λ de chaque chemin
void probe_impl<W : IPathWeight>(uint i, ProbeParams p, SceneData scene,
                                 RWStructuredBuffer<float4> out_L, RWStructuredBuffer<float4> out_lam)
{
    if (i >= p.n) return;
    uint rng = hash2(p.base + i, p.seed);
    float4 lam = p.fixed_lambda > 0.0 ? float4(p.fixed_lambda) : hero_wavelengths(rnd(rng));
    W w0 = W.start(p.analyzer, analyzer_axis(p.dir, p.up));
    NoAov none;
    out_L[i] = trace_path<W, NoAov>(scene, p.cfg, p.origin, p.dir, lam, w0, rng, none);
    out_lam[i] = lam;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void probe(uint3 tid: SV_DispatchThreadID, uniform ProbeParams p, uniform SceneData scene,
           RWStructuredBuffer<float4> out_L, RWStructuredBuffer<float4> out_lam)
{
    probe_impl<ScalarWeight>(tid.x, p, scene, out_L, out_lam);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void probe_pol(uint3 tid: SV_DispatchThreadID, uniform ProbeParams p, uniform SceneData scene,
               RWStructuredBuffer<float4> out_L, RWStructuredBuffer<float4> out_lam)
{
    probe_impl<StokesWeight>(tid.x, p, scene, out_L, out_lam);
}

// Exposition, écrêtage à [0, 1], courbe de transfert sRGB
float4 encode_srgb(float3 rgb, float exposure)
{
    rgb = clamp(exposure * rgb, 0.0, 1.0);
    float3 lo = 12.92 * rgb;
    float3 hi = 1.055 * pow(rgb, 1.0 / 2.4) - 0.055;
    return float4(select(rgb <= 0.0031308, lo, hi), 1.0);
}

// Tonemap filmique AgX, implémentation minimale de B. Wrensch (« Minimal AgX Implementation »,
// iolite-engine.com, 2023–2025 ; licence MIT, Copyright (c) 2024 Missing Deadlines (Benjamin
// Wrensch)), d'après la configuration OCIO AgX de T. Sobotka. Entrée : sRGB LINÉAIRE (primaires
// Rec. 709) ; sortie : valeurs ENCODÉES pour l'affichage (l'original linéarise par pow 2,2 pour
// une cible sRGB : retiré ici, la sortie est écrite telle quelle). Look « Default ». Les matrices
// de l'original sont des mat3 GLSL (remplies par colonnes) : ci-dessous, colonnes c0, c1, c2.
float3 agx_mat(float3 v, float3 c0, float3 c1, float3 c2) { return c0 * v.x + c1 * v.y + c2 * v.z; }

float3 agx_display(float3 rgb)
{
    const float min_ev = -12.47393;
    const float max_ev = 4.026069;
    float3 v = agx_mat(rgb, float3(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
                       float3(0.0784335999999992, 0.878468636469772, 0.0784336),
                       float3(0.0792237451477643, 0.0791661274605434, 0.879142973793104));   // inset
    v = clamp(log2(max(v, 1e-10)), min_ev, max_ev);       // ≤ 0 : log2 = −inf en GLSL, ramené à min_ev
    v = (v - min_ev) / (max_ev - min_ev);
    float3 x2 = v * v;
    float3 x4 = x2 * x2;
    v = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232;
    v = agx_mat(v, float3(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
                float3(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
                float3(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));      // outset
    return saturate(v);
}

// curve : 0 écrêtage + sRGB (défaut, mesures), 1 AgX
float4 display(float3 rgb, float exposure, uint curve)
{
    if (curve == 1)
        return float4(agx_display(exposure * rgb), 1.0);
    return encode_srgb(rgb, exposure);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void tonemap(uint3 tid: SV_DispatchThreadID, uniform uint2 size, uniform float3 m0, uniform float3 m1,
             uniform float3 m2, uniform float exposure, uniform uint curve, Texture2D<float4> accum,
             RWTexture2D<float4> output)
{
    uint2 pix = tid.xy;
    if (any(pix >= size)) return;
    float4 a = accum[pix];
    float3 xyz = a.w > 0.0 ? a.xyz / a.w : float3(0.0);
    output[pix] = display(float3(dot(m0, xyz), dot(m1, xyz), dot(m2, xyz)), exposure, curve);
}

// --- débruitage --------------------------------------------------------------------------

struct ResolveParams
{
    uint2 size;
    float3 m0;              // XYZ → RVB linéaire de travail (lignes)
    float3 m1;
    float3 m2;
    uint clamp_negative;    // 1 : composantes < 0 (hors gamut) ramenées à 0
    uint demodulate;        // 1 : couleur divisée par (albédo + eps)
    float eps;
};

// Moyennes par pixel → tampons linéaires (ligne par ligne) lus par OIDN : couleur HDR en RVB
// linéaire (AVANT exposition et tonemap), albédo dans [0, 1], normale (monde, |n| ≤ 1)
[shader("compute")]
[numthreads(8, 8, 1)]
void resolve(uint3 tid: SV_DispatchThreadID, uniform ResolveParams p, Texture2D<float4> accum,
             Texture2D<float4> aux_albedo, Texture2D<float4> aux_normal, RWStructuredBuffer<float4> color,
             RWStructuredBuffer<float4> albedo, RWStructuredBuffer<float4> normal)
{
    uint2 pix = tid.xy;
    if (any(pix >= p.size)) return;
    uint i = pix.y * p.size.x + pix.x;
    float4 a = accum[pix];
    float inv = a.w > 0.0 ? 1.0 / a.w : 0.0;
    float3 xyz = a.xyz * inv;
    float3 rgb = float3(dot(p.m0, xyz), dot(p.m1, xyz), dot(p.m2, xyz));
    if (p.clamp_negative != 0) rgb = max(rgb, 0.0);
    float3 alb = saturate(aux_albedo[pix].xyz * inv);
    if (p.demodulate != 0) rgb = rgb / (alb + p.eps);
    color[i] = float4(rgb, 0.0);
    albedo[i] = float4(alb, 0.0);
    normal[i] = float4(aux_normal[pix].xyz * inv, 0.0);
}

// Après OIDN : la couleur démodulée est remultipliée par (albédo + eps)
[shader("compute")]
[numthreads(64, 1, 1)]
void remodulate(uint3 tid: SV_DispatchThreadID, uniform uint n, uniform float eps,
                StructuredBuffer<float4> albedo, RWStructuredBuffer<float4> rgb)
{
    uint i = tid.x;
    if (i >= n) return;
    rgb[i] = float4(rgb[i].xyz * (albedo[i].xyz + eps), 0.0);
}

// Affichage d'un tampon RVB linéaire (débruité, albédo, ou normale si as_normal : n/2 + 1/2) ;
// m0..m2 : RVB de travail → sRGB linéaire
[shader("compute")]
[numthreads(8, 8, 1)]
void tonemap_rgb(uint3 tid: SV_DispatchThreadID, uniform uint2 size, uniform float3 m0, uniform float3 m1,
                 uniform float3 m2, uniform float exposure, uniform uint as_normal, uniform uint curve,
                 StructuredBuffer<float4> rgb, RWTexture2D<float4> output)
{
    uint2 pix = tid.xy;
    if (any(pix >= size)) return;
    float3 c = rgb[pix.y * size.x + pix.x].xyz;
    if (as_normal != 0)
        output[pix] = encode_srgb(0.5 * c + 0.5, 1.0);
    else
        output[pix] = display(float3(dot(m0, c), dot(m1, c), dot(m2, c)), exposure, curve);
}
