// Points d'entrée : render (accumulation XYZ), probe (chemins depuis un rayon donné,
// pour les tests), tonemap (XYZ → sRGB pour l'affichage). render_pol et probe_pol : mêmes
// noyaux en mode polarisé (poids StokesWeight, analyseur de la caméra).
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

// Axe x de la base de l'analyseur pour un rayon d (vecteur haut de la caméra : up)
float3 analyzer_axis(float3 d, float3 up) { return normalize(cross(d, up)); }

float3 sample_pixel<W : IPathWeight>(uint2 pix, uint sample_index, RenderParams p, SceneData s)
{
    uint pix_id = pix.y * p.size.x + pix.x;
    uint rng = hash2(hash2(pix_id, p.seed), sample_index);
    uint pix_seed = hash2(hash2(pix_id, 0xA511E9B3u), p.seed);
    float4 lam = hero_wavelengths(hero_offset(pix_seed, sample_index));

    float2 jit = float2(rnd(rng), rnd(rng));
    float2 ndc = float2(2.0 * (float(pix.x) + jit.x) / float(p.size.x) - 1.0,
                        1.0 - 2.0 * (float(pix.y) + jit.y) / float(p.size.y));
    float3 d = normalize(p.cam_fwd + ndc.x * p.cam_right + ndc.y * p.cam_up);
    W w0 = W.start(p.analyzer, analyzer_axis(d, p.cam_up));
    float4 L = trace_path<W>(s, p.cfg, p.cam_pos, d, lam, w0, rng);
    return measure_xyz(L, lam, p.cmf_scale);
}

void render_impl<W : IPathWeight>(uint2 pix, RenderParams p, SceneData scene, RWTexture2D<float4> accum)
{
    if (any(pix >= p.size)) return;
    float3 sum = float3(0.0);
    for (uint k = 0; k < p.spp; k++)
        sum += sample_pixel<W>(pix, p.sample_base + k, p, scene);
    accum[pix] = accum[pix] + float4(sum, float(p.spp));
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
    out_L[i] = trace_path<W>(scene, p.cfg, p.origin, p.dir, lam, w0, rng);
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

[shader("compute")]
[numthreads(8, 8, 1)]
void tonemap(uint3 tid: SV_DispatchThreadID, uniform uint2 size, uniform float3 m0, uniform float3 m1,
             uniform float3 m2, uniform float exposure, Texture2D<float4> accum, RWTexture2D<float4> output)
{
    uint2 pix = tid.xy;
    if (any(pix >= size)) return;
    float4 a = accum[pix];
    float3 xyz = a.w > 0.0 ? a.xyz / a.w : float3(0.0);
    float3 rgb = exposure * float3(dot(m0, xyz), dot(m1, xyz), dot(m2, xyz));
    rgb = clamp(rgb, 0.0, 1.0);
    float3 lo = 12.92 * rgb;
    float3 hi = 1.055 * pow(rgb, 1.0 / 2.4) - 0.055;
    output[pix] = float4(select(rgb <= 0.0031308, lo, hi), 1.0);
}
