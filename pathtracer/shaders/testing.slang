// Enveloppes pour les tests unitaires (API fonctionnelle de SlangPy : appels vectorisés
// depuis numpy ; seuls scalaires et vecteurs peuvent être renvoyés).
import common;
import spectrum;
import optics;
import microfacet;
import sampling;
__exported import scene;      // types (LightNode) visibles du code généré par SlangPy
import materials;
import lights;
import throughput;
import medium;

export static const bool HAS_SPHERES = true;     // constantes d'édition de liens de scene.slang
export static const bool HAS_CONDUCTORS = true;
export static const bool HAS_MEDIA = true;
export static const uint PHASE_TEST = 0;
export static const uint DIAG = 0;
export static const bool LIGHT_TREE = true;     // fonctions de l'arbre testées directement
export static const bool HAS_FILMS = true;
export static const bool SHEET_SHADOWS = true;

// (LAMBERT, MIRROR, DIELECTRIC, LIGHT) et (FLAG_DISPERSIVE, NO_LIGHT, OBJ_SMOOTH, OBJ_SPHERES)
uint4 t_material_kinds() { return uint4(LAMBERT, MIRROR, DIELECTRIC, LIGHT); }
uint2 t_material_kinds2() { return uint2(CONDUCTOR, POLARIZER); }
uint4 t_film_layout() { return uint4(THIN_SHEET, FLAG_FILM, FILM_SHIFT, FLAG_NESTED); }
uint4 t_flags() { return uint4(FLAG_DISPERSIVE, NO_LIGHT, OBJ_SMOOTH, OBJ_SPHERES); }
uint2 t_light_types() { return uint2(LIGHT_TRIANGLE, LIGHT_SPHERE); }
float4 t_grid() { return float4(LAMBDA_MIN, LAMBDA_RANGE, float(N_LAMBDA), OFFSET_EPS); }
uint2 t_spec_layout() { return uint2(SPEC_FINE, N_COARSE); }

// (R, rs², rp², cos_t)
float4 t_fresnel(float cos_i, float eta)
{
    FresnelTerms f = fresnel_dielectric(cos_i, eta);
    return float4(f.R(), f.rs2, f.rp2, f.cos_t);
}
float3 t_refract(float3 d, float3 n, float eta)
{
    float cos_i = -dot(d, n);
    FresnelTerms f = fresnel_dielectric(cos_i, eta);
    return refract_dir(d, n, eta, cos_i, f.cos_t);
}

// Polarisation : (m00, a, c, sn) des matrices de Mueller (optics.slang)
float4 t_mueller_reflection(float cos_i, float eta) { return fresnel_mueller_reflection(cos_i, eta); }
float4 t_mueller_transmission(float cos_i, float eta) { return fresnel_mueller_transmission(cos_i, eta); }
float4 t_mueller_conductor(float cos_i, float n, float k) { return conductor_mueller(cos_i, n, k); }

// Couche mince (itération 3, étape 3) : g = (cos θ0, n0, d en nm, λ en nm),
// nn = (Re n1, −Im n1… en n − ik : (n1, k1, n2, k2)) ; renvoie (R ou T, a, c, sn)
float4 t_film_reflection(float4 g, float4 nn)
{
    return film_reflection(g.x, g.y, float2(nn.x, -nn.y), float2(nn.z, -nn.w), g.z, g.w);
}
// Épaisseur d'un film (materials.slang) : q = (d0, slope, swirl, freq)
float t_film_thickness(float3 p, float3 n_out, float4 q, float3 axis)
{
    FilmData f;
    f.ior = 0;
    f.d0 = q.x;
    f.slope = q.y;
    f.swirl = q.z;
    f.freq = q.w;
    f.axis = axis;
    return film_thickness(f, p, n_out);
}
float t_film_fbm(float3 x) { return film_fbm(x); }
float4 t_film_transmission(float4 g, float4 nn)
{
    return film_transmission(g.x, g.y, float2(nn.x, -nn.y), float2(nn.z, -nn.w), g.z, g.w);
}

// Covecteur r (base d'axe x, lumière sortante wo) après une interaction de Fresnel de forme
// (m00, a, c, sn) et d'axe s (throughput.slang) ; renvoie r·M ramené dans la base s
float4 t_stokes_apply(float4 r, float3 x, float3 wo, float3 s_axis, float4 shape)
{
    StokesWeight w = StokesWeight.start(r, x);
    w.apply(Interaction(float4(shape.x), shape, s_axis, wo));
    return float4(w.r0.x, w.r1.x, w.r2.x, w.r3.x);
}

float3 t_onb_t(float3 n) { Frame f = Frame(n); return f.t; }
float3 t_onb_b(float3 n) { Frame f = Frame(n); return f.b; }

// 4 tirages successifs d'un générateur initialisé par hash2(seed, i)
float4 t_rnd4(uint seed, uint i)
{
    uint s = hash2(seed, i);
    return float4(rnd(s), rnd(s), rnd(s), rnd(s));
}

float4 t_hero(float u) { return hero_wavelengths(u); }
float t_hero_offset(uint pixel_seed, uint n) { return hero_offset(pixel_seed, n); }
float3 t_cie(float lam)
{
    float4 l = float4(lam);
    return float3(cie_x(l).x, cie_y(l).x, cie_z(l).x);
}
float4 t_spec(StructuredBuffer<float> values, uint handle, float4 lam)
{
    SpectrumTable t = { values };
    return spec_eval(t, handle, lam);
}

float t_ggx_D(float3 h, float a) { return ggx_D(h, a); }
float t_ggx_G1(float3 v, float a) { return ggx_G1(v, a); }
float3 t_vndf(float3 v, float a, float2 u) { return ggx_sample_vndf(v, a, u.x, u.y); }
float2 t_rough_dielectric_f_pdf(float3 wo, float3 wi, float eta, float a) { return rough_dielectric_f_pdf(wo, wi, eta, a); }
float4 t_rough_dielectric_sample(float3 wo, float eta, float a, float3 u) { return rough_dielectric_sample(wo, eta, a, u.x, u.y, u.z); }
float2 t_rough_mirror_f_pdf(float3 wo, float3 wi, float a) { return rough_mirror_f_pdf(wo, wi, a); }
float4 t_rough_mirror_sample(float3 wo, float a, float2 u) { return rough_mirror_sample(wo, a, u.x, u.y); }

float3 t_cosine(float2 u) { return sample_cosine_hemisphere(u.x, u.y); }
float3 t_cone(float3 axis, float omc, float2 u) { return sample_cone(axis, omc, u.x, u.y); }
float3 t_triangle(float3 p0, float3 e1, float3 e2, float2 u) { return sample_triangle(p0, e1, e2, u.x, u.y); }
float t_sphere_omc(float r2, float d2) { return sphere_cone_one_minus_cos(r2, d2); }
float t_intersect_sphere(float3 o, float3 d, float4 sph) { return intersect_sphere(o, d, sph, 0.0); }

// Milieux (phase 4) : fonction de phase de Henyey-Greenstein (medium.slang)
float t_hg_eval(float cos_t, float g) { return hg_eval(cos_t, g); }
float3 t_hg_sample(float3 d, float g, float u1, float u2) { return hg_sample(d, g, u1, u2); }
uint t_flag_medium() { return FLAG_MEDIUM; }
float t_rayleigh_cos(float u) { return rayleigh_sample_cos(u); }

// Arbre de sources (phase 4, outil 2 ; lights.slang) : importance d'un nœud, tirage (source,
// pmf), pmf d'une source par sa piste de bits
float t_node_importance(StructuredBuffer<LightNode> nodes, uint i, float3 p, float3 n) { return node_importance(nodes[i], p, n); }
float2 t_tree_sample(StructuredBuffer<LightNode> nodes, StructuredBuffer<uint> idx, StructuredBuffer<LightData> lights,
                     uint n_lights, float3 p, float3 n, float u)
{
    float pmf;
    uint l = tree_sample(nodes, idx, lights, n_lights, p, n, u, pmf);
    return float2(float(l), pmf);
}
float t_tree_pmf(StructuredBuffer<LightNode> nodes, StructuredBuffer<uint> idx, StructuredBuffer<LightData> lights,
                 uint light, float3 p, float3 n)
{
    return tree_pmf(nodes, idx, lights, light, p, n);
}
