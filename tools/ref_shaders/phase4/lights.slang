// Sources : triangles émissifs (un seul côté, celui de e1 × e2) et sphères émissives.
// Choix d'une source ∝ puissance (table cumulée), puis d'une direction :
//   triangle : point uniforme en aire, pdf_ω = d² / (A cos θl) ;
//   sphère   : cône visible uniforme, pdf_ω = 1 / (2π (1 − cos θmax)).
// Toutes les densités sont en angle solide au point éclairé et INCLUENT la pmf du choix.
import common;
import sampling;
import scene;

static const uint LIGHT_TRIANGLE = 0;
static const uint LIGHT_SPHERE = 1;

struct LightSample
{
    float3 wi;      // direction vers la source
    float dist;     // distance au point tiré (rayon d'ombre)
    float pdf;      // angle solide, pmf comprise
    uint light;
    bool ok;
};

LightSample sample_light(SceneData s, float3 p, float u0, float u1, float u2)
{
    LightSample ls = {};
    ls.ok = false;
    uint l = cdf_search(s.light_cdf, s.n_lights, u0);
    LightData L = s.lights[l];
    ls.light = l;
    if (L.type == LIGHT_SPHERE)
    {
        float3 c = L.a.xyz - p;
        float d2 = dot(c, c);
        float r2 = L.a.w * L.a.w;
        if (d2 <= r2) return ls;                              // point dans la source
        float omc = sphere_cone_one_minus_cos(r2, d2);
        float3 w = sample_cone(c / sqrt(d2), omc, u1, u2);
        float t = intersect_sphere(p, w, L.a, 0.0);
        if (t <= 0.0) return ls;                              // bord du cône (arrondi)
        ls.wi = w;
        ls.dist = t;
        ls.pdf = L.pmf / (TWO_PI * omc);
        ls.ok = true;
        return ls;
    }
    float3 x = sample_triangle(L.a.xyz, L.b.xyz, L.c.xyz, u1, u2);
    float3 v = x - p;
    float d2 = dot(v, v);
    float dist = sqrt(d2);
    float3 w = v / dist;
    float3 n = normalize(cross(L.b.xyz, L.c.xyz));
    float cos_l = -dot(w, n);
    if (cos_l <= 0.0) return ls;                              // face arrière : n'émet pas
    ls.wi = w;
    ls.dist = dist;
    ls.pdf = L.pmf * d2 / (L.area * cos_l);
    ls.ok = true;
    return ls;
}

// Densité (angle solide, pmf comprise) avec laquelle sample_light, depuis p, aurait
// produit la direction d atteignant la source `light` au point x
float light_pdf(SceneData s, uint light, float3 p, float3 x, float3 d)
{
    LightData L = s.lights[light];
    if (L.type == LIGHT_SPHERE)
    {
        float3 c = L.a.xyz - p;
        float d2 = dot(c, c);
        float r2 = L.a.w * L.a.w;
        if (d2 <= r2) return 0.0;
        return L.pmf / (TWO_PI * sphere_cone_one_minus_cos(r2, d2));
    }
    float3 n = normalize(cross(L.b.xyz, L.c.xyz));
    float cos_l = -dot(d, n);
    if (cos_l <= 0.0) return 0.0;
    float3 v = x - p;
    return L.pmf * dot(v, v) / (L.area * cos_l);
}

// Diagnostic seulement (shaders/diag.slang, oracle « toutes les sources ») : direction vers la
// source l imposée, densité SANS la pmf du choix. Fonction à part : sample_light n'est pas
// touchée (noyaux de production identiques au bit près).
LightSample sample_given_light(SceneData s, uint l, float3 p, float u1, float u2)
{
    LightSample ls = {};
    ls.ok = false;
    LightData L = s.lights[l];
    ls.light = l;
    if (L.type == LIGHT_SPHERE)
    {
        float3 c = L.a.xyz - p;
        float d2 = dot(c, c);
        float r2 = L.a.w * L.a.w;
        if (d2 <= r2) return ls;
        float omc = sphere_cone_one_minus_cos(r2, d2);
        float3 w = sample_cone(c / sqrt(d2), omc, u1, u2);
        float t = intersect_sphere(p, w, L.a, 0.0);
        if (t <= 0.0) return ls;
        ls.wi = w;
        ls.dist = t;
        ls.pdf = 1.0 / (TWO_PI * omc);
        ls.ok = true;
        return ls;
    }
    float3 x = sample_triangle(L.a.xyz, L.b.xyz, L.c.xyz, u1, u2);
    float3 v = x - p;
    float d2 = dot(v, v);
    float dist = sqrt(d2);
    float3 w = v / dist;
    float3 n = normalize(cross(L.b.xyz, L.c.xyz));
    float cos_l = -dot(w, n);
    if (cos_l <= 0.0) return ls;
    ls.wi = w;
    ls.dist = dist;
    ls.pdf = d2 / (L.area * cos_l);
    ls.ok = true;
    return ls;
}
