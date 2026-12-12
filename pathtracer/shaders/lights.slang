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

// Phase 4, outil 2 : choix de la source par l'arbre (constante d'édition de liens,
// pathtracer/device.py ; fausse : table cumulée ∝ puissance, mêmes bits qu'avant l'outil)
extern static const bool LIGHT_TREE;
static const float ONE_MINUS_EPS = 0.99999994;     // plus grand float < 1

// --- Arbre de sources (d'après pbrt-v4, BVHLightSampler / CompactLightBounds::Importance) ----
// Importance d'un nœud en p, n : borne de l'éclairement qu'il peut apporter, nulle seulement si
// aucune de ses sources ne peut éclairer p. Deux écarts voulus avec pbrt (pathtracer/lighttree.py,
// référence numpy) : d² = max(|p − pc|², r²) (r : rayon de la sphère englobante) ; normale à UN
// côté (n : côté où la BSDF accepte wi ; n = 0 : sans borne d'orientation). Angles par cosinus
// et sinus (pbrt : cosSubClamped).
float cos_sub_clamped(float sa, float ca, float sb, float cb)   // cos(max(0, a − b)), a, b ∈ [0, π]
{
    return ca > cb ? 1.0 : ca * cb + sa * sb;
}
float sin_sub_clamped(float sa, float ca, float sb, float cb)   // sin(max(0, a − b))
{
    return ca > cb ? 0.0 : sa * cb - ca * sb;
}

float node_importance(LightNode nd, float3 p, float3 n)
{
    float3 pc = 0.5 * (nd.bmin_phi.xyz + nd.bmax_cos_o.xyz);
    float3 diag = nd.bmax_cos_o.xyz - nd.bmin_phi.xyz;
    float r2 = 0.25 * dot(diag, diag);
    float3 v = p - pc;
    float dist2 = dot(v, v);
    float d2 = max(dist2, r2);
    float3 wi = dist2 > 0.0 ? v * rsqrt(dist2) : float3(0.0, 0.0, 1.0);
    float cb = -1.0, sb = 0.0;                                   // θb : sphère englobante vue de p
    if (dist2 >= r2 && dist2 > 0.0)
    {
        float s2 = r2 / dist2;
        sb = sqrt(s2);
        cb = sqrt(max(0.0, 1.0 - s2));
    }
    float co = nd.bmax_cos_o.w, so = sqrt(max(0.0, 1.0 - co * co));
    float cw = clamp(dot(nd.w_cos_e.xyz, wi), -1.0, 1.0), sw = sqrt(max(0.0, 1.0 - cw * cw));
    float cx = cos_sub_clamped(sw, cw, so, co), sx = sin_sub_clamped(sw, cw, so, co);   // θx = θw − θo
    float cp = cos_sub_clamped(sx, cx, sb, cb);                                          // θ' = θx − θb
    if (cp <= nd.w_cos_e.w)
        return 0.0;
    float imp = nd.bmin_phi.w * cp / d2;
    if (any(n != 0.0))
    {
        float ci = clamp(-dot(wi, n), -1.0, 1.0), si = sqrt(max(0.0, 1.0 - ci * ci));
        float c = cos_sub_clamped(si, ci, sb, cb);                                       // θi − θb
        if (c <= 0.0)
            return 0.0;
        imp *= c;
    }
    return max(imp, 0.0);
}

// Probabilité de l'enfant gauche au nœud interne i (1/2 si les deux sont nuls : bornes du
// parent plus lâches que celles des enfants ; leurs sources sont alors inatteignables)
float tree_left_prob(StructuredBuffer<LightNode> nodes, uint i, float3 p, float3 n)
{
    float ia = node_importance(nodes[i + 1], p, n);
    float ib = node_importance(nodes[nodes[i].info.x], p, n);
    float s = ia + ib;
    return s > 0.0 ? ia / s : 0.5;
}

// Index de l'arbre (tampon `light_trails`, pathtracer/lighttree.py gpu_index) : idx[l] = piste
// de bits de la source l, idx[n_lights + k] = k-ième source de la permutation (feuilles : plages
// [info.x, info.x + info.z)). Dans une feuille (sources d'un même émetteur), choix ∝ puissance :
// p(l | feuille) = pmf_l / φ_feuille, même expression au tirage et dans tree_pmf.

// Descente : enfant ∝ importance, u réutilisé (remis à l'échelle). Renvoie la source, pmf > 0,
// ou pmf = 0 si la racine est d'importance nulle (aucune source atteignable).
uint tree_sample(StructuredBuffer<LightNode> nodes, StructuredBuffer<uint> idx, StructuredBuffer<LightData> lights,
                 uint n_lights, float3 p, float3 n, float u, out float pmf)
{
    pmf = 0.0;
    if (node_importance(nodes[0], p, n) <= 0.0)
        return 0;
    pmf = 1.0;
    uint i = 0;
    for (;;)
    {
        LightNode nd = nodes[i];
        if (nd.info.y != 0)
        {
            // boucle bornée, retour après la boucle (une boucle sans borne avec retour dans le
            // corps rendait le noyau AOV non polarisé 8 fois plus lent : mesuré)
            uint last = nd.info.z - 1, k = last;
            for (uint j = 0; j < last; j++)
            {
                float q = lights[idx[n_lights + nd.info.x + j]].pmf / nd.bmin_phi.w;
                if (u < q)
                {
                    k = j;
                    break;
                }
                u -= q;
            }
            uint l = idx[n_lights + nd.info.x + k];
            pmf *= lights[l].pmf / nd.bmin_phi.w;
            return l;
        }
        float pl = tree_left_prob(nodes, i, p, n);
        if (u < pl)
        {
            u = min(u / pl, ONE_MINUS_EPS);
            pmf *= pl;
            i = i + 1;
        }
        else
        {
            u = min((u - pl) / (1.0 - pl), ONE_MINUS_EPS);
            pmf *= 1.0 - pl;
            i = nd.info.x;
        }
    }
    return 0;
}

// pmf avec laquelle tree_sample aurait choisi `light` (piste de bits : bit k = droite au niveau k)
float tree_pmf(StructuredBuffer<LightNode> nodes, StructuredBuffer<uint> idx, StructuredBuffer<LightData> lights,
               uint light, float3 p, float3 n)
{
    if (node_importance(nodes[0], p, n) <= 0.0)
        return 0.0;
    uint trail = idx[light];
    float pmf = 1.0;
    uint i = 0;
    for (;;)
    {
        LightNode nd = nodes[i];
        if (nd.info.y != 0)
            return pmf * (lights[light].pmf / nd.bmin_phi.w);
        float pl = tree_left_prob(nodes, i, p, n);
        if ((trail & 1u) != 0)
        {
            pmf *= 1.0 - pl;
            i = nd.info.x;
        }
        else
        {
            pmf *= pl;
            i = i + 1;
        }
        trail >>= 1;
    }
    return 0.0;
}

struct LightSample
{
    float3 wi;      // direction vers la source
    float dist;     // distance au point tiré (rayon d'ombre)
    float pdf;      // angle solide, pmf comprise
    uint light;
    bool ok;
};

// n : normale d'importance du point (côté où la BSDF accepte wi ; 0 : aucune borne), lue
// seulement par l'arbre (LIGHT_TREE)
LightSample sample_light(SceneData s, float3 p, float3 n, float u0, float u1, float u2)
{
    LightSample ls = {};
    ls.ok = false;
    uint l;
    float pmf = 0.0;
    if (LIGHT_TREE)
    {
        l = tree_sample(s.light_nodes, s.light_trails, s.lights, s.n_lights, p, n, u0, pmf);
        if (pmf <= 0.0) return ls;                            // aucune source atteignable
    }
    else
        l = cdf_search(s.light_cdf, s.n_lights, u0);
    LightData L = s.lights[l];
    if (!LIGHT_TREE)
        pmf = L.pmf;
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
        ls.pdf = pmf / (TWO_PI * omc);
        ls.ok = true;
        return ls;
    }
    float3 x = sample_triangle(L.a.xyz, L.b.xyz, L.c.xyz, u1, u2);
    float3 v = x - p;
    float d2 = dot(v, v);
    float dist = sqrt(d2);
    float3 w = v / dist;
    float3 nl = normalize(cross(L.b.xyz, L.c.xyz));
    float cos_l = -dot(w, nl);
    if (cos_l <= 0.0) return ls;                              // face arrière : n'émet pas
    ls.wi = w;
    ls.dist = dist;
    ls.pdf = pmf * d2 / (L.area * cos_l);
    ls.ok = true;
    return ls;
}

// Densité (angle solide, pmf comprise) avec laquelle sample_light, depuis p (normale
// d'importance n), aurait produit la direction d atteignant la source `light` au point x
float light_pdf(SceneData s, uint light, float3 p, float3 n, float3 x, float3 d)
{
    LightData L = s.lights[light];
    float pmf = LIGHT_TREE ? tree_pmf(s.light_nodes, s.light_trails, s.lights, light, p, n) : L.pmf;
    if (L.type == LIGHT_SPHERE)
    {
        float3 c = L.a.xyz - p;
        float d2 = dot(c, c);
        float r2 = L.a.w * L.a.w;
        if (d2 <= r2) return 0.0;
        return pmf / (TWO_PI * sphere_cone_one_minus_cos(r2, d2));
    }
    float3 nl = normalize(cross(L.b.xyz, L.c.xyz));
    float cos_l = -dot(d, nl);
    if (cos_l <= 0.0) return 0.0;
    float3 v = x - p;
    return pmf * dot(v, v) / (L.area * cos_l);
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
