// Données de scène (dispositions identiques à pathtracer/scene.py et materials.py) et
// requêtes de rayons : triangles matériels + sphères analytiques en primitives
// procédurales (intersection exacte ci-dessous, dans la boucle RayQuery).
import common;
import spectrum;

static const uint NO_LIGHT = 0xFFFFFFFFu;
static const uint OBJ_SMOOTH = 1;
static const uint OBJ_SPHERES = 2;

struct MaterialData
{
    uint kind;          // LAMBERT, MIRROR, DIELECTRIC, LIGHT, CONDUCTOR, POLARIZER, THIN_SHEET (materials.slang)
    uint albedo;        // poignée de spectre : albédo (Lambert) ou réflectance (miroir)
    uint emission;      // poignée de spectre : émission (LIGHT)
    uint ior;           // poignée de spectre : indice n (diélectrique, conducteur)
    uint absorption;    // poignée de spectre : σa (diélectrique), 0 = aucune
    float alpha;        // rugosité GGX (0 : lisse)
    uint flags;         // FLAG_DISPERSIVE, FLAG_MEDIUM, FLAG_FILM (n° du film : bits 8 et au-delà)
    uint k;             // poignée de spectre : extinction k (conducteur d'indice n + ik)
    // Polariseur : (albedo, ior, absorption) contiennent les bits float de l'axe de transmission
};

// Couche mince (itération 3, étape 3 ; pathtracer/materials.py FILM_DTYPE, 32 octets)
struct FilmData
{
    uint ior;           // poignée de n1(λ)
    float d0;           // épaisseur de base (nm)
    float slope;        // drainage : + slope · (n_sortante · axis) (nm) ; freq < 0 : + slope · (p · axis)
    float swirl;        // amplitude relative des tourbillons
    float3 axis;        // axe du drainage (unitaire)
    float freq;         // fréquence spatiale des tourbillons (unités⁻¹ de la scène)
};

struct ObjectData
{
    uint material;
    uint first_tri;     // premier triangle dans les tampons globaux
    uint light_base;    // n° de source du triangle 0 (NO_LIGHT si non émissif)
    uint flags;         // OBJ_SMOOTH, OBJ_SPHERES
};

struct SphereData
{
    float4 center_radius;
    uint material;
    uint light;         // n° de source (NO_LIGHT si non émissive)
    uint pad0;
    uint pad1;
};

struct LightData
{
    float4 a;           // triangle : p0 ; sphère : (centre, rayon)
    float4 b;           // triangle : e1
    float4 c;           // triangle : e2
    uint type;          // LIGHT_TRIANGLE, LIGHT_SPHERE (lights.slang)
    uint emission;      // poignée du spectre d'émission
    float pmf;          // probabilité d'être choisie en NEE
    float area;
};

// Nœud de l'arbre de sources (64 octets, pathtracer/lighttree.py NODE_DTYPE) : boîte, puissance,
// cône des normales (axe w, cos θo), cos θe ; enfant gauche = nœud suivant, enfant droit (ou
// source d'une feuille) = info.x ; info.y = 1 pour une feuille
struct LightNode
{
    float4 bmin_phi;
    float4 bmax_cos_o;
    float4 w_cos_e;
    uint4 info;
};

struct SceneData
{
    RaytracingAccelerationStructure tlas;
    StructuredBuffer<float4> positions;
    StructuredBuffer<float4> normals;
    StructuredBuffer<uint> indices;
    StructuredBuffer<ObjectData> objects;
    StructuredBuffer<SphereData> spheres;
    StructuredBuffer<MaterialData> materials;
    StructuredBuffer<LightData> lights;
    StructuredBuffer<float> light_cdf;
    SpectrumTable spectra;
    uint n_lights;
    uint background;    // poignée du spectre de l'environnement uniforme (0 : noir)
    // Tirage des λ selon les sources (phase 4, outil 1 ; kernels.slang LAM_SOURCE, diag.slang) :
    // table de F⁻¹ (LAM_INV_N + 1 valeurs, pathtracer/scene.py, lambda_inverse_table), propre à la
    // scène ; toujours liée, lue seulement si l'outil est actif.
    StructuredBuffer<float> lam_inv;
    // Arbre de sources (phase 4, outil 2 ; lights.slang LIGHT_TREE, pathtracer/lighttree.py) :
    // nœuds et pistes de bits ; toujours liés (un élément factice sans l'outil).
    StructuredBuffer<LightNode> light_nodes;
    StructuredBuffer<uint> light_trails;
    // Couches minces (itération 3, étape 3) : une ligne par matériau traité (une ligne factice
    // sans film) ; lue seulement si HAS_FILMS.
    StructuredBuffer<FilmData> films;
};

struct Hit
{
    float t;
    float3 p;
    float3 ng;          // normale géométrique unitaire (orientation de la forme : sortante)
    float3 ns;          // normale d'ombrage
    uint material;
    uint light;         // n° de source si la surface est émissive, sinon NO_LIGHT
};

// Intersection rayon-sphère, forme stable en float32 (Haines et al., Ray Tracing Gems,
// chap. 7) : discriminant r² − |oc − (oc·d) d|². Renvoie la plus petite racine > tmin,
// ou −1.
float intersect_sphere(float3 o, float3 d, float4 sph, float tmin)
{
    float3 oc = o - sph.xyz;
    float b = dot(oc, d);
    float3 l = oc - b * d;
    float r2 = sph.w * sph.w;
    float disc = r2 - dot(l, l);
    if (disc < 0.0) return -1.0;
    float c = dot(oc, oc) - r2;
    float q = -b - (b >= 0.0 ? sqrt(disc) : -sqrt(disc));
    float t0 = c / q;
    float t1 = q;
    if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 > tmin) return t0;
    if (t1 > tmin) return t1;
    return -1.0;
}

// Constante d'édition de liens (fournie par pathtracer/device.py) : la scène contient-elle
// des sphères analytiques ? Sans sphères, les requêtes sautent les primitives procédurales
// (RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, un seul Proceed) : −10 % de temps mesuré en 1080p.
extern static const bool HAS_SPHERES;
// La scène contient-elle des conducteurs n + ik ? Sinon leur branche (Fresnel complexe aux
// 4 λ) n'est pas compilée : +4 % de temps mesuré en 1080p sur la Cornell (pression sur
// les registres), même sans conducteur dans la scène.
extern static const bool HAS_CONDUCTORS;
// La scène contient-elle des couches minces ? Sinon leur code n'est pas compilé.
extern static const bool HAS_FILMS;

// Attributs du point touché à partir de l'état validé d'une requête
bool decode_hit(SceneData s, float3 o, float3 d, uint status, uint prim, uint instance, float t,
                float2 bc, out Hit h)
{
    h = {};
    if (status == COMMITTED_NOTHING)
        return false;
    h.t = t;
    h.p = o + t * d;
    if (status == COMMITTED_PROCEDURAL_PRIMITIVE_HIT)
    {
        SphereData sp = s.spheres[prim];
        h.ng = normalize(h.p - sp.center_radius.xyz);
        h.ns = h.ng;
        h.material = sp.material;
        h.light = sp.light;
        return true;
    }
    ObjectData obj = s.objects[instance];
    uint tri = obj.first_tri + prim;
    uint i0 = s.indices[3 * tri], i1 = s.indices[3 * tri + 1], i2 = s.indices[3 * tri + 2];
    float3 p0 = s.positions[i0].xyz, p1 = s.positions[i1].xyz, p2 = s.positions[i2].xyz;
    float w0 = 1.0 - bc.x - bc.y;
    h.p = w0 * p0 + bc.x * p1 + bc.y * p2;          // plus précis que o + t d
    h.ng = normalize(cross(p1 - p0, p2 - p0));
    h.ns = h.ng;
    if ((obj.flags & OBJ_SMOOTH) != 0)
    {
        float3 n = w0 * s.normals[i0].xyz + bc.x * s.normals[i1].xyz + bc.y * s.normals[i2].xyz;
        float nn = dot(n, n);
        if (nn > 0.0) h.ns = n / sqrt(nn);
    }
    h.material = obj.material;
    h.light = obj.light_base == NO_LIGHT ? NO_LIGHT : obj.light_base + prim;
    return true;
}

bool trace_closest(SceneData s, float3 o, float3 d, out Hit h)
{
    RayDesc ray;
    ray.Origin = o;
    ray.TMin = 0.0;
    ray.Direction = d;
    ray.TMax = 1e30;
    if (!HAS_SPHERES)
    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        q.TraceRayInline(s.tlas, RAY_FLAG_NONE, 0xff, ray);
        q.Proceed();
        uint status = q.CommittedStatus();
        if (status == COMMITTED_NOTHING) { h = {}; return false; }
        return decode_hit(s, o, d, status, q.CommittedPrimitiveIndex(), q.CommittedInstanceID(),
                          q.CommittedRayT(), q.CommittedTriangleBarycentrics(), h);
    }
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(s.tlas, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            float t = intersect_sphere(o, d, s.spheres[q.CandidatePrimitiveIndex()].center_radius, 0.0);
            if (t > 0.0 && t < q.CommittedRayT())
                q.CommitProceduralPrimitiveHit(t);
        }
    }
    uint status = q.CommittedStatus();
    if (status == COMMITTED_NOTHING) { h = {}; return false; }
    float2 bc = status == COMMITTED_TRIANGLE_HIT ? q.CommittedTriangleBarycentrics() : float2(0.0);
    return decode_hit(s, o, d, status, q.CommittedPrimitiveIndex(), q.CommittedInstanceID(),
                      q.CommittedRayT(), bc, h);
}

// Aucun obstacle sur ]0, tmax[ ?
bool visible(SceneData s, float3 o, float3 d, float tmax)
{
    RayDesc ray;
    ray.Origin = o;
    ray.TMin = 0.0;
    ray.Direction = d;
    ray.TMax = tmax;
    if (!HAS_SPHERES)
    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
        q.TraceRayInline(s.tlas, RAY_FLAG_NONE, 0xff, ray);
        q.Proceed();
        return q.CommittedStatus() == COMMITTED_NOTHING;
    }
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(s.tlas, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            float t = intersect_sphere(o, d, s.spheres[q.CandidatePrimitiveIndex()].center_radius, 0.0);
            if (t > 0.0 && t < tmax)
                q.CommitProceduralPrimitiveHit(t);
        }
    }
    return q.CommittedStatus() == COMMITTED_NOTHING;
}
