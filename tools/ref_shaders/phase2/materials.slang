// Matériaux : tirage (sample_bsdf) et évaluation (eval_bsdf, pour la NEE) des BSDF.
// Types et drapeaux : mêmes valeurs que pathtracer/materials.py.
//
// Hypothèses (ancien moteur, ARCHITECTURE.md §3) : milieu extérieur d'indice 1, pas de
// diélectriques imbriqués ; dans un verre DISPERSIF, la réfraction lisse abandonne les λ
// secondaires (héros seul, poids ×4) ; la frontière rugueuse dispersive le fait dès
// l'interaction (avant NEE et tirage), comme pbrt-v4.
//
// Polarisation (phase 2) : chaque BSDF rend une `Interaction` portant, en plus du poids non
// polarisé, la forme de sa matrice de Mueller et l'axe s de ses repères (throughput.slang).
// Repères comme Mitsuba 3 (bsdfs/conductor.cpp, dielectric.cpp, rough*.cpp, v3.9.1) :
// s = n × (direction de la lumière) normalisé, n étant la normale (macro- ou microfacette)
// du plan d'incidence ; le même s sert à l'entrée et à la sortie. En mode non polarisé ces
// champs ne sont pas lus (code éliminé à la compilation).
import common;
import spectrum;
import optics;
import microfacet;
import sampling;
import throughput;
import scene;

static const uint LAMBERT = 0;
static const uint MIRROR = 1;
static const uint DIELECTRIC = 2;
static const uint LIGHT = 3;
static const uint CONDUCTOR = 4;
static const uint POLARIZER = 5;
static const uint FLAG_DISPERSIVE = 1;

// Point de surface vu par le chemin : normales tournées du côté d'où vient le rayon
struct SurfacePoint
{
    float3 n;       // normale d'ombrage
    float3 ng;      // normale géométrique
    bool front;     // le rayon arrive du côté extérieur (normale sortante de la forme)
    float4 refl;    // albédo (Lambert), réflectance (miroir), indice n(λ) (diélectrique, conducteur)
};

// Spectre du matériau lu UNE fois par sommet (partagé par la NEE et le tirage)
float4 surface_spectrum(SceneData s, MaterialData m, float4 lam)
{
    return spec_eval(s.spectra, (m.kind == DIELECTRIC || m.kind == CONDUCTOR) ? m.ior : m.albedo, lam);
}

struct BsdfSample
{
    float3 wi;          // nouvelle direction de propagation
    Interaction it;     // poids f |cos| / pdf par λ
    float pdf;          // angle solide (0 si delta)
    bool delta;         // spéculaire : pas de MIS avec la NEE
    bool transmit;      // traverse la surface (origine décalée de l'autre côté)
    bool drop;          // abandonner les λ secondaires AVANT d'appliquer le poids
    bool ok;
};

struct BsdfEval
{
    Interaction it;     // f |cos θi| par λ
    float pdf;          // densité de sample_bsdf pour wi (angle solide)
};

bool is_dispersive(MaterialData m) { return (m.flags & FLAG_DISPERSIVE) != 0; }

// La NEE n'a de sens que pour les BSDF non spéculaires
bool has_nee(MaterialData m)
{
    return m.kind == LAMBERT || ((m.kind == MIRROR || m.kind == DIELECTRIC || m.kind == CONDUCTOR) && m.alpha > 0.0);
}

// Indice du côté opposé / indice du côté de wo (héros)
float eta_local(SurfacePoint sp) { return sp.front ? sp.refl.x : 1.0 / sp.refl.x; }

// Axe s unitaire : normale au plan d'incidence contenant d et n (= n × (−d)) ; incidence
// normale (plan indéfini) : axe quelconque ⊥ n, donc ⊥ d
float3 s_axis_of(float3 d, float3 n)
{
    float3 s = cross(d, n);
    float l2 = dot(s, s);
    if (l2 < 1e-24)
    {
        Frame f = Frame(n);
        return f.t;
    }
    return s * rsqrt(l2);
}

// Forme de Mueller d'un miroir idéal (conducteur parfait : as = −1, ap = 1, δ = −π)
static const float4 PERFECT_MIRROR_SHAPE = float4(1.0, 0.0, -1.0, 0.0);

// Conducteur n + ik aux 4 λ : (R par λ, forme par λ)
struct ConductorTerms
{
    float4 R;
    float4 a;
    float4 c;
    float4 sn;
};

ConductorTerms conductor_terms(float cos_i, float4 n, float4 k)
{
    ConductorTerms t;
    [unroll]
    for (int i = 0; i < 4; i++)
    {
        float4 f = conductor_mueller(saturate(cos_i), n[i], k[i]);
        t.R[i] = f.x;
        t.a[i] = f.y;
        t.c[i] = f.z;
        t.sn[i] = f.w;
    }
    return t;
}

float4 conductor_k(SceneData s, MaterialData m, float4 lam) { return spec_eval(s.spectra, m.k, lam); }

// Axe de transmission du polariseur (monde), rangé dans les champs albedo, ior, absorption
float3 polarizer_axis(MaterialData m) { return float3(asfloat(m.albedo), asfloat(m.ior), asfloat(m.absorption)); }

// Tirage de la BSDF. W : type de poids du chemin ; si W.polarized(), l'interaction porte
// aussi la forme de Mueller et l'axe s (sinon ces blocs disparaissent à la compilation).
BsdfSample sample_bsdf<W : IPathWeight>(SceneData s, MaterialData m, SurfacePoint sp, float3 d, float4 lam,
                                        bool hero_only, inout uint rng)
{
    BsdfSample bs;
    bs.wi = float3(0.0);
    bs.it = Interaction();
    bs.pdf = 0.0;
    bs.ok = false;
    bs.delta = false;
    bs.transmit = false;
    bs.drop = false;
    float3 wo = -d;
    if (m.kind == LAMBERT)
    {
        Frame f = Frame(sp.n);
        float3 l = sample_cosine_hemisphere(rnd(rng), rnd(rng));
        bs.wi = normalize(f.to_world(l));
        if (dot(bs.wi, sp.ng) <= 0.0) return bs;
        bs.it = Interaction(sp.refl);                       // dépolarisant
        bs.pdf = l.z * INV_PI;
        bs.ok = true;
        return bs;
    }
    if (m.kind == POLARIZER)
    {
        // Feuille polarisante idéale (Mitsuba, bsdfs/polarizer.cpp) : traversée sans
        // déviation, M = ½ [[1,1,0,0],[1,1,0,0],0,0] ; lumière non polarisée : ½.
        // Feuille inclinée (modèle de Korger et al. 2013, cité par polarizer.cpp) : l'axe
        // d'ABSORPTION a = n × axe, dans le plan de la feuille, éteint la composante du
        // champ le long de a ; le champ transmis est ⊥ a et ⊥ d : base d'axe t = d × a
        // (= ±axe à incidence normale).
        bs.wi = d;
        bs.delta = true;
        bs.transmit = true;
        bs.it = Interaction(float4(0.5));
        if (W.polarized())
        {
            float3 t = cross(d, cross(sp.n, polarizer_axis(m)));
            float l2 = dot(t, t);
            t = l2 > 1e-24 ? t * rsqrt(l2) : s_axis_of(d, sp.n);
            bs.it = Interaction(float4(0.5), float4(0.5, 1.0, 0.0, 0.0), t, wo);
        }
        bs.ok = true;
        return bs;
    }
    if (m.kind == MIRROR)
    {
        float4 R = sp.refl;
        if (m.alpha > 0.0)
        {
            Frame f = Frame(sp.n);
            float3 wol = f.to_local(wo);
            if (wol.z <= 0.0) return bs;
            float4 r = rough_mirror_sample(wol, m.alpha, rnd(rng), rnd(rng));
            if (r.w <= 0.0) return bs;
            bs.wi = f.to_world(r.xyz);
            bs.pdf = rough_mirror_f_pdf(wol, r.xyz, m.alpha).y;
            bs.it = Interaction(R * r.w);
        }
        else
        {
            bs.wi = reflect_dir(d, sp.n);
            bs.delta = true;
            bs.it = Interaction(R);
        }
        if (dot(bs.wi, sp.ng) <= 0.0) return bs;
        if (W.polarized())                                  // plan d'incidence : microfacette ou surface
            bs.it = Interaction(bs.it.weight, PERFECT_MIRROR_SHAPE,
                                s_axis_of(d, m.alpha > 0.0 ? normalize(wo + bs.wi) : sp.n), wo);
        bs.ok = true;
        return bs;
    }
    if (HAS_CONDUCTORS && m.kind == CONDUCTOR)
    {
        float g = 1.0;                                      // G1(wi) (rugueux)
        float3 h = sp.n;                                    // normale du plan d'incidence
        if (m.alpha > 0.0)
        {
            Frame f = Frame(sp.n);
            float3 wol = f.to_local(wo);
            if (wol.z <= 0.0) return bs;
            float4 r = rough_mirror_sample(wol, m.alpha, rnd(rng), rnd(rng));
            if (r.w <= 0.0) return bs;
            bs.wi = f.to_world(r.xyz);
            bs.pdf = rough_mirror_f_pdf(wol, r.xyz, m.alpha).y;
            g = r.w;
            h = normalize(wo + bs.wi);
        }
        else
        {
            bs.wi = reflect_dir(d, sp.n);
            bs.delta = true;
        }
        if (dot(bs.wi, sp.ng) <= 0.0) return bs;
        ConductorTerms t = conductor_terms(dot(wo, h), sp.refl, conductor_k(s, m, lam));
        bs.it = Interaction(t.R * g);
        if (W.polarized())
            bs.it = Interaction(t.R * g, t.a, t.c, t.sn, s_axis_of(d, h), wo);
        bs.ok = true;
        return bs;
    }
    // DIELECTRIC
    if (m.alpha > 0.0)
    {
        float eta = eta_local(sp);
        Frame f = Frame(sp.n);
        float3 wol = f.to_local(wo);
        if (wol.z <= 0.0) return bs;
        float4 r = rough_dielectric_sample(wol, eta, m.alpha, rnd(rng), rnd(rng), rnd(rng));
        if (r.w <= 0.0) return bs;
        bs.wi = f.to_world(r.xyz);
        bs.transmit = r.z < 0.0;
        if ((dot(bs.wi, sp.ng) < 0.0) != bs.transmit) return bs;
        bs.pdf = rough_dielectric_f_pdf(wol, r.xyz, eta, m.alpha).y;
        bs.it = Interaction(float4(r.w));
        if (W.polarized())
        {
            // Microfacette : h ∝ wo + wi (réflexion), eta·wi + wo (transmission), h.z > 0
            float3 hl = normalize(bs.transmit ? eta * r.xyz + wol : wol + r.xyz);
            if (hl.z < 0.0) hl = -hl;
            float doh = dot(wol, hl);
            float4 shape = bs.transmit ? fresnel_mueller_transmission(doh, 1.0 / eta)
                                       : fresnel_mueller_reflection(doh, 1.0 / eta);
            bs.it = Interaction(float4(r.w), shape, s_axis_of(d, f.to_world(hl)), wo);
        }
        bs.ok = true;
        return bs;
    }
    float4 eta = sp.front ? 1.0 / sp.refl : sp.refl;     // n_i / n_t
    float cos_i = dot(wo, sp.n);
    if (cos_i <= 0.0) return bs;
    FresnelTerms F = fresnel_dielectric(cos_i, eta.x);
    float R0 = F.R();
    bs.delta = true;
    if (rnd(rng) < R0)
    {
        bs.wi = reflect_dir(d, sp.n);
        float4 w = float4(1.0);
        bool per_lambda = is_dispersive(m) && !hero_only;   // même direction pour toutes les λ
        if (per_lambda)
        {
            w.y = fresnel_R(cos_i, eta.y) / R0;
            w.z = fresnel_R(cos_i, eta.z) / R0;
            w.w = fresnel_R(cos_i, eta.w) / R0;
        }
        bs.it = Interaction(w);
        if (W.polarized())
        {
            float4 m0 = fresnel_mueller_reflection(cos_i, eta.x);
            float4 m1 = m0, m2 = m0, m3 = m0;
            if (per_lambda)
            {
                m1 = fresnel_mueller_reflection(cos_i, eta.y);
                m2 = fresnel_mueller_reflection(cos_i, eta.z);
                m3 = fresnel_mueller_reflection(cos_i, eta.w);
            }
            bs.it = Interaction(w, float4(m0.y, m1.y, m2.y, m3.y), float4(m0.z, m1.z, m2.z, m3.z),
                                float4(m0.w, m1.w, m2.w, m3.w), s_axis_of(d, sp.n), wo);
        }
        if (dot(bs.wi, sp.ng) <= 0.0) return bs;
    }
    else
    {
        bs.wi = refract_dir(d, sp.n, eta.x, cos_i, F.cos_t);
        bs.transmit = true;
        // λ de direction différente : le héros seul continue (non dispersif : poids 1 exact)
        bs.drop = is_dispersive(m) && !hero_only;
        bs.it = Interaction(float4(1.0));
        if (W.polarized())
            bs.it = Interaction(float4(1.0), fresnel_mueller_transmission(cos_i, eta.x), s_axis_of(d, sp.n), wo);
        if (dot(bs.wi, sp.ng) >= 0.0) return bs;
    }
    bs.ok = true;
    return bs;
}

// f |cos θi| et densité de tirage pour la direction wi (NEE) ; poids nul si impossible
BsdfEval eval_bsdf<W : IPathWeight>(SceneData s, MaterialData m, SurfacePoint sp, float3 d, float3 wi, float4 lam)
{
    BsdfEval e;
    e.it = Interaction();
    e.pdf = 0.0;
    if (m.kind == LAMBERT)
    {
        float c = dot(wi, sp.n);
        if (c <= 0.0 || dot(wi, sp.ng) <= 0.0) return e;
        e.it.weight = sp.refl * (c * INV_PI);
        e.pdf = c * INV_PI;
        return e;
    }
    if (m.alpha <= 0.0) return e;
    Frame f = Frame(sp.n);
    float3 wol = f.to_local(-d);
    float3 wil = f.to_local(wi);
    if (m.kind == MIRROR || (HAS_CONDUCTORS && m.kind == CONDUCTOR))
    {
        if (dot(wi, sp.ng) <= 0.0) return e;
        float2 fp = rough_mirror_f_pdf(wol, wil, m.alpha);
        float3 h = normalize(wi - d);
        if (!HAS_CONDUCTORS || m.kind == MIRROR)
        {
            e.it = Interaction(sp.refl * (fp.x * wil.z));
            if (W.polarized())
                e.it = Interaction(e.it.weight, PERFECT_MIRROR_SHAPE, s_axis_of(d, h), -d);
        }
        else
        {
            ConductorTerms t = conductor_terms(dot(-d, h), sp.refl, conductor_k(s, m, lam));
            e.it = Interaction(t.R * (fp.x * wil.z));
            if (W.polarized())
                e.it = Interaction(e.it.weight, t.a, t.c, t.sn, s_axis_of(d, h), -d);
        }
        e.pdf = fp.y;
        return e;
    }
    if (m.kind == DIELECTRIC)
    {
        if ((dot(wi, sp.ng) < 0.0) != (wil.z < 0.0)) return e;
        float2 fp = rough_dielectric_f_pdf(wol, wil, eta_local(sp), m.alpha);
        e.it = Interaction(float4(fp.x * abs(wil.z)));
        if (W.polarized())
        {
            float eta = eta_local(sp);
            bool transmit = wil.z < 0.0;
            float3 hl = normalize(transmit ? eta * wil + wol : wol + wil);
            if (hl.z < 0.0) hl = -hl;
            float doh = dot(wol, hl);
            float4 shape = transmit ? fresnel_mueller_transmission(doh, 1.0 / eta)
                                    : fresnel_mueller_reflection(doh, 1.0 / eta);
            e.it = Interaction(e.it.weight, shape, s_axis_of(d, f.to_world(hl)), -d);
        }
        e.pdf = fp.y;
    }
    return e;
}
