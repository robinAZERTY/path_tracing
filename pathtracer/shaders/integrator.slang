// Intégrateur : path tracing spectral à 4 λ hero, NEE + MIS (heuristique de puissance)
// vers plusieurs sources, roulette russe. Renvoie la radiance L(λ) aux 4 λ du chemin.
//
// Conventions (ancien moteur, ARCHITECTURE.md §3) :
// - max_depth = nombre de sommets qui diffusent ; au sommet d'indice max_depth seule
//   l'émission est comptée (complément MIS de la dernière NEE) ;
// - fond uniforme non échantillonné par la NEE (compté en entier à la sortie) ;
// - émission rencontrée : poids MIS si le rebond précédent était échantillonné (non
//   spéculaire) ET que la NEE est active ; sinon comptée en entier ;
// - roulette russe à partir du 4e sommet, q = min(0,95, max_λ β).
//
// Milieux (phase 4, HAS_MEDIA) : dans un diélectrique rempli d'un milieu, marche aléatoire
// analogique (walk_medium) ; les diffusions sont comptées à part (max_volume_events), les
// contacts avec la frontière restent des sommets de surface (max_depth). Pas de NEE depuis
// un sommet du volume (la NEE se fait aux contacts avec une frontière rugueuse, côté air).
import common;
import spectrum;
import sampling;
import throughput;
import scene;
import lights;
import materials;
import aov;
import medium;

// Constante d'édition de liens (pathtracer/device.py) : la scène contient-elle un milieu ?
// Sinon tout le code des milieux disparaît (noyau identique au bit près à la phase 3).
extern static const bool HAS_MEDIA;

// Ombres à travers les bulles (itération 3, étape 3) : constante d'édition de liens. Si vraie
// (et non polarisé), les rayons d'ombre traversent les ThinSheet avec la transmittance
// 1 − R(λ), et un chemin qui TRAVERSE une feuille la traite comme une interface nulle :
// pdf_prev, p_prev, n_prev et count_emission ne changent pas, et la traversée ne compte pas
// dans max_depth. La NEE et le tirage de la BSDF couvrent alors les mêmes chemins, pondérés
// par la même MIS (la feuille ne dévie pas). Au-delà de SHEET_CROSS_MAX traversées d'un même
// segment, le rayon d'ombre est bloqué et le chemin s'arrête (mêmes chemins des deux côtés).
extern static const bool SHEET_SHADOWS;
// Traversées de feuilles au plus par segment (8 par défaut ; davantage pour une mousse)
extern static const uint SHEET_CROSS_MAX;

// Volumes imbriqués à priorités (scène « boîte » ; Schmidt et Budge, « Simple Nested
// Dielectrics in Ray Traced Images », JGT 7(2), 2002) : constante d'édition de liens. Si
// vraie, chaque diélectrique est un VOLUME de priorité p ≥ 1 (flags >> FILM_SHIFT) ; le
// chemin garde l'ensemble des volumes où il se trouve (4 places ; place = p << 24 | compte
// << 20 | n° de matériau, 0 = libre ; le compte dit dans combien d'objets de ce matériau on
// est : des volumes d'un même matériau qui se chevauchent ne prennent qu'une place). Le
// volume courant est la place de plus haute priorité. Une surface
// d'un volume de priorité plus basse que le courant, ou d'un volume où l'on est déjà (même
// matériau), est une FAUSSE interface : la pile change, le rayon continue tout droit, rien
// ne compte dans max_depth. Sinon l'interface sépare le matériau touché et son voisin (le
// volume courant à l'entrée, celui de dessous à la sortie, l'air si aucun) : indice relatif
// n_matériau / n_voisin. Absorption et milieu : ceux du volume courant. Faux : code d'avant.
extern static const bool HAS_NESTED;
static const uint NEST_FALSE_MAX = 64;      // fausses interfaces au plus par segment (garde-fou)

static const uint VOL_CNT_ONE = 1u << 20;
static const uint VOL_CNT_MASK = 0xFu << 20;
static const uint VOL_ID_MASK = 0xFFFFFu;

bool is_volume(MaterialData m) { return HAS_NESTED && m.kind == DIELECTRIC && (m.flags & FLAG_NESTED) != 0; }
// clé d'un volume (sans compte) : priorité << 24 | n° de matériau
uint vol_entry(MaterialData m, uint id) { return ((m.flags >> FILM_SHIFT) << 24) | id; }
uint vol_material(uint e) { return e & VOL_ID_MASK; }
// clé du volume courant (0 : air)
uint vol_top(uint4 v) { return max(max(v.x, v.y), max(v.z, v.w)) & ~VOL_CNT_MASK; }
// dans combien d'objets du volume e se trouve-t-on
uint vol_count(uint4 v, uint e)
{
    for (uint i = 0; i < 4; i++)
        if (v[i] != 0 && (v[i] & ~VOL_CNT_MASK) == e)
            return (v[i] & VOL_CNT_MASK) >> 20;
    return 0;
}
bool vol_push(inout uint4 v, uint e)
{
    for (uint i = 0; i < 4; i++)
        if (v[i] != 0 && (v[i] & ~VOL_CNT_MASK) == e)
        {
            if ((v[i] & VOL_CNT_MASK) == VOL_CNT_MASK) return false;    // 15 objets emboîtés : arrêt
            v[i] += VOL_CNT_ONE;
            return true;
        }
    for (uint i = 0; i < 4; i++)
        if (v[i] == 0)
        {
            v[i] = e | VOL_CNT_ONE;
            return true;
        }
    return false;                           // 4 volumes distincts déjà : le chemin s'arrête
}
void vol_remove(inout uint4 v, uint e)
{
    for (uint i = 0; i < 4; i++)
        if (v[i] != 0 && (v[i] & ~VOL_CNT_MASK) == e)
        {
            v[i] -= VOL_CNT_ONE;
            if ((v[i] & VOL_CNT_MASK) == 0) v[i] = 0;
            return;
        }
}

bool sheet_null<W : IPathWeight>() { return SHEET_SHADOWS && HAS_FILMS && !W.polarized(); }

// Visibilité d'un rayon d'ombre (po → po + dist·dir) : 1 ou 0, ou transmittance des feuilles
// traversées (sheet_null)
float4 nee_visibility<W : IPathWeight>(SceneData s, float3 po, float3 dir, float dist, float4 lam)
{
    if (!sheet_null<W>())
        return visible(s, po, dir, dist) ? float4(1.0) : float4(0.0);
    float4 T = float4(1.0);
    float3 o = po;
    float rem = dist;
    for (uint i = 0; i <= SHEET_CROSS_MAX; i++)
    {
        Hit h;
        if (!trace_closest(s, o, dir, h) || h.t >= rem)
            return T;
        MaterialData m = s.materials[h.material];
        if (m.kind != THIN_SHEET || i == SHEET_CROSS_MAX)
            return float4(0.0);
        SurfacePoint sp = make_surface_point(h, dir);
        float cos_i = dot(-dir, sp.n);
        if (cos_i <= 0.0)
            return float4(0.0);
        FilmAt f = film_at(s, m, h.p, outward_normal(sp), lam);
        ConductorTerms t = film_reflection_terms(cos_i, float4(1.0), f.n1, float4(1.0), float4(0.0), f.d, lam);
        T *= 1.0 - t.R;
        o = offset_point(h.p, -sp.ng);
        rem -= h.t;
    }
    return float4(0.0);
}

// Diagnostic (phase 4, étape 3 ; shaders/diag.slang) : masque de constantes d'édition de
// liens, 0 dans tous les noyaux du moteur (code éliminé, mêmes bits).
extern static const uint DIAG;
static const uint DIAG_ALL_LIGHTS = 1;      // NEE vers toutes les sources (oracle)
static const uint DIAG_SPLIT = 2;           // re-graine à la 1re diffusion (dédoublement)
static const uint DIAG_COUNT = 4;           // compteurs de NEE par classe de face
static const uint DIAG_CLASS = 8;           // part des chemins caustiques (diffus → spéculaire(s) → source)
static bool diag_diffuse_seen = false;      // un sommet non spéculaire déjà rencontré
static bool diag_spec_after = false;        // spéculaire(s) depuis le dernier sommet non spéculaire
static float4 diag_caustic = float4(0.0);   // L des chemins caustiques (émission atteinte par tirage)
static uint diag_split_key = 0;             // ≠ 0 : clé de la continuation
static float4 diag_nee[4] = { float4(0.0), float4(0.0), float4(0.0), float4(0.0) };   // (tirés, visibles, Σ L·ȳ, 0) par classe

uint diag_face_class(MaterialData m, float3 ng_world)
{
    if (m.kind != DIELECTRIC || !has_medium(m)) return 3;
    return ng_world.z < -0.5 ? 0 : (ng_world.z > 0.5 ? 1 : 2);
}

// NEE vers une source donnée (densité sans pmf) ; renvoie la contribution, compte le rayon
float4 diag_nee_one<W : IPathWeight>(SceneData s, MaterialData m, SurfacePoint sp, PathState<W> st,
                                      float3 p, bool front, uint l, float u1, float u2, uint cls, bool all)
{
    LightSample ls = all ? sample_given_light(s, l, p, u1, u2) : sample_light(s, p, float3(0.0), 0.0, u1, u2);
    float4 c = float4(0.0);
    if (!ls.ok) return c;
    BsdfEval e = eval_bsdf<W>(s, m, sp, st.d, ls.wi, st.lam);
    bool side_ok = m.kind != DIELECTRIC || ((dot(ls.wi, sp.ng) > 0.0) == front);
    if (side_ok && e.pdf > 0.0 && max4(e.it.weight) > 0.0)
    {
        if ((DIAG & DIAG_COUNT) != 0) diag_nee[cls].x += 1.0;
        float3 po = offset_point(p, dot(ls.wi, sp.ng) > 0.0 ? sp.ng : -sp.ng);
        float3 v = (p + ls.dist * ls.wi) - po;
        float dist = length(v);
        float4 vis = nee_visibility<W>(s, po, v / dist, dist * (1.0 - 1e-4), st.lam);
        if (max4(vis) > 0.0)
        {
            float4 Le = spec_eval(s.spectra, s.lights[ls.light].emission, st.lam);
            c = st.beta.contribution_via(e.it, Le) * vis * (power_heuristic(ls.pdf, e.pdf) / ls.pdf);
            if ((DIAG & DIAG_COUNT) != 0)
            {
                diag_nee[cls].y += 1.0;
                diag_nee[cls].z += dot(c, cie_y(st.lam));
            }
        }
    }
    return c;
}

struct Settings
{
    uint max_depth;
    uint use_nee;       // 0 : NEE coupée (même image en moyenne ; tests, mesures)
    uint max_volume_events;     // diffusions dans un milieu, comptées à part de max_depth
};

struct PathState<W : IPathWeight>
{
    float3 o;
    float3 d;
    float4 lam;             // λ[0] = héros (pilote la géométrie)
    W beta;                 // poids : scalaire par λ, ou covecteur de Stokes par λ (throughput.slang)
    bool hero_only;         // λ secondaires abandonnées
    bool count_emission;    // émission suivante comptée en entier (pas de MIS)
    float pdf_prev;         // densité BSDF du dernier rebond (angle solide)
    float3 p_prev;          // dernier sommet (densité de la source en angle solide)
    float3 n_prev;          // sa normale d'importance (arbre de sources, LIGHT_TREE seulement)
    // Milieux (HAS_MEDIA seulement ; éliminés sinon)
    bool in_medium;         // le segment courant est dans le milieu de `med`
    MediumCoeffs med;
    float4 r;               // MIS spectrale : rapports p_k / p_héros des densités du CHEMIN, moyenne 1
    uint n_vol;             // diffusions déjà faites
    uint4 vol;              // pile des volumes imbriqués (HAS_NESTED seulement)
};

// Milieu du volume courant (HAS_NESTED) : après chaque changement de la pile
void vol_set_medium<W : IPathWeight>(SceneData s, inout PathState<W> st)
{
    if (!HAS_MEDIA) return;
    uint top = vol_top(st.vol);
    if (top == 0)
    {
        st.in_medium = false;
        return;
    }
    MaterialData mv = s.materials[vol_material(top)];
    st.in_medium = has_medium(mv);
    if (st.in_medium)
        st.med = medium_coeffs(s, mv, st.lam);
}

// MIS spectrale à un échantillon, à l'échelle du chemin (Wilkie et al., EGSR 2014 ;
// pbrt-v4, VolPathIntegrator, rapports r_u) : la distance est tirée au σt du héros, mais
// chacune des 4 λ aurait pu être le héros (même loi pour le quadruplet) ; l'estimateur de
// λ_j est f_j / moyenne_k p_k(chemin). On garde β_j = f_j / moyenne_k p_k et r_k = p_k / p_0
// cumulés, renormalisés à moyenne 1 après chaque événement. Une moyenne des densités
// SEGMENT par SEGMENT serait biaisée : le héros ne change pas le long du chemin.
// Héros seul (λ secondaires abandonnées) : densité du héros seule, r ignoré.
void mis_update<W : IPathWeight>(inout PathState<W> st, float4 f, float4 p, bool depolarize)
{
    float4 w;
    if (st.hero_only)
        w = f / p.x;
    else
    {
        float4 r = st.r * (p / p.x);
        float m = 0.25 * (r.x + r.y + r.z + r.w);
        st.r = r / m;
        w = f / (p.x * m);
    }
    if (depolarize)
        st.beta.apply(Interaction(w));          // diffusion : dépolarisante (README, phase 4)
    else
        st.beta.scale4(w);
}

// Abandon des λ secondaires après une marche dans un milieu : l'estimateur du héros seul
// est 4 f_0 / p_0 = 4 β_0 · moyenne(r) / r_0 (pbrt-v4 fait de même avec r_u).
void drop_with_mis<W : IPathWeight>(inout PathState<W> st)
{
    if (HAS_MEDIA)
    {
        st.beta.scale(1.0 / st.r.x);
        st.r = float4(1.0);
    }
    st.beta.drop_secondaries();
    st.hero_only = true;
}

// Marche dans le milieu depuis st.o le long de st.d, h étant le prochain contact (la
// frontière) : diffusions jusqu'à atteindre la frontière. Renvoie false si le chemin
// s'arrête (roulette, plafond de diffusions, sortie sans contact).
bool walk_medium<W : IPathWeight>(SceneData s, Settings cfg, inout PathState<W> st, inout Hit h,
                                   inout bool hit, inout uint rng)
{
    for (;;)
    {
        if (!hit)
            return true;                        // maillage non fermé : traité comme une sortie
        float t = -log(1.0 - rnd(rng)) / st.med.st.x;
        if (t >= h.t)
        {
            float4 T = exp(-st.med.st * h.t);
            mis_update(st, T, T, false);        // frontière atteinte : T_j / moyenne_k T_k
            return true;
        }
        if (st.n_vol >= cfg.max_volume_events)
            return false;                       // plafond (biais : mesuré, README)
        st.n_vol++;
        if ((DIAG & DIAG_SPLIT) != 0 && st.n_vol == 1 && diag_split_key != 0)
            rng = hash2(rng, diag_split_key);  // diagnostic : continuation k (diag.slang)
        float4 T = exp(-st.med.st * t);
        float u1 = rnd(rng), u2 = rnd(rng);
        if (PHASE_TEST != 0)
        {
            // mesure seulement (Rayleigh, medium.slang) : jamais compilé dans le moteur
            mis_update(st, st.med.ss * T, st.med.st * T, PHASE_TEST == 2 || !W.polarized());
            float3 d_new = rayleigh_sample(st.d, u1, u2);
            if (PHASE_TEST == 1 && W.polarized())
            {
                float c = dot(st.d, d_new);
                float3 sa = cross(st.d, d_new);
                float l2 = dot(sa, sa);
                Frame fr = Frame(st.d);
                sa = l2 > 1e-12 ? sa / sqrt(l2) : fr.t;
                float den = 1.0 + c * c;
                st.beta.apply(Interaction(float4(1.0), float4((1.0 - c * c) / den), float4(2.0 * c / den),
                                          float4(0.0), sa, -st.d));
            }
            st.o = st.o + t * st.d;
            st.d = d_new;
        }
        else
        {
            mis_update(st, st.med.ss * T, st.med.st * T, true);
            st.o = st.o + t * st.d;
            st.d = hg_sample(st.d, st.med.g, u1, u2);
        }
        st.count_emission = true;               // pas de NEE depuis le volume
        // roulette : seulement si le poids a baissé (albédo < 1), sans plafond
        float q = st.beta.max_component();
        if (q < 1.0)
        {
            if (q <= 0.0 || rnd(rng) >= q)
                return false;
            st.beta.scale(1.0 / q);
        }
        hit = trace_closest(s, st.o, st.d, h);
    }
    return false;
}

// W = ScalarWeight (non polarisé) ou StokesWeight (polarisé) : spécialisé à la compilation.
// beta : poids initial (analyseur de la caméra en mode polarisé).
// A = NoAov (rendu brut : aucun code ajouté) ou FirstHitAov (albédo, normale ; aov.slang).
float4 trace_path<W : IPathWeight, A : IAov>(SceneData s, Settings cfg, float3 o, float3 d, float4 lam, W beta,
                                             inout uint rng, inout A aov)
{
    PathState<W> st;
    st.o = o;
    st.d = d;
    st.lam = lam;
    st.beta = beta;
    st.hero_only = false;
    st.count_emission = true;
    st.pdf_prev = 0.0;
    st.p_prev = o;
    st.n_prev = float3(0.0);
    st.in_medium = false;
    st.r = float4(1.0);
    st.n_vol = 0;
    st.vol = uint4(0);                      // la caméra est dans l'air
    float4 L = float4(0.0);
    if ((DIAG & DIAG_CLASS) != 0)
    {
        diag_diffuse_seen = false;
        diag_spec_after = false;
        diag_caustic = float4(0.0);
    }
    bool nee = cfg.use_nee != 0 && s.n_lights > 0;
    uint n_pass = 0;                // traversées de feuilles du segment courant (sheet_null)
    uint n_false = 0;               // fausses interfaces du segment courant (HAS_NESTED)

    for (uint depth = 0; ; depth++)
    {
        Hit h;
        bool hit = trace_closest(s, st.o, st.d, h);
        if (HAS_MEDIA && st.in_medium)
        {
            if (!walk_medium(s, cfg, st, h, hit, rng))
                break;
        }
        if (!hit)
        {
            aov.miss();
            if (s.background != 0)
                L += st.beta.contribution(spec_eval(s.spectra, s.background, st.lam));
            break;
        }
        MaterialData m = s.materials[h.material];
        bool front = dot(h.ng, st.d) < 0.0;
        if (HAS_NESTED)
        {
            // Beer-Lambert du volume courant sur le segment parcouru
            uint top = vol_top(st.vol);
            if (top != 0)
            {
                MaterialData mv = s.materials[vol_material(top)];
                if (mv.absorption != 0)
                    st.beta.scale4(exp(-spec_eval(s.spectra, mv.absorption, st.lam) * h.t));
            }
        }

        if (m.kind == LIGHT)
        {
            aov.light(h.material, front ? h.ng : -h.ng);
            if (front)                                       // émission d'un seul côté
            {
                float w = 1.0;
                if (!st.count_emission)
                {
                    float pl = light_pdf(s, h.light, st.p_prev, st.n_prev, h.p, st.d);
                    if ((DIAG & DIAG_ALL_LIGHTS) != 0)
                        pl /= s.lights[h.light].pmf;           // oracle : toutes les sources
                    w = power_heuristic(st.pdf_prev, pl);
                }
                L += st.beta.contribution(spec_eval(s.spectra, m.emission, st.lam)) * w;
                if ((DIAG & DIAG_CLASS) != 0 && diag_spec_after)
                    diag_caustic += st.beta.contribution(spec_eval(s.spectra, m.emission, st.lam)) * w;
            }
            break;                                           // les sources ne réfléchissent pas
        }

        // --- volumes imbriqués : fausse interface, ou voisin d'une vraie ---
        uint vol_e = 0;                 // ≠ 0 : vraie interface d'un volume (entrée de la pile)
        float4 n_other = float4(1.0);   // indice du voisin (air : 1)
        if (is_volume(m))
        {
            uint top = vol_top(st.vol);
            uint e = vol_entry(m, h.material);
            uint cnt = vol_count(st.vol, e);
            bool fake;
            uint other;
            if (front)
            {
                fake = cnt > 0 || (e >> 24) < (top >> 24);  // déjà dedans, ou caché par plus prioritaire
                other = top;
            }
            else
            {
                fake = cnt > 1 || (cnt == 1 && top != e);   // encore dedans, ou pas le volume courant
                uint4 rest = st.vol;
                vol_remove(rest, e);
                other = vol_top(rest);
            }
            if (!fake)
            {
                // même indice des deux côtés (poche d'air ↔ air) : aucune réflexion, traversée
                // droite ; traitée comme une fausse interface (pas de sommet, pas de tirage)
                uint ior_other = other != 0 ? s.materials[vol_material(other)].ior : 0;
                float4 n_m = spec_eval(s.spectra, m.ior, st.lam);
                n_other = other != 0 ? spec_eval(s.spectra, ior_other, st.lam) : float4(1.0);
                fake = all(n_m == n_other) && !has_medium(m) && (other == 0 || !has_medium(s.materials[vol_material(other)]));
            }
            if (fake)
            {
                if (n_false >= NEST_FALSE_MAX) break;
                n_false++;
                if (front)
                {
                    if (!vol_push(st.vol, e)) break;
                }
                else
                    vol_remove(st.vol, e);
                vol_set_medium(s, st);
                st.o = offset_point(h.p, front ? -h.ng : h.ng);
                depth--;                                    // uint : repli, puis ++ en fin de tour
                continue;
            }
            vol_e = e;
            if (other != 0 && is_dispersive(s.materials[vol_material(other)]))
                m.flags |= FLAG_DISPERSIVE;                 // n_rel dépend de λ dès qu'un côté en dépend
        }
        // une feuille traversée ne compte pas dans max_depth (sheet_null) : au dernier sommet, elle
        // peut encore être traversée (pas réfléchie), comme le rayon d'ombre de la NEE précédente
        bool null_sheet = sheet_null<W>() && m.kind == THIN_SHEET;
        // ≥ et non == : un sommet compté en trop (erreur) ne doit pas faire sauter la limite
        if (depth >= cfg.max_depth && !null_sheet)
            break;

        SurfacePoint sp = make_surface_point(h, st.d);
        sp.refl = surface_spectrum(s, m, st.lam);
        if (vol_e != 0)
            sp.refl /= n_other;                             // indice relatif n_matériau / n_voisin
        aov.surface(h.material, m, sp);

        if (m.kind == DIELECTRIC)
        {
            if (!HAS_NESTED && !front && m.absorption != 0)  // Beer-Lambert sur la corde parcourue
                st.beta.scale4(exp(-spec_eval(s.spectra, m.absorption, st.lam) * h.t));
            if (m.alpha > 0.0 && is_dispersive(m) && !st.hero_only)
                drop_with_mis(st);                           // f et directions dépendent de λ
        }

        // --- NEE + MIS ---
        // normale d'importance (arbre de sources) : côté où la BSDF accepte wi en NEE (côté
        // air pour un diélectrique touché de l'intérieur : voir side_ok)
        float3 n_imp = (m.kind == DIELECTRIC && !front) ? -sp.ng : sp.ng;
        if (DIAG != 0 && nee && has_nee(m))
        {
            // diagnostic : NEE vers toutes les sources, ou NEE ordinaire comptée
            uint cls = diag_face_class(m, sp.ng * (front ? 1.0 : -1.0));
            if ((DIAG & DIAG_ALL_LIGHTS) != 0)
            {
                for (uint l = 0; l < s.n_lights; l++)
                {
                    float u1 = rnd(rng), u2 = rnd(rng);
                    L += diag_nee_one(s, m, sp, st, h.p, front, l, u1, u2, cls, true);
                }
            }
            else
            {
                float u0 = rnd(rng), u1 = rnd(rng), u2 = rnd(rng);
                LightSample ls0 = sample_light(s, h.p, n_imp, u0, u1, u2);
                if (ls0.ok)
                {
                    // même tirage que la NEE ordinaire (u0 choisit la source)
                    BsdfEval e = eval_bsdf<W>(s, m, sp, st.d, ls0.wi, st.lam);
                    bool side_ok = m.kind != DIELECTRIC || ((dot(ls0.wi, sp.ng) > 0.0) == front);
                    if (side_ok && e.pdf > 0.0 && max4(e.it.weight) > 0.0)
                    {
                        if ((DIAG & DIAG_COUNT) != 0) diag_nee[cls].x += 1.0;
                        float3 po = offset_point(h.p, dot(ls0.wi, sp.ng) > 0.0 ? sp.ng : -sp.ng);
                        float3 v = (h.p + ls0.dist * ls0.wi) - po;
                        float dist = length(v);
                        float4 vis = nee_visibility<W>(s, po, v / dist, dist * (1.0 - 1e-4), st.lam);
                        if (max4(vis) > 0.0)
                        {
                            float4 Le = spec_eval(s.spectra, s.lights[ls0.light].emission, st.lam);
                            float4 c = st.beta.contribution_via(e.it, Le) * vis * (power_heuristic(ls0.pdf, e.pdf) / ls0.pdf);
                            L += c;
                            if ((DIAG & DIAG_COUNT) != 0)
                            {
                                diag_nee[cls].y += 1.0;
                                diag_nee[cls].z += dot(c, cie_y(st.lam));
                            }
                        }
                    }
                }
            }
        }
        else if (nee && has_nee(m))
        {
            float u0 = rnd(rng), u1 = rnd(rng), u2 = rnd(rng);
            LightSample ls = sample_light(s, h.p, n_imp, u0, u1, u2);
            if (ls.ok)
            {
                BsdfEval e = eval_bsdf<W>(s, m, sp, st.d, ls.wi, st.lam);
                // côté air seulement pour un diélectrique (aucune source dans un objet)
                bool side_ok = m.kind != DIELECTRIC || ((dot(ls.wi, sp.ng) > 0.0) == front);
                if (side_ok && e.pdf > 0.0 && max4(e.it.weight) > 0.0)
                {
                    float3 po = offset_point(h.p, dot(ls.wi, sp.ng) > 0.0 ? sp.ng : -sp.ng);
                    float3 v = (h.p + ls.dist * ls.wi) - po;
                    float dist = length(v);
                    float4 vis = nee_visibility<W>(s, po, v / dist, dist * (1.0 - 1e-4), st.lam);
                    if (max4(vis) > 0.0)
                    {
                        float4 Le = spec_eval(s.spectra, s.lights[ls.light].emission, st.lam);
                        float w = power_heuristic(ls.pdf, e.pdf);
                        L += st.beta.contribution_via(e.it, Le) * vis * (w / ls.pdf);
                    }
                }
            }
        }

        // --- tirage de la BSDF ---
        BsdfSample bs = sample_bsdf<W>(s, m, sp, st.d, st.lam, st.hero_only, rng);
        if (!bs.ok)
            break;
        if (null_sheet)
        {
            if (!bs.pass)
            {
                if (depth == cfg.max_depth) break;          // réflexion : sommet ordinaire, au-delà de max_depth
            }
            else
            {
                if (n_pass >= SHEET_CROSS_MAX) break;       // trop de traversées (rayon d'ombre bloqué aussi)
                // interface nulle : direction, MIS et profondeur inchangées
                n_pass++;
                st.beta.apply(bs.it);
                st.o = offset_point(h.p, -sp.ng);
                depth--;                                    // uint : repli, puis ++ en fin de tour
                continue;
            }
        }
        n_pass = 0;
        n_false = 0;
        if (bs.drop)
            drop_with_mis(st);
        st.beta.apply(bs.it);
        if ((DIAG & DIAG_CLASS) != 0)
        {
            if (!bs.delta)
            {
                diag_diffuse_seen = true;
                diag_spec_after = false;
            }
            else if (diag_diffuse_seen)
                diag_spec_after = true;
        }
        if (vol_e != 0)
        {
            if (bs.transmit)
            {
                if (front)
                {
                    if (!vol_push(st.vol, vol_e)) break;
                }
                else
                    vol_remove(st.vol, vol_e);
                vol_set_medium(s, st);
            }
        }
        else if (!HAS_NESTED && HAS_MEDIA && m.kind == DIELECTRIC && has_medium(m))
        {
            // dedans après l'interaction : entrée (de face, transmis) ou réflexion interne
            st.in_medium = front == bs.transmit;
            if (st.in_medium && front)
                st.med = medium_coeffs(s, m, st.lam);
        }
        st.count_emission = bs.delta || !nee || !has_nee(m);
        st.pdf_prev = bs.pdf;
        st.p_prev = h.p;
        st.n_prev = n_imp;
        st.o = offset_point(h.p, bs.transmit ? -sp.ng : sp.ng);
        st.d = bs.wi;

        // --- roulette russe ---
        if (depth >= 3)
        {
            float q = min(0.95, st.beta.max_component());
            if (q <= 0.0 || rnd(rng) >= q)
                break;
            st.beta.scale(1.0 / q);
        }
    }
    return L;
}
