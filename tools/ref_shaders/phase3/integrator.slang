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
import common;
import spectrum;
import sampling;
import throughput;
import scene;
import lights;
import materials;
import aov;

struct Settings
{
    uint max_depth;
    uint use_nee;       // 0 : NEE coupée (même image en moyenne ; tests, mesures)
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
};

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
    float4 L = float4(0.0);
    bool nee = cfg.use_nee != 0 && s.n_lights > 0;

    for (uint depth = 0; ; depth++)
    {
        Hit h;
        if (!trace_closest(s, st.o, st.d, h))
        {
            aov.miss();
            if (s.background != 0)
                L += st.beta.contribution(spec_eval(s.spectra, s.background, st.lam));
            break;
        }
        MaterialData m = s.materials[h.material];
        bool front = dot(h.ng, st.d) < 0.0;

        if (m.kind == LIGHT)
        {
            aov.light(h.material, front ? h.ng : -h.ng);
            if (front)                                       // émission d'un seul côté
            {
                float w = 1.0;
                if (!st.count_emission)
                    w = power_heuristic(st.pdf_prev, light_pdf(s, h.light, st.p_prev, h.p, st.d));
                L += st.beta.contribution(spec_eval(s.spectra, m.emission, st.lam)) * w;
            }
            break;                                           // les sources ne réfléchissent pas
        }
        if (depth == cfg.max_depth)
            break;

        SurfacePoint sp;
        sp.front = front;
        sp.ng = front ? h.ng : -h.ng;
        sp.n = front ? h.ns : -h.ns;
        if (dot(sp.n, sp.ng) <= 0.0) sp.n = sp.ng;
        sp.refl = surface_spectrum(s, m, st.lam);
        aov.surface(h.material, m, sp);

        if (m.kind == DIELECTRIC)
        {
            if (!front && m.absorption != 0)               // Beer-Lambert sur la corde parcourue
                st.beta.scale4(exp(-spec_eval(s.spectra, m.absorption, st.lam) * h.t));
            if (m.alpha > 0.0 && is_dispersive(m) && !st.hero_only)
            {
                st.beta.drop_secondaries();                  // f et directions dépendent de λ
                st.hero_only = true;
            }
        }

        // --- NEE + MIS ---
        if (nee && has_nee(m))
        {
            float u0 = rnd(rng), u1 = rnd(rng), u2 = rnd(rng);
            LightSample ls = sample_light(s, h.p, u0, u1, u2);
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
                    if (visible(s, po, v / dist, dist * (1.0 - 1e-4)))
                    {
                        float4 Le = spec_eval(s.spectra, s.lights[ls.light].emission, st.lam);
                        float w = power_heuristic(ls.pdf, e.pdf);
                        L += st.beta.contribution_via(e.it, Le) * (w / ls.pdf);
                    }
                }
            }
        }

        // --- tirage de la BSDF ---
        BsdfSample bs = sample_bsdf<W>(s, m, sp, st.d, st.lam, st.hero_only, rng);
        if (!bs.ok)
            break;
        if (bs.drop)
        {
            st.beta.drop_secondaries();
            st.hero_only = true;
        }
        st.beta.apply(bs.it);
        st.count_emission = bs.delta || !nee || !has_nee(m);
        st.pdf_prev = bs.pdf;
        st.p_prev = h.p;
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
