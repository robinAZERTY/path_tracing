// Poids du chemin et interactions.
//
// Le poids est un type générique de l'intégrateur (IPathWeight), choisi à la compilation :
// - ScalarWeight (non polarisé, phase 1) : un débit par λ (float4) ;
// - StokesWeight (polarisé, phase 2) : pour chaque λ, le COVECTEUR de Stokes r de
//   l'analyseur de la caméra ramené au sommet courant. La caméra mesure r·S, où S est le
//   vecteur de Stokes de la lumière arrivant le long du rayon ; à chaque interaction de
//   matrice de Mueller M (lumière entrante → sortante), r ← r·M (après changement de
//   repère). Les sources étant non polarisées, une source de radiance Le apporte r0·Le.
//   16 flottants (4 λ × 4) au lieu de la matrice complète (64) : l'analyseur est fixé avant
//   le rendu. Pour un analyseur physique (r0 ≥ |r1..3|), la propriété est conservée par
//   toute matrice de Mueller physique (le cône de Stokes est autodual) : roulette sur r0.
// L'intégrateur ne modifie le poids QUE par les méthodes de IPathWeight.
//
// Repères (Mitsuba 3) : un vecteur de Stokes se rapporte à un axe x ⊥ à la direction de
// propagation ω de la lumière, y = ω × x ; S1 > 0 : polarisé selon x ; S3 > 0 : circulaire
// droite (Chipman ; Mitsuba, mueller.h, right_circular_polarizer).

static const uint INTERACTION_DEPOLARIZING = 0;   // Lambert : M = m00 diag(1, 0, 0, 0)
static const uint INTERACTION_MUELLER = 1;        // forme de Fresnel (optics.slang), axe s_axis

struct Interaction
{
    float4 weight;      // m00 par λ : f |cos| / pdf (tirage) ou f |cos| (évaluation) ; poids non polarisé
    float4 a;           // forme normalisée par λ : M = m00 [[1,a,0,0],[a,1,0,0],[0,0,c,sn],[0,0,−sn,c]]
    float4 c;
    float4 sn;
    float3 s_axis;      // axe x unitaire des repères d'entrée et de sortie (normale au plan d'incidence)
    float3 wo;          // direction de propagation de la lumière SORTANTE (vers la caméra : −d)
    uint type;

    __init()
    {
        weight = float4(0.0);
        a = float4(0.0);
        c = float4(1.0);
        sn = float4(0.0);
        s_axis = float3(1.0, 0.0, 0.0);
        wo = float3(0.0, 0.0, 1.0);
        type = INTERACTION_DEPOLARIZING;
    }

    // Interaction dépolarisante (Lambert)
    __init(float4 w)
    {
        this = Interaction();
        weight = w;
    }

    // Interaction de Fresnel : forme (a, c, sn) par λ
    __init(float4 w, float4 a_, float4 c_, float4 sn_, float3 axis, float3 wo_)
    {
        weight = w;
        a = a_;
        c = c_;
        sn = sn_;
        s_axis = axis;
        wo = wo_;
        type = INTERACTION_MUELLER;
    }

    // Même forme (a, c, sn) = shape.yzw pour les 4 λ
    __init(float4 w, float4 shape, float3 axis, float3 wo_)
    {
        this = Interaction(w, float4(shape.y), float4(shape.z), float4(shape.w), axis, wo_);
    }
};

interface IPathWeight
{
    // Les BSDF ne calculent la forme de Mueller que si polarized() (constante de compilation :
    // le noyau non polarisé garde exactement le code de la phase 1)
    static bool polarized();
    // Poids initial ; analyzer : covecteur de l'analyseur dans la base d'axe x (caméra)
    static This start(float4 analyzer, float3 x);
    [mutating] void apply(Interaction it);
    [mutating] void scale(float k);
    [mutating] void scale4(float4 k);
    // Abandon des λ secondaires (réfraction dispersive : directions différentes) :
    // estimateur du héros seul, poids ×4 (sans biais, comme pbrt-v4)
    [mutating] void drop_secondaries();
    float max_component();
    // Radiance mesurée (par λ) d'un émetteur NON polarisé de radiance Le vu directement,
    // ou à travers une interaction supplémentaire (NEE)
    float4 contribution(float4 Le);
    float4 contribution_via(Interaction it, float4 Le);
};

struct ScalarWeight : IPathWeight
{
    float4 s;           // débit par λ

    __init() { s = float4(1.0); }
    static bool polarized() { return false; }
    static ScalarWeight start(float4 analyzer, float3 x) { return ScalarWeight(); }

    [mutating] void apply(Interaction it) { s *= it.weight; }
    [mutating] void scale(float k) { s *= k; }
    [mutating] void scale4(float4 k) { s *= k; }
    [mutating] void drop_secondaries() { s = float4(4.0 * s.x, 0.0, 0.0, 0.0); }
    float max_component() { return max(max(s.x, s.y), max(s.z, s.w)); }
    float4 contribution(float4 Le) { return s * Le; }
    float4 contribution_via(Interaction it, float4 Le) { return s * it.weight * Le; }
};

struct StokesWeight : IPathWeight
{
    float4 r0;          // composantes du covecteur, chacune sur les 4 λ
    float4 r1;
    float4 r2;
    float4 r3;
    float3 x;           // axe de référence courant (⊥ à la direction de la lumière)

    static bool polarized() { return true; }
    static StokesWeight start(float4 analyzer, float3 axis)
    {
        StokesWeight w;
        w.r0 = float4(analyzer.x);
        w.r1 = float4(analyzer.y);
        w.r2 = float4(analyzer.z);
        w.r3 = float4(analyzer.w);
        w.x = axis;
        return w;
    }

    // (r1, r2) exprimés dans la base d'axe it.s_axis (même direction it.wo) : S_x = R(θ) S_s
    // avec R = rotate_stokes_basis(ω, s, x) de Mitsuba (θ = angle signé de s vers x autour de
    // ω, R = [[1,0,0,0],[0,C,S,0],[0,−S,C,0],[0,0,0,1]], C = cos 2θ, S = sin 2θ) ; la mesure
    // r·S étant invariante, r_s = r_x · R.
    void rotated(Interaction it, out float4 q1, out float4 q2)
    {
        float cs = dot(it.s_axis, x);
        float sn = dot(it.wo, cross(it.s_axis, x));
        float C = cs * cs - sn * sn;
        float S = 2.0 * cs * sn;
        q1 = r1 * C - r2 * S;
        q2 = r1 * S + r2 * C;
    }

    [mutating] void apply(Interaction it)
    {
        if (it.type == INTERACTION_DEPOLARIZING)
        {
            r0 *= it.weight;
            r1 = float4(0.0);
            r2 = float4(0.0);
            r3 = float4(0.0);
            return;
        }
        float4 q1, q2;
        rotated(it, q1, q2);
        // r ← r·M (vecteur ligne) : (rM)_j = Σ_i r_i M_ij
        float4 n0 = it.weight * (r0 + it.a * q1);
        float4 n1 = it.weight * (it.a * r0 + q1);
        float4 n2 = it.weight * (it.c * q2 - it.sn * r3);
        float4 n3 = it.weight * (it.sn * q2 + it.c * r3);
        r0 = n0;
        r1 = n1;
        r2 = n2;
        r3 = n3;
        x = it.s_axis;                // repère d'entrée : axe s, direction de la lumière entrante
    }

    [mutating] void scale(float k) { r0 *= k; r1 *= k; r2 *= k; r3 *= k; }
    [mutating] void scale4(float4 k) { r0 *= k; r1 *= k; r2 *= k; r3 *= k; }

    [mutating] void drop_secondaries()
    {
        r0 = float4(4.0 * r0.x, 0.0, 0.0, 0.0);
        r1 = float4(4.0 * r1.x, 0.0, 0.0, 0.0);
        r2 = float4(4.0 * r2.x, 0.0, 0.0, 0.0);
        r3 = float4(4.0 * r3.x, 0.0, 0.0, 0.0);
    }

    float max_component() { return max(max(r0.x, r0.y), max(r0.z, r0.w)); }

    float4 contribution(float4 Le) { return r0 * Le; }

    // (r·M)_0 · Le : seule la première colonne de M agit sur une lumière non polarisée
    float4 contribution_via(Interaction it, float4 Le)
    {
        if (it.type == INTERACTION_DEPOLARIZING)
            return r0 * it.weight * Le;
        float4 q1, q2;
        rotated(it, q1, q2);
        return it.weight * (r0 + it.a * q1) * Le;
    }
};
