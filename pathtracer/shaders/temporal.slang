// Régime « en mouvement » du visualiseur (itération 3, étapes 1 et 2 ; pathtracer/temporal.py) :
// réutilisation temporelle des échantillons, dans l'esprit de SVGF.
//
//   gbuffer   un rayon primaire par pixel (centre, sans gigue) : position monde du premier
//             impact, normale d'ombrage tournée vers la caméra, n° de matériau, albédo RVB ;
//             point vu au bout de la chaîne spéculaire (étape 2)
//   temporal  reprojection de l'image courante dans la caméra précédente, historique
//             validé (matériau, normale, distance au plan), sommes plafonnées, moments de Y ;
//             pixels à chaîne : recherche du point vu (étape 2) ;
//             à l'arrêt, l'image est aussi ajoutée à l'accumulation EXACTE du Renderer
//   atrous    filtre spatial à trous guidé par la variance (normale, plan, luminance), arrêts
//             sur le point vu
//   to_oidn / oidn_to_tex   passage par OIDN (variante « oidn » du filtre spatial)
//   compose   image affichée : filtrée, exacte, ou fondu de l'une à l'autre ; exposition, sRGB
//
// Formats (textures float4) :
//   frame  (XYZ sommé, n) de l'image courante (noyau `render`, même format que `accum`)
//   gpos   (position monde, t) ; rayon perdu : (direction, −1)
//   gnrm   (normale, n° de matériau) ; rayon perdu : (0, −1)
//   hist   (XYZ sommé, n) : historique en SOMMES (pas en moyennes) : sans plafond, il
//          s'accumule exactement comme `accum`
//   mom    (Σ y, Σ y², nombre d'images, variance de y) ; y = Y moyen d'une image
//   col    (XYZ moyen, variance de y) : entrée et sortie du filtre spatial
//   vpos   (point VU, longueur du trajet) ; vu à l'infini : (direction, −1)       (étape 2)
//   vnrm   (normale vue, clé) ; vu à l'infini : (0, clé)
//
// Étape 2, historique à travers le verre : à partir d'un premier impact LISSE (verre sans
// milieu, miroir, conducteur, polariseur), le rayon du G-buffer suit la chaîne spéculaire à
// λ = 550 nm (lobe dominant de Fresnel) jusqu'au premier sommet non spéculaire : le point
// « vu ». La clé code le matériau vu et la suite des interfaces :
//   clé = matériau + 256 × sig (point vu), −1 − 256 × sig (vu à l'infini),
//   sig = nombre d'interfaces + 16 × (bits : interface i transmise),
// donc sans chaîne (sig = 0) clé = gnrm.w et vpos/vnrm = gpos/gnrm : rien ne change pour ces
// pixels. Pour les autres, l'historique est cherché autour de la reprojection de la surface :
// pixel précédent de même clé dont le point vu est le plus proche (temporal).
import common;
import scene;
import spectrum;
import optics;
import materials;
import medium;
import kernels;

static const uint CHAIN_MAX = 8;            // interfaces suivies au plus (au-delà : premier impact)
static const float CHAIN_LAMBDA = 550.0;    // λ de la chaîne (nm)
static const uint KEY_MATERIALS = 256;      // n° de matériau < 255 (temporal.py le vérifie)

struct CameraParams
{
    float3 pos;
    float3 right;           // mis à l'échelle de tan(fov/2)·aspect (Camera.basis)
    float3 up;              // mis à l'échelle de tan(fov/2)
    float3 fwd;
};

// ---------------------------------------------------------------------------------------
// G-buffer
// ---------------------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void gbuffer(uint3 tid: SV_DispatchThreadID, uniform uint2 size, uniform CameraParams cam,
             uniform SceneData scene, uniform float3 background_rgb, StructuredBuffer<float4> material_rgb,
             uniform uint through_glass,
             RWTexture2D<float4> gpos, RWTexture2D<float4> gnrm, RWTexture2D<float4> galb,
             RWTexture2D<float4> vpos, RWTexture2D<float4> vnrm)
{
    uint2 pix = tid.xy;
    if (any(pix >= size)) return;
    // même rayon que sample_pixel (kernels.slang) au centre du pixel
    float2 ndc = float2(2.0 * (float(pix.x) + 0.5) / float(size.x) - 1.0,
                        1.0 - 2.0 * (float(pix.y) + 0.5) / float(size.y));
    float3 d = normalize(cam.fwd + ndc.x * cam.right + ndc.y * cam.up);
    Hit h;
    if (!trace_closest(scene, cam.pos, d, h))
    {
        gpos[pix] = float4(d, -1.0);
        gnrm[pix] = float4(0.0, 0.0, 0.0, -1.0);
        galb[pix] = float4(background_rgb, 0.0);
        vpos[pix] = float4(d, -1.0);
        vnrm[pix] = float4(0.0, 0.0, 0.0, -1.0);
        return;
    }
    float3 n = dot(h.ns, d) > 0.0 ? -h.ns : h.ns;
    gpos[pix] = float4(h.p, h.t);
    gnrm[pix] = float4(n, float(h.material));
    galb[pix] = float4(material_rgb[h.material].xyz, 0.0);

    // point vu : premier impact, ou bout de la chaîne spéculaire
    float4 vp = float4(h.p, h.t);
    float4 vn = float4(n, float(h.material));
    if (through_glass != 0)
    {
        Hit c = h;
        float3 dc = d;
        float len = h.t;
        uint count = 0, bits = 0;
        while (true)
        {
            MaterialData m = scene.materials[c.material];
            bool front = dot(c.ng, dc) < 0.0;
            float3 ng = front ? c.ng : -c.ng;
            float3 ns = front ? c.ns : -c.ns;
            if (dot(ns, ng) <= 0.0) ns = ng;
            bool smooth = m.alpha <= 0.0;
            bool specular = (m.kind == MIRROR || m.kind == CONDUCTOR) && smooth
                            || m.kind == POLARIZER || m.kind == THIN_SHEET
                            || m.kind == DIELECTRIC && smooth && !has_medium(m);
            if (!specular)
            {
                // sommet non spéculaire : c'est le point vu
                if (count > 0)
                {
                    vp = float4(c.p, len);
                    vn = float4(dot(c.ns, dc) > 0.0 ? -c.ns : c.ns,
                                float(c.material + KEY_MATERIALS * (count + 16 * bits)));
                }
                break;
            }
            if (count == CHAIN_MAX) break;                  // chaîne trop longue : premier impact
            bool transmit;
            float3 nd;
            if (m.kind == POLARIZER)
            {
                transmit = true;                            // traversée sans déviation
                nd = dc;
            }
            else if (m.kind == THIN_SHEET)
            {
                // bulle : lobe dominant du film à 550 nm (transmission sauf film très réfléchissant)
                float cos_i = max(-dot(dc, ns), 0.0);
                FilmData f = film_of(scene, m);
                float d_f = film_thickness(f, c.p, front ? ns : -ns);
                float R = film_reflection(cos_i, 1.0, float2(spec_eval1(scene.spectra, f.ior, CHAIN_LAMBDA), 0.0),
                                          float2(1.0, 0.0), d_f, CHAIN_LAMBDA).x;
                transmit = R <= 0.5;
                nd = transmit ? dc : reflect_dir(dc, ns);
            }
            else if (m.kind == DIELECTRIC)
            {
                float n_t = spec_eval1(scene.spectra, m.ior, CHAIN_LAMBDA);
                float eta = front ? 1.0 / n_t : n_t;        // n_i / n_t
                float cos_i = max(-dot(dc, ns), 0.0);
                FresnelTerms F = fresnel_dielectric(cos_i, eta);
                float R_lobe = F.R();
                if (has_film(m) && !F.tir)                  // diélectrique traité : R du film
                {
                    FilmData f = film_of(scene, m);
                    float d_f = film_thickness(f, c.p, front ? ns : -ns);
                    R_lobe = film_reflection(cos_i, front ? 1.0 : n_t,
                                             float2(spec_eval1(scene.spectra, f.ior, CHAIN_LAMBDA), 0.0),
                                             float2(front ? n_t : 1.0, 0.0), d_f, CHAIN_LAMBDA).x;
                }
                transmit = !F.tir && R_lobe <= 0.5;         // lobe dominant ; réflexion totale : R
                nd = transmit ? refract_dir(dc, ns, eta, cos_i, F.cos_t) : reflect_dir(dc, ns);
            }
            else
            {
                transmit = false;
                nd = reflect_dir(dc, ns);
            }
            if (transmit) bits |= 1u << count;
            count++;
            dc = nd;
            if (!trace_closest(scene, offset_point(c.p, transmit ? -ng : ng), dc, c))
            {
                vp = float4(dc, -1.0);                      // vu à l'infini (fond)
                vn = float4(0.0, 0.0, 0.0, -1.0 - float(KEY_MATERIALS * (count + 16 * bits)));
                break;
            }
            len += c.t;
        }
    }
    vpos[pix] = vp;
    vnrm[pix] = vn;
}

// ---------------------------------------------------------------------------------------
// Passe temporelle
// ---------------------------------------------------------------------------------------
struct TemporalParams
{
    uint2 size;
    CameraParams prev;      // caméra de l'image précédente
    uint same_camera;       // 1 : caméra inchangée → lecture directe du même pixel (exacte)
    uint has_history;       // 0 : première image (ou historique effacé)
    float cap;              // plafond de l'historique, en échantillons (≥ 1e30 : aucun)
    float frame_cap;        // même plafond, en images (moments)
    uint still;             // 1 : caméra à l'arrêt → frame ajoutée à `accum`
    float clamp_k;          // > 0 : écrêtage des pics de l'image (k × max des voisins), sinon rien
    float normal_cos;       // cos minimal entre normales (historique valide)
    float plane_tol;        // distance au plan tolérée, relative à la distance de la caméra
    // étape 2 (pixels à chaîne spéculaire seulement)
    int search_radius;      // fenêtre de recherche : ± R pixels autour de la reprojection
    float search_k;         // seuil : k × empreinte du pixel au point vu
    float footprint;        // 2 tan(fov/2) / hauteur : empreinte d'un pixel à la distance 1
};

// Empreinte du pixel au point vu, mesurée sur le G-buffer courant : pour chaque axe, plus
// petit écart aux deux voisins de même clé (un bord ne compte pas) ; on garde le plus grand
// des deux axes, et au moins l'empreinte d'une vue directe à la même longueur de trajet.
float seen_footprint(Texture2D<float4> vpos, Texture2D<float4> vnrm, int2 pix, float4 vp, float key,
                     TemporalParams p)
{
    float fl = 0.0;
    for (int axis = 0; axis < 2; axis++)
    {
        float best = 1e30;
        for (int s = -1; s <= 1; s += 2)
        {
            int2 q = pix + (axis == 0 ? int2(s, 0) : int2(0, s));
            if (any(q < 0) || any(q >= int2(p.size)) || vnrm[q].w != key) continue;
            best = min(best, length(vpos[q].xyz - vp.xyz));
        }
        if (best < 1e30) fl = max(fl, best);
    }
    return max(fl, p.footprint * vp.w);
}

// Pixel t de l'image précédente sur la même chaîne (clé et premier matériau) ?
bool same_chain(Texture2D<float4> vnrm_prev, Texture2D<float4> gnrm_prev, int2 t, float key, float first,
                TemporalParams p)
{
    return all(t >= 0) && all(t < int2(p.size)) && vnrm_prev[t].w == key && gnrm_prev[t].w == first;
}

// Décalage sous-pixel f autour du meilleur pixel b : moindres carrés sur le gradient local du
// point vu précédent (différences centrées, ou d'un seul côté au bord de la chaîne),
// V(b) + Gx fx + Gy fy ≈ v ; un axe sans voisin n'est pas affiné ; f borné à ±1.
float2 subpixel_offset(Texture2D<float4> vpos_prev, Texture2D<float4> vnrm_prev, Texture2D<float4> gnrm_prev,
                       int2 b, float3 v, float key, float first, TemporalParams p)
{
    float3 vb = vpos_prev[b].xyz;
    float3 g[2];
    for (int a = 0; a < 2; a++)
    {
        int2 e = a == 0 ? int2(1, 0) : int2(0, 1);
        bool pl = same_chain(vnrm_prev, gnrm_prev, b + e, key, first, p);
        bool mi = same_chain(vnrm_prev, gnrm_prev, b - e, key, first, p);
        g[a] = pl && mi ? 0.5 * (vpos_prev[b + e].xyz - vpos_prev[b - e].xyz)
             : pl ? vpos_prev[b + e].xyz - vb
             : mi ? vb - vpos_prev[b - e].xyz
             : float3(0.0);
    }
    float3 r = v - vb;
    float a00 = dot(g[0], g[0]), a01 = dot(g[0], g[1]), a11 = dot(g[1], g[1]);
    float b0 = dot(g[0], r), b1 = dot(g[1], r);
    float det = a00 * a11 - a01 * a01;
    float2 f;
    if (det > 1e-6 * a00 * a11 && det > 0.0)
        f = float2(a11 * b0 - a01 * b1, a00 * b1 - a01 * b0) / det;
    else                                                    // axes dégénérés : un à un
        f = float2(a00 > 0.0 ? b0 / a00 : 0.0, a11 > 0.0 ? b1 / a11 : 0.0);
    return clamp(f, -1.0, 1.0);
}

// Même surface ? (n° de matériau, normale, distance au plan tangent du point courant)
bool consistent(float4 gp, float4 gn, float4 gp_prev, float4 gn_prev, TemporalParams p)
{
    if (gn.w != gn_prev.w) return false;
    if (gn.w < 0.0) return true;                                   // fond des deux côtés
    if (dot(gn.xyz, gn_prev.xyz) < p.normal_cos) return false;
    return abs(dot(gn.xyz, gp_prev.xyz - gp.xyz)) <= p.plane_tol * gp.w;
}

// Coordonnées (continues, centre du pixel k en k) du point monde x vu par la caméra c ;
// rayon perdu : direction (point à l'infini). false : derrière la caméra.
bool project(CameraParams c, float3 x, bool at_infinity, uint2 size, out float2 px)
{
    float3 v = at_infinity ? x : x - c.pos;
    float z = dot(v, c.fwd);
    px = float2(0.0);
    if (z <= 0.0) return false;
    float nx = dot(v, c.right) / (dot(c.right, c.right) * z);
    float ny = dot(v, c.up) / (dot(c.up, c.up) * z);
    px = float2((nx + 1.0) * 0.5 * float(size.x) - 0.5, (1.0 - ny) * 0.5 * float(size.y) - 0.5);
    return true;
}

float luminance_of(float4 f) { return f.w > 0.0 ? f.y / f.w : 0.0; }

[shader("compute")]
[numthreads(8, 8, 1)]
void temporal(uint3 tid: SV_DispatchThreadID, uniform TemporalParams p,
              Texture2D<float4> frame, Texture2D<float4> gpos, Texture2D<float4> gnrm,
              Texture2D<float4> gpos_prev, Texture2D<float4> gnrm_prev,
              Texture2D<float4> hist_prev, Texture2D<float4> mom_prev,
              Texture2D<float4> vpos, Texture2D<float4> vnrm,
              Texture2D<float4> vpos_prev, Texture2D<float4> vnrm_prev,
              RWTexture2D<float4> hist, RWTexture2D<float4> mom, RWTexture2D<float4> col,
              RWTexture2D<float4> accum)
{
    uint2 pix = tid.xy;
    if (any(pix >= p.size)) return;
    float4 f = frame[pix];
    float4 gp = gpos[pix];
    float4 gn = gnrm[pix];
    float4 vp = vpos[pix];
    float key = vnrm[pix].w;
    // premier impact lisse, chaîne suivie jusqu'à un point vu à distance finie. Vu à l'infini :
    // l'environnement est uniforme (SceneData.background), le lobe suivi apporte la même
    // luminance partout et ce qui varie vient des autres lobes (reflet de la surface…) :
    // reprojection de la surface, comme à l'étape 1 (avec la même clé). Essayé : appariement
    // par la seule clé → fausses correspondances au bord du prisme (renders/iter3_verre*.json).
    bool chain = key != gn.w && vp.w >= 0.0;
    if (p.still != 0)
        accum[pix] = accum[pix] + f;                    // mêmes opérations que le noyau render

    // écrêtage des pics (option, en mouvement) : Y ≤ k × max des voisins 3×3 de même matériau
    float3 fsum = f.xyz;
    if (p.clamp_k > 0.0 && f.w > 0.0)
    {
        float ymax = 0.0;
        uint nv = 0;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                int2 q = int2(pix) + int2(dx, dy);
                if ((dx == 0 && dy == 0) || any(q < 0) || any(q >= int2(p.size))) continue;
                if (gnrm[q].w != gn.w) continue;
                ymax = max(ymax, luminance_of(frame[q]));
                nv++;
            }
        float y = fsum.y / f.w;
        float cap = p.clamp_k * ymax;
        if (nv >= 3 && y > cap)
            fsum *= cap / y;
    }

    // historique reprojeté : 4 voisins bilinéaires validés un à un, poids renormalisés
    float4 h = float4(0.0);
    float3 m = float3(0.0);
    float wsum = 0.0;
    if (p.has_history != 0)
    {
        if (p.same_camera != 0)
        {
            if (vnrm_prev[pix].w == key && consistent(gp, gn, gpos_prev[pix], gnrm_prev[pix], p))
            {
                h = hist_prev[pix];
                m = mom_prev[pix].xyz;
                wsum = 1.0;
            }
        }
        else if (chain)
        {
            // à travers le verre : pixel précédent de même clé (et même premier matériau) dont
            // le point vu est le plus proche, autour de la reprojection de la surface, puis
            // position sous-pixel (gradient local du point vu) et lecture bilinéaire validée
            float2 q;
            if (project(p.prev, gp.xyz, false, p.size, q))
            {
                int2 c0 = int2(floor(q + 0.5));
                float thr = p.search_k * seen_footprint(vpos, vnrm, int2(pix), vp, key, p);
                float best = thr;
                int2 bt = int2(-1);
                for (int dy = -p.search_radius; dy <= p.search_radius; dy++)
                    for (int dx = -p.search_radius; dx <= p.search_radius; dx++)
                    {
                        int2 t = c0 + int2(dx, dy);
                        if (any(t < 0) || any(t >= int2(p.size))) continue;
                        if (vnrm_prev[t].w != key || gnrm_prev[t].w != gn.w) continue;
                        float dist = length(vpos_prev[t].xyz - vp.xyz);
                        if (dist <= best)
                        {
                            best = dist;
                            bt = t;
                        }
                    }
                if (bt.x >= 0)
                {
                    float2 qf = float2(bt) + subpixel_offset(vpos_prev, vnrm_prev, gnrm_prev, bt, vp.xyz, key, gn.w, p);
                    float2 q0 = floor(qf);
                    float2 fr = qf - q0;
                    float4 hs = float4(0.0);
                    float3 ms = float3(0.0);
                    for (int j = 0; j <= 1; j++)
                        for (int i = 0; i <= 1; i++)
                        {
                            int2 t = int2(q0) + int2(i, j);
                            float w = (i == 0 ? 1.0 - fr.x : fr.x) * (j == 0 ? 1.0 - fr.y : fr.y);
                            if (w <= 0.0 || !same_chain(vnrm_prev, gnrm_prev, t, key, gn.w, p)) continue;
                            if (length(vpos_prev[t].xyz - vp.xyz) > 2.0 * thr) continue;
                            hs += w * hist_prev[t];
                            ms += w * mom_prev[t].xyz;
                            wsum += w;
                        }
                    if (wsum > 1e-3)
                    {
                        h = hs / wsum;
                        m = ms / wsum;
                    }
                    else
                    {
                        h = hist_prev[bt];                  // voisins rejetés : au plus proche
                        m = mom_prev[bt].xyz;
                        wsum = 1.0;
                    }
                }
            }
        }
        else
        {
            float2 q;
            if (project(p.prev, gp.xyz, gp.w < 0.0, p.size, q))
            {
                float2 q0 = floor(q);
                float2 fr = q - q0;
                float4 hs = float4(0.0);
                float3 ms = float3(0.0);
                for (int j = 0; j <= 1; j++)
                    for (int i = 0; i <= 1; i++)
                    {
                        int2 t = int2(q0) + int2(i, j);
                        if (any(t < 0) || any(t >= int2(p.size))) continue;
                        float w = (i == 0 ? 1.0 - fr.x : fr.x) * (j == 0 ? 1.0 - fr.y : fr.y);
                        if (w <= 0.0 || vnrm_prev[t].w != key || !consistent(gp, gn, gpos_prev[t], gnrm_prev[t], p))
                            continue;
                        hs += w * hist_prev[t];
                        ms += w * mom_prev[t].xyz;
                        wsum += w;
                    }
                if (wsum > 1e-3)
                {
                    h = hs / wsum;
                    m = ms / wsum;
                }
                else
                    wsum = 0.0;
            }
        }
    }
    // plafond : l'historique garde au plus `cap` échantillons (sommes remises à l'échelle)
    if (wsum > 0.0 && h.w > p.cap)
        h *= p.cap / h.w;
    if (wsum > 0.0 && m.z > p.frame_cap)
        m *= p.frame_cap / m.z;
    if (wsum == 0.0)
    {
        h = float4(0.0);
        m = float3(0.0);
    }
    float4 hn = h + float4(fsum, f.w);
    float y = f.w > 0.0 ? fsum.y / f.w : 0.0;
    float3 mn = m + float3(y, y * y, 1.0);

    // variance de y : moments temporels, ou voisinage 3×3 de même matériau tant que
    // l'historique est court (moins de 4 images)
    float var;
    if (mn.z >= 4.0)
    {
        float mu = mn.x / mn.z;
        var = max(mn.y / mn.z - mu * mu, 0.0);
    }
    else
    {
        float s1 = 0.0, s2 = 0.0, nw = 0.0;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                int2 q = int2(pix) + int2(dx, dy);
                if (any(q < 0) || any(q >= int2(p.size)) || gnrm[q].w != gn.w) continue;
                float yq = luminance_of(frame[q]);
                s1 += yq;
                s2 += yq * yq;
                nw += 1.0;
            }
        float mu = s1 / nw;
        var = max(s2 / nw - mu * mu, 0.0);
    }
    hist[pix] = hn;
    mom[pix] = float4(mn, var);
    col[pix] = float4(hn.w > 0.0 ? hn.xyz / hn.w : float3(0.0), var);
}

// ---------------------------------------------------------------------------------------
// Filtre à trous (5 × 5, B3-spline), arrêt sur normale, plan et luminance
// ---------------------------------------------------------------------------------------
struct AtrousParams
{
    uint2 size;
    int step;               // 1, 2, 4, 8, 16
    float sigma_l;          // luminance : |Δy| / (σl √var)
    float sigma_n;          // normale : max(0, n·n')^σn
    float sigma_p;          // plan : |n·Δx| / (σp × empreinte du pixel × distance en pixels)
    float footprint;        // 2 tan(fov/2) / hauteur : empreinte d'un pixel à la distance 1
};

static const float B3[3] = { 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0 };

[shader("compute")]
[numthreads(8, 8, 1)]
void atrous(uint3 tid: SV_DispatchThreadID, uniform AtrousParams p, Texture2D<float4> col_in,
            Texture2D<float4> gnrm, Texture2D<float4> vpos, Texture2D<float4> vnrm, RWTexture2D<float4> col_out)
{
    uint2 pix = tid.xy;
    if (any(pix >= p.size)) return;
    float4 c = col_in[pix];
    // arrêts sur le point VU (= premier impact hors chaîne spéculaire) ; voisins retenus :
    // même premier matériau et même clé (même matériau vu, même suite d'interfaces)
    float first = gnrm[pix].w;
    float4 gp = vpos[pix];
    float4 gn = vnrm[pix];
    bool miss = gp.w < 0.0;
    // variance du centre adoucie (3 × 3 gaussien), comme SVGF
    float vs = 0.0, vw = 0.0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
        {
            int2 q = int2(pix) + int2(dx, dy);
            if (any(q < 0) || any(q >= int2(p.size))) continue;
            float w = (dx == 0 ? 0.5 : 0.25) * (dy == 0 ? 0.5 : 0.25);
            vs += w * col_in[q].w;
            vw += w;
        }
    float sd = sqrt(max(vs / vw, 0.0));
    float l_scale = p.sigma_l * sd + 1e-10;
    float p_scale = p.sigma_p * p.footprint * max(gp.w, 0.0);

    float3 sum = float3(0.0);
    float svar = 0.0, wsum = 0.0;
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++)
        {
            int2 q = int2(pix) + p.step * int2(dx, dy);
            if (any(q < 0) || any(q >= int2(p.size))) continue;
            float4 gnq = vnrm[q];
            if (gnq.w != gn.w || gnrm[q].w != first) continue;
            float4 cq = col_in[q];
            float w = B3[abs(dx)] * B3[abs(dy)];
            if (!miss && !(dx == 0 && dy == 0))
            {
                w *= pow(max(dot(gn.xyz, gnq.xyz), 0.0), p.sigma_n);
                float dist = length(float2(dx, dy)) * float(p.step);
                w *= exp(-abs(dot(gn.xyz, vpos[q].xyz - gp.xyz)) / (p_scale * dist + 1e-20));
            }
            w *= exp(-abs(cq.y - c.y) / l_scale);
            sum += w * cq.xyz;
            svar += w * w * cq.w;
            wsum += w;
        }
    // le centre a toujours un poids > 0 (B3 = 3/8 × 3/8, exp(0) = 1)
    col_out[pix] = float4(sum / wsum, svar / (wsum * wsum));
}

// ---------------------------------------------------------------------------------------
// Variante « oidn » : historique → tampons d'OIDN (RVB linéaire de travail), et retour
// ---------------------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void to_oidn(uint3 tid: SV_DispatchThreadID, uniform uint2 size, uniform float3 m0, uniform float3 m1,
             uniform float3 m2, Texture2D<float4> col, Texture2D<float4> gnrm, Texture2D<float4> galb,
             RWStructuredBuffer<float4> color, RWStructuredBuffer<float4> albedo,
             RWStructuredBuffer<float4> normal)
{
    uint2 pix = tid.xy;
    if (any(pix >= size)) return;
    uint i = pix.y * size.x + pix.x;
    float3 xyz = col[pix].xyz;
    color[i] = float4(max(float3(dot(m0, xyz), dot(m1, xyz), dot(m2, xyz)), 0.0), 0.0);
    albedo[i] = float4(saturate(galb[pix].xyz), 0.0);
    normal[i] = float4(gnrm[pix].w < 0.0 ? float3(0.0) : gnrm[pix].xyz, 0.0);
}

// RVB de travail (tampon d'OIDN) → XYZ (texture, w = 1) ; m0..m2 : lignes de l'inverse
[shader("compute")]
[numthreads(8, 8, 1)]
void oidn_to_tex(uint3 tid: SV_DispatchThreadID, uniform uint2 size, uniform float3 m0, uniform float3 m1,
                 uniform float3 m2, StructuredBuffer<float4> rgb, RWTexture2D<float4> out_xyz)
{
    uint2 pix = tid.xy;
    if (any(pix >= size)) return;
    float3 c = rgb[pix.y * size.x + pix.x].xyz;
    out_xyz[pix] = float4(dot(m0, c), dot(m1, c), dot(m2, c), 1.0);
}

// ---------------------------------------------------------------------------------------
// Image affichée : (1 − t) × filtrée + t × exacte ; `exact` en sommes (w = n) ou en
// moyenne (w = 1) : on divise par w dans les deux cas
// ---------------------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void compose(uint3 tid: SV_DispatchThreadID, uniform uint2 size, uniform float t, uniform float3 m0,
             uniform float3 m1, uniform float3 m2, uniform float exposure, uniform uint curve,
             Texture2D<float4> filtered, Texture2D<float4> exact, RWTexture2D<float4> output)
{
    uint2 pix = tid.xy;
    if (any(pix >= size)) return;
    float3 xyz = filtered[pix].xyz;
    if (t > 0.0)
    {
        float4 e = exact[pix];
        float3 ex = e.w > 0.0 ? e.xyz / e.w : float3(0.0);
        xyz = t >= 1.0 ? ex : lerp(xyz, ex, t);
    }
    output[pix] = display(float3(dot(m0, xyz), dot(m1, xyz), dot(m2, xyz)), exposure, curve);
}
