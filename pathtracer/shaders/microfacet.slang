// Microfacettes GGX (Walter, Marschner, Li, Torrance, EGSR 2007), repris de l'ancien
// noyau (backup/projet_2026-12-07/pathtracer/kernel_src.py, §3.4 de ARCHITECTURE.md).
//
// Repère local : z = normale tournée vers le côté d'où vient le chemin (wo.z > 0) ;
// eta = n(côté opposé) / n(côté de wo). Ombrage-masquage de Smith séparable
// G = G1(wo) G1(wi) (éq. 23). Convention de transport : pas de facteur (n₂/n₁)² à la
// traversée (BTDF « importance » de pbrt-v4), comme la réfraction lisse (poids 1) :
// exact car caméra et sources sont dans l'air.
import common;
import optics;

// D(h) = 1 / (π α² ((hx² + hy²)/α² + hz²)²) : éq. 33 écrite sans tan² (stable en float32)
float ggx_D(float3 h, float alpha)
{
    if (h.z <= 0.0) return 0.0;
    float a2 = alpha * alpha;
    float k = (h.x * h.x + h.y * h.y) / a2 + h.z * h.z;
    return 1.0 / (PI * a2 * k * k);
}

// Smith pour GGX (éq. 34) : 2 / (1 + √(1 + α² tan²θ)) ; v de part ou d'autre du plan
float ggx_G1(float3 v, float alpha)
{
    float z2 = v.z * v.z;
    if (z2 <= 0.0) return 0.0;
    return 2.0 / (1.0 + sqrt(1.0 + alpha * alpha * (v.x * v.x + v.y * v.y) / z2));
}

// Normale tirée selon les normales VISIBLES depuis v (v.z > 0) :
// densité G1(v) max(0, v·h) D(h) / v.z (Heitz, JCGT 7(4), 2018)
float3 ggx_sample_vndf(float3 v, float alpha, float u1, float u2)
{
    float3 vh = normalize(float3(alpha * v.x, alpha * v.y, v.z));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    float3 t1 = lensq > 0.0 ? float3(-vh.y, vh.x, 0.0) / sqrt(lensq) : float3(1.0, 0.0, 0.0);
    float3 t2 = cross(vh, t1);
    float r = sqrt(u1);
    float phi = TWO_PI * u2;
    float p1 = r * cos(phi);
    float p2 = r * sin(phi);
    float s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
    float p3 = sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2));
    float3 nh = p1 * t1 + p2 * t2 + p3 * vh;
    float3 m = float3(alpha * nh.x, alpha * nh.y, max(0.0, nh.z));
    float nn = dot(m, m);
    if (nn <= 0.0) return float3(0.0, 0.0, 1.0);
    return m / sqrt(nn);
}

// Diélectrique rugueux : (f, pdf) ; pdf en angle solide, choix R/T compris.
// Réflexion (wi.z > 0) : f = D G R / (4 cos_o cos_i), pdf = D_wo(h) R / (4 wo·h).
// Transmission (wi.z < 0) : h ∝ eta·wi + wo (demi-vecteur généralisé, éq. 16),
//   f = D G (1 − R) |wo·h| |wi·h| / (cos_o |cos_i| (wi·h + wo·h/eta)²),
//   pdf = D_wo(h) (1 − R) |wi·h| / (wi·h + wo·h/eta)²,
// D_wo(h) = G1(wo) (wo·h) D(h) / cos_o, R = Fresnel(wo·h).
float2 rough_dielectric_f_pdf(float3 wo, float3 wi, float eta, float alpha)
{
    if (wi.z == 0.0 || wo.z <= 0.0) return float2(0.0);
    bool refl = wi.z > 0.0;
    float3 h = refl ? wo + wi : eta * wi + wo;
    float nn = dot(h, h);
    if (nn <= 0.0) return float2(0.0);
    h *= (h.z < 0.0 ? -1.0 : 1.0) / sqrt(nn);
    float doh = dot(wo, h);
    float dih = dot(wi, h);
    if (doh <= 0.0) return float2(0.0);
    if (refl ? dih <= 0.0 : dih >= 0.0) return float2(0.0);
    float R = fresnel_R(doh, 1.0 / eta);
    float D = ggx_D(h, alpha);
    float g1o = ggx_G1(wo, alpha);
    float g1i = ggx_G1(wi, alpha);
    float dvis = g1o * doh * D / wo.z;
    if (refl)
        return float2(D * g1o * g1i * R / (4.0 * wo.z * wi.z), dvis * R / (4.0 * doh));
    float den = dih + doh / eta;
    float den2 = den * den;
    if (den2 <= 0.0) return float2(0.0);
    float T = 1.0 - R;
    return float2(D * g1o * g1i * T * doh * (-dih) / (wo.z * (-wi.z) * den2), dvis * T * (-dih) / den2);
}

// Tire wi : normale visible h, réflexion avec la probabilité R(wo·h), sinon réfraction sur h.
// Renvoie (wi, poids) ; poids = f |cos_i| / pdf = G1(wi) ; poids 0 si échec.
float4 rough_dielectric_sample(float3 wo, float eta, float alpha, float u1, float u2, float u3)
{
    float3 h = ggx_sample_vndf(wo, alpha, u1, u2);
    float doh = dot(wo, h);
    if (doh <= 0.0) return float4(0.0, 0.0, 1.0, 0.0);
    FresnelTerms F = fresnel_dielectric(doh, 1.0 / eta);
    float3 wi;
    if (u3 < F.R())
    {
        wi = 2.0 * doh * h - wo;
        if (wi.z <= 0.0) return float4(0.0, 0.0, 1.0, 0.0);
    }
    else
    {
        float er = 1.0 / eta;
        wi = (er * doh - F.cos_t) * h - er * wo;
        if (wi.z >= 0.0) return float4(0.0, 0.0, 1.0, 0.0);
    }
    wi = normalize(wi);
    return float4(wi, ggx_G1(wi, alpha));
}

// Miroir rugueux (réflexion seule, réflectance R(λ) appliquée à part) :
// f = D G1(wo) G1(wi) / (4 cos_o cos_i), pdf = G1(wo) D / (4 cos_o) (normales visibles)
float2 rough_mirror_f_pdf(float3 wo, float3 wi, float alpha)
{
    if (wo.z <= 0.0 || wi.z <= 0.0) return float2(0.0);
    float3 h = normalize(wo + wi);
    float D = ggx_D(h, alpha);
    float g1o = ggx_G1(wo, alpha);
    return float2(D * g1o * ggx_G1(wi, alpha) / (4.0 * wo.z * wi.z), g1o * D / (4.0 * wo.z));
}

// Renvoie (wi, poids = f cos_i / pdf = G1(wi)) ; poids 0 si wi passe sous la surface
float4 rough_mirror_sample(float3 wo, float alpha, float u1, float u2)
{
    float3 h = ggx_sample_vndf(wo, alpha, u1, u2);
    float3 wi = 2.0 * dot(wo, h) * h - wo;
    if (wi.z <= 0.0) return float4(0.0, 0.0, 1.0, 0.0);
    wi = normalize(wi);
    return float4(wi, ggx_G1(wi, alpha));
}
