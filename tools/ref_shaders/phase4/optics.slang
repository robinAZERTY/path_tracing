// Optique géométrique d'une interface lisse entre diélectriques.

struct FresnelTerms
{
    float rs2;      // |rs|² (polarisation s, perpendiculaire au plan d'incidence)
    float rp2;      // |rp|² (polarisation p, dans le plan d'incidence)
    float cos_t;    // cosinus de transmission (0 en réflexion totale)
    bool tir;       // réflexion totale

    float R() { return 0.5 * (rs2 + rp2); }     // réflectance non polarisée
};

// cos_i > 0 ; eta = n_i / n_t (indice du côté incident / côté transmis)
FresnelTerms fresnel_dielectric(float cos_i, float eta)
{
    FresnelTerms f;
    float sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
    if (sin2_t >= 1.0)
    {
        f.rs2 = 1.0;
        f.rp2 = 1.0;
        f.cos_t = 0.0;
        f.tir = true;
        return f;
    }
    float cos_t = sqrt(1.0 - sin2_t);
    float rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    float rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    f.rs2 = rs * rs;
    f.rp2 = rp * rp;
    f.cos_t = cos_t;
    f.tir = false;
    return f;
}

float fresnel_R(float cos_i, float eta) { return fresnel_dielectric(cos_i, eta).R(); }

// ---------------------------------------------------------------------------
// Polarisation : matrices de Mueller de Fresnel (conventions de Mitsuba 3, mueller.h et
// fresnel.h de la version 3.9.1). Toute matrice de Fresnel s'écrit, dans les repères dont
// l'axe x est l'axe s (normale au plan d'incidence, commun à l'entrée et à la sortie) et
// y = direction × s :
//     M = m00 [[1, a, 0, 0], [a, 1, 0, 0], [0, 0, c, sn], [0, 0, −sn, c]]
// m00 est le poids non polarisé (R ou T) ; on renvoie (m00, a, c, sn).
// Amplitudes en convention de Verdet : rs = (η cos_i − cos_t)/(η cos_i + cos_t),
// rp = (cos_i − η cos_t)/(cos_i + η cos_t) avec η = n_i/n_t (incidence normale : rp = −rs) ;
// avec z = rp · conj(rs) : a = (Rs − Rp)/(Rs + Rp), c = 2 Re z/(Rs + Rp), sn = −2 Im z/(Rs + Rp).
// ---------------------------------------------------------------------------

// Réflexion sur un diélectrique (cos_i > 0, eta = n_i/n_t), réflexion totale comprise :
// cos_t = −i q, q = √(η² sin²θi − 1) (branche de Mitsuba : partie imaginaire ≤ 0) ;
// rs = zs/conj(zs), zs = η cos_i + i q ; rp = zp/conj(zp), zp = cos_i + i η q ;
// rp conj(rs) = w²/|w|² avec w = zp conj(zs) = η (cos_i² + q²) + i q cos_i (η² − 1).
float4 fresnel_mueller_reflection(float cos_i, float eta)
{
    float sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
    if (sin2_t >= 1.0)
    {
        float q = sqrt(sin2_t - 1.0);
        float wr = eta * (cos_i * cos_i + q * q);
        float wi = q * cos_i * (eta * eta - 1.0);
        float n2 = wr * wr + wi * wi;
        return float4(1.0, 0.0, (wr * wr - wi * wi) / n2, -2.0 * wr * wi / n2);
    }
    float cos_t = sqrt(1.0 - sin2_t);
    float rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    float rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    float Rs = rs * rs, Rp = rp * rp;
    float sum = Rs + Rp;
    if (sum <= 0.0) return float4(0.0, 0.0, 1.0, 0.0);      // η = 1 : pas de réflexion
    return float4(0.5 * sum, (Rs - Rp) / sum, 2.0 * rs * rp / sum, 0.0);
}

// Transmission (hors réflexion totale) : ts = 1 + rs, tp = (1 + rp) η ;
// m00 = T = 1 − R (radiance « importance », sans (n_t/n_i)²) ; a = (ts² − tp²)/(ts² + tp²),
// c = 2 ts tp/(ts² + tp²), sn = 0 (Mitsuba, specular_transmission).
float4 fresnel_mueller_transmission(float cos_i, float eta)
{
    float sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
    if (sin2_t >= 1.0) return float4(0.0, 0.0, 1.0, 0.0);
    float cos_t = sqrt(1.0 - sin2_t);
    float rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    float rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    float ts = 1.0 + rs;
    float tp = (1.0 + rp) * eta;
    float Ts = ts * ts, Tp = tp * tp;
    return float4(1.0 - 0.5 * (rs * rs + rp * rp), (Ts - Tp) / (Ts + Tp), 2.0 * ts * tp / (Ts + Tp), 0.0);
}

// Arithmétique complexe (float2 = partie réelle, partie imaginaire)
float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
float2 cdiv(float2 a, float2 b) { return float2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b); }
// Racine principale (Re ≥ 0), forme stable : la composante calculée par √(½(|z| ± x)) est
// celle sans soustraction, l'autre vaut y / (2 × la première). (La forme directe
// √(½(|z| − x)) perd toute précision quand |y| ≪ x : écart de 3·10⁻⁴ mesuré sur la
// polarisation de l'argent près de l'incidence normale.)
float2 csqrt(float2 z)
{
    float r = length(z);
    if (r == 0.0) return float2(0.0);
    if (z.x >= 0.0)
    {
        float re = sqrt(0.5 * (r + z.x));
        return float2(re, z.y / (2.0 * re));
    }
    float im = sqrt(0.5 * (r - z.x));
    if (z.y < 0.0) im = -im;
    return float2(z.y / (2.0 * im), im);
}

// Conducteur d'indice complexe n + ik (k ≥ 0) vu depuis l'air, cos_i > 0. Comme Mitsuba
// (fresnel_polarized complexe) : η = n − ik, cos_t = √(1 − sin²θi/η²) de partie imaginaire
// ≤ 0, as = (cos_i − η cos_t)/(cos_i + η cos_t), ap = (η cos_i − cos_t)/(η cos_i + cos_t).
// Renvoie (R non polarisé, a, c, sn) ; le déphasage δ = arg ap − arg as donne sn ≠ 0
// (polarisation elliptique).
float4 conductor_mueller(float cos_i, float n, float k)
{
    float2 eta = float2(n, -k);
    float2 inv_eta2 = cdiv(float2(1.0, 0.0), cmul(eta, eta));
    float sin2 = max(0.0, 1.0 - cos_i * cos_i);
    float2 cos_t = csqrt(float2(1.0, 0.0) - sin2 * inv_eta2);
    if (cos_t.y > 0.0) cos_t.y = -cos_t.y;
    float2 ec = cmul(eta, cos_t);
    float2 as = cdiv(float2(cos_i, 0.0) - ec, float2(cos_i, 0.0) + ec);
    float2 ei = eta * cos_i;
    float2 ap = cdiv(ei - cos_t, ei + cos_t);
    float Rs = dot(as, as), Rp = dot(ap, ap);
    float sum = Rs + Rp;
    float2 z = cmul(ap, float2(as.x, -as.y));
    return float4(0.5 * sum, (Rs - Rp) / sum, 2.0 * z.x / sum, -2.0 * z.y / sum);
}

// d : direction de propagation incidente ; n : normale du côté incident (dot(d, n) < 0)
float3 reflect_dir(float3 d, float3 n) { return d - 2.0 * dot(d, n) * n; }

// Snell-Descartes ; eta = n_i / n_t ; cos_i = −d·n > 0 ; cos_t de fresnel_dielectric
float3 refract_dir(float3 d, float3 n, float eta, float cos_i, float cos_t)
{
    return normalize(eta * d + (eta * cos_i - cos_t) * n);
}
