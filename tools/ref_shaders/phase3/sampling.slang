// Tirages élémentaires et pondération MIS.
import common;

// Hémisphère z > 0, densité cosθ/π
float3 sample_cosine_hemisphere(float u1, float u2)
{
    float r = sqrt(u1);
    float phi = TWO_PI * u2;
    return float3(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
}

// Cône d'axe unitaire `axis` et de demi-angle θmax, uniforme en angle solide ;
// one_minus_cos = 1 − cos θmax ; densité 1 / (2π (1 − cos θmax))
float3 sample_cone(float3 axis, float one_minus_cos, float u1, float u2)
{
    float cos_t = 1.0 - u1 * one_minus_cos;
    float sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    float phi = TWO_PI * u2;
    Frame f = Frame(axis);
    return f.to_world(float3(sin_t * cos(phi), sin_t * sin(phi), cos_t));
}

// 1 − cos θmax d'une sphère de rayon r vue à la distance² d2 > r² (forme stable)
float sphere_cone_one_minus_cos(float r2, float d2)
{
    float sin2 = r2 / d2;
    return sin2 / (1.0 + sqrt(max(0.0, 1.0 - sin2)));
}

// Point uniforme dans le triangle (p0, p0 + e1, p0 + e2)
float3 sample_triangle(float3 p0, float3 e1, float3 e2, float u1, float u2)
{
    float su = sqrt(u1);
    return p0 + e1 * (su * (1.0 - u2)) + e2 * (su * u2);
}

// Heuristique de puissance (β = 2) : poids de la stratégie de densité a face à b
float power_heuristic(float a, float b)
{
    float a2 = a * a, b2 = b * b;
    return a2 + b2 > 0.0 ? a2 / (a2 + b2) : 0.0;
}

// Premier indice i tel que u < cdf[i] (recherche dichotomique ; cdf[n − 1] = 1)
uint cdf_search(StructuredBuffer<float> cdf, uint n, float u)
{
    uint lo = 0, hi = n - 1;
    while (lo < hi)
    {
        uint mid = (lo + hi) >> 1;
        if (u < cdf[mid]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
