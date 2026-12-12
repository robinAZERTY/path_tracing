// Constantes, aléa, repères, décalage anti auto-intersection.

static const float PI = 3.14159265358979;
static const float INV_PI = 0.318309886183791;
static const float TWO_PI = 6.28318530717959;
// Décalage RELATIF des origines de rayons : ε (1 + |p|∞), valable pour des scènes
// d'échelle ~0,1 à ~1000 unités (même valeur que l'ancien moteur en float32).
static const float OFFSET_EPS = 5e-5;

// ---------------------------------------------------------------------------
// Aléa : PCG (hash de Jarzynski et Olano, JCGT 9(3), 2020)
// ---------------------------------------------------------------------------
uint pcg_next(inout uint s)
{
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// Réel uniforme dans [0, 1) (24 bits)
float rnd(inout uint s) { return float(pcg_next(s) >> 8) * (1.0 / 16777216.0); }

uint hash2(uint a, uint b)
{
    uint s = a * 1664525u + b * 1013904223u + 0x9E3779B9u;
    pcg_next(s);
    return pcg_next(s);
}

// ---------------------------------------------------------------------------
// Base orthonormée autour d'un vecteur unitaire (Duff et al., JCGT 6(1), 2017)
// ---------------------------------------------------------------------------
void onb(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// Repère local : z = n
struct Frame
{
    float3 t;
    float3 b;
    float3 n;

    __init(float3 normal)
    {
        n = normal;
        onb(normal, t, b);
    }
    float3 to_local(float3 v) { return float3(dot(v, t), dot(v, b), dot(v, n)); }
    float3 to_world(float3 v) { return v.x * t + v.y * b + v.z * n; }
};

float3 offset_point(float3 p, float3 n)
{
    float m = max(max(abs(p.x), abs(p.y)), abs(p.z));
    return p + n * (OFFSET_EPS * (1.0 + m));
}

float max4(float4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }
