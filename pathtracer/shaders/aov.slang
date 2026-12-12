// Tampons auxiliaires (AOV) pour le débruiteur : albédo RVB et normale, par échantillon.
//
// Paramètre générique de l'intégrateur (comme IPathWeight), choisi à la compilation :
// - NoAov : méthodes vides — le rendu brut garde exactement le code de la phase 2 ;
// - FirstHitAov : règle d'OIDN (documentation du filtre RT, v2.5) : on suit le chemin
//   caméra à travers les interactions spéculaires parfaites jusqu'au premier sommet non
//   spéculaire. « The albedo for dielectric surfaces (e.g. glass) should be either 1 or,
//   if the surface is perfect specular, the Fresnel blend of the reflected and transmitted
//   albedos » ; « the normal can be stored for either the first or a subsequent hit (if the
//   first hit has a perfect specular/delta BSDF) ». Le choix aléatoire réflexion /
//   transmission du chemin donne, en moyenne sur les échantillons, ce mélange de Fresnel.
//
// Règle retenue :
// - sommet « quasi spéculaire » (verre, miroir, conducteur de rugosité α < seuil ;
//   polariseur) : teinte *= albédo RVB du matériau, on continue ;
// - premier autre sommet : albédo = teinte × albédo RVB du matériau, normale d'ombrage
//   EN ESPACE MONDE, tournée vers le rayon arrivant (sp.n) ;
// - source vue : albédo = teinte × couleur normalisée de l'émission (max = 1), normale
//   tournée vers le rayon ;
// - fond : albédo = teinte × couleur normalisée du fond (0 si noir), normale nulle ;
// - chemin arrêté avant (profondeur, roulette, échec du tirage) : albédo 0, normale du
//   dernier sommet spéculaire.
// Albédos RVB précalculés par matériau en Python (denoise.py, `material_rgb`), sans bruit de λ.
import scene;
import materials;

interface IAov
{
    // Sommet de surface (après le test de profondeur, avant la NEE)
    [mutating] void surface(uint material, MaterialData m, SurfacePoint sp);
    // Source atteinte (n : normale géométrique tournée vers le rayon)
    [mutating] void light(uint material, float3 n);
    // Le rayon sort de la scène
    [mutating] void miss();
};

struct NoAov : IAov
{
    [mutating] void surface(uint material, MaterialData m, SurfacePoint sp) {}
    [mutating] void light(uint material, float3 n) {}
    [mutating] void miss() {}
};

struct FirstHitAov : IAov
{
    StructuredBuffer<float4> material_rgb;  // par matériau : albédo RVB (xyz), w inutilisé
    float3 background_rgb;                  // couleur normalisée du fond (0 si noir)
    float rough_threshold;                  // α en dessous duquel un GGX compte comme spéculaire
    // État porté par le chemin, réduit au minimum (registres) : albedo vaut le produit des
    // albédos des sommets spéculaires traversés, puis × celui du sommet final quand done.
    float3 albedo;
    float3 normal;
    bool done;

    __init(StructuredBuffer<float4> rgb, float3 bg, float threshold)
    {
        material_rgb = rgb;
        background_rgb = bg;
        rough_threshold = threshold;
        albedo = float3(1.0);
        normal = float3(0.0);
        done = false;
    }

    bool specular_like(MaterialData m)
    {
        if (m.kind == POLARIZER || m.kind == THIN_SHEET) return true;   // traversées sans déviation
        if (m.kind == LAMBERT || m.kind == LIGHT) return false;
        return m.alpha <= 0.0 || m.alpha < rough_threshold;   // miroir, diélectrique, conducteur
    }

    [mutating] void surface(uint material, MaterialData m, SurfacePoint sp)
    {
        if (done) return;
        albedo *= material_rgb[material].xyz;
        normal = sp.n;
        done = !specular_like(m);
    }

    [mutating] void light(uint material, float3 n)
    {
        if (done) return;
        albedo *= material_rgb[material].xyz;
        normal = n;
        done = true;
    }

    [mutating] void miss()
    {
        if (done) return;
        albedo *= background_rgb;
        normal = float3(0.0);
        done = true;
    }

    // Albédo final (0 si le chemin s'est arrêté avant un sommet non spéculaire)
    float3 final_albedo() { return done ? albedo : float3(0.0); }
};
