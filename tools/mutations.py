"""Tests « à rebours » : chaque mutation réintroduit UNE erreur connue dans une copie du
paquet (noyau Slang ou, depuis la phase 3, code Python) ; les fichiers de test visés
doivent alors échouer.

    python tools/mutations.py                 # toutes les mutations (6 en parallèle)
    python tools/mutations.py rp_egal_rs ...  # sélection par nom
    python tools/mutations.py --changed       # fichiers modifiés depuis le dernier commit
    python tools/mutations.py -j 1            # en série

Chaque texte remplacé doit apparaître exactement une fois dans son fichier (sinon la
mutation est déclarée invalide). Fichier sans « / » : shader de pathtracer/shaders ; sinon
chemin relatif à la racine (ex. pathtracer/denoise.py). `pathtracer/`, `tests/` et
pyproject.toml sont copiés dans un dossier temporaire où tournent les sous-processus (le
paquet copié l'emporte sur l'installation éditable, ce que vérifie la compilation
préalable) ; PATHTRACER_SHADER_DIR pointe vers les shaders copiés (cache disque coupé),
PATHTRACER_OIDN_DIR vers les DLL d'OIDN. Le noyau muté est d'abord compilé seul : une
mutation qui ne compile pas n'est pas comptée comme détectée (mutation Python seule : on
vérifie seulement que la copie est importée). pytest tourne avec `-x` (arrêt au premier
échec). Hors de la suite pytest.

Durée (2026-12-12, i7-13620H 10 cœurs + RTX 5060 Laptop, 102 mutations) : 1138 s en série,
211 s avec 6 en parallèle (échantillon de 13 : 182 s ; 4 → 50 s, 6 → 44 s, 8 → 41 s). Le
coût fixe par mutation est la compilation Slang (≈ 4 s pour toutes les variantes) ; le cache
disque par copie (PATHTRACER_SHADER_CACHE) n'en retire que ≈ 0,6 s : le parallélisme est le
vrai levier.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pathtracer import oidn  # noqa: E402  (dossier des DLL d'OIDN)

DEFAULT_JOBS = 6                 # fixé par mesure (voir docstring)
POL_TESTS = ["test_polarization.py", "test_mitsuba_ref.py"]
DN_TESTS = ["test_aov.py", "test_denoise.py"]
MED_TESTS = ["test_media.py"]
DIAG_TESTS = ["test_diag.py"]
SCENE4_TESTS = ["test_scenes_phase4.py"]
TOOL1_TESTS = ["test_tools_lambda.py", "test_diag.py"]
TOOL2_TESTS = ["test_tools_tree.py"]
TEMPORAL_TESTS = ["test_temporal.py"]
FILM_TESTS = ["test_films.py"]
NESTED_TESTS = ["test_nested.py"]
TONEMAP_TESTS = ["test_tonemap.py"]
FOAM_TESTS = ["test_foam.py"]

# (nom, description, [(fichier, ancien texte, nouveau texte)], fichiers de test)
MUTATIONS = [
    ("lambert_sans_inv_pi", "Lambert évalué (NEE) sans le 1/π",
     [("materials.slang", "e.it.weight = sp.refl * (c * INV_PI);", "e.it.weight = sp.refl * c;")],
     ["test_lights.py"]),
    ("nee_sans_cos", "cos θi oublié dans f cos de la NEE (Lambert)",
     [("materials.slang", "e.it.weight = sp.refl * (c * INV_PI);", "e.it.weight = sp.refl * INV_PI;")],
     ["test_lights.py"]),
    ("pdf_lambert_fausse", "densité du tirage cosinus sans 1/π (poids MIS faux)",
     [("materials.slang", "bs.pdf = l.z * INV_PI;", "bs.pdf = l.z;")],
     ["test_lights.py"]),
    ("rp_egal_rs", "r_p remplacé par r_s",
     [("optics.slang", "float rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);\n    f.rs2 = rs * rs;",
       "float rp = rs;\n    f.rs2 = rs * rs;")],                 # fresnel_dielectric (le texte seul est répété)
     ["test_optics.py"]),
    ("eta_inverse", "rapport d'indices inversé (diélectrique lisse)",
     [("materials.slang", "float4 eta = sp.front ? 1.0 / sp.refl : sp.refl;",
       "float4 eta = sp.front ? sp.refl : 1.0 / sp.refl;")],
     ["test_furnace.py", "test_spectral_sampling.py", "test_render.py"]),
    ("secondaires_gardees", "λ secondaires gardées après réfraction dispersive lisse",
     # (branche du verre nu ; le même texte existe dans la branche du verre traité)
     [("materials.slang", "(non dispersif : poids 1 exact)\n        bs.drop = is_dispersive(m) && !hero_only;",
       "(non dispersif : poids 1 exact)\n        bs.drop = false;")],
     ["test_spectral_sampling.py", "test_furnace.py"]),
    ("abandon_sans_x4", "abandon des λ secondaires sans le facteur 4 du héros",
     [("throughput.slang", "s = float4(4.0 * s.x, 0.0, 0.0, 0.0);", "s = float4(s.x, 0.0, 0.0, 0.0);")],
     ["test_furnace.py"]),
    ("rugueux_dispersif_garde", "frontière rugueuse dispersive : λ secondaires non abandonnées",
     [("integrator.slang", "drop_with_mis(st);                           // f et directions dépendent de λ",
       "{}  // mutation")],
     ["test_spectral_sampling.py", "test_furnace.py"]),
    ("poids_Rk_R0_absent", "réflexion dispersive : poids R(λk)/R(héros) oubliés",
     [("materials.slang", "w.y = fresnel_R(cos_i, eta.y) / R0;", "w.y = 1.0;"),
      ("materials.slang", "w.z = fresnel_R(cos_i, eta.z) / R0;", "w.z = 1.0;"),
      ("materials.slang", "w.w = fresnel_R(cos_i, eta.w) / R0;", "w.w = 1.0;")],
     ["test_spectral_sampling.py", "test_furnace.py"]),
    ("heros_quart", "héros limité à ¼ du spectre (défaut de l'ancien moteur)",
     [("spectrum.slang", "return float(u >> 8) * (1.0 / 16777216.0);", "return float(u >> 8) * (0.25 / 16777216.0);")],
     ["test_spectral.py", "test_spectral_sampling.py"]),
    ("weyl_float32", "suite de Weyl calculée en float32 (défaut de la phase 0)",
     [("spectrum.slang", "return float(u >> 8) * (1.0 / 16777216.0);",
       "return frac(float(pixel_seed >> 8) * (1.0 / 16777216.0) + float(sample_index) * 0.618034);")],
     ["test_spectral.py"]),
    ("table_decalee", "lecture des tables spectrales décalée d'un pas",
     [("spectrum.slang", "uint base = start + i;", "uint base = start + min(i + 1, n - 2);")],
     ["test_spectral.py"]),
    ("nee_sans_mis", "NEE comptée sans poids MIS",
     [("integrator.slang", "float w = power_heuristic(ls.pdf, e.pdf);", "float w = 1.0;")],
     ["test_lights.py"]),
    ("nee_sans_visibilite", "NEE sans rayon d'ombre",
     # depuis l'étape 3 de l'itération 3, toutes les NEE passent par nee_visibility (sans
     # feuille mince : le rayon d'ombre binaire de visible())
     [("integrator.slang", "return visible(s, po, dir, dist) ? float4(1.0) : float4(0.0);", "return float4(1.0);")],
     ["test_lights.py", "test_render.py"]),
    ("pmf_ignoree_tirage", "probabilité de choix de la source (triangle) ignorée au tirage",
     [("lights.slang", "ls.pdf = pmf * d2 / (L.area * cos_l);", "ls.pdf = d2 / (L.area * cos_l);")],
     ["test_lights.py"]),
    ("pmf_ignoree_mis", "probabilité de choix de la source (triangle) ignorée dans le poids MIS",
     [("lights.slang", "return pmf * dot(v, v) / (L.area * cos_l);", "return dot(v, v) / (L.area * cos_l);")],
     ["test_lights.py"]),
    ("cone_pdf_pi", "densité du cône de la sphère source : π au lieu de 2π",
     [("lights.slang", "ls.pdf = pmf / (TWO_PI * omc);", "ls.pdf = pmf / (PI * omc);")],
     ["test_lights.py"]),
    ("emetteur_deux_faces", "source émettant des deux côtés",
     [("integrator.slang", "if (front)                                       // émission d'un seul côté",
       "if (true)")],
     ["test_lights.py"]),
    ("emission_mis_sans_nee", "émission pondérée MIS même NEE coupée",
     [("integrator.slang", "st.count_emission = bs.delta || !nee || !has_nee(m);", "st.count_emission = bs.delta;")],
     ["test_lights.py"]),
    ("roulette_sans_renorm", "roulette russe sans renormalisation 1/q",
     # roulette des sommets de surface (celle du volume est visée par d'autres tests)
     [("integrator.slang", "float q = min(0.95, st.beta.max_component());\n            if (q <= 0.0 || rnd(rng) >= q)\n"
       "                break;\n            st.beta.scale(1.0 / q);",
       "float q = min(0.95, st.beta.max_component());\n            if (q <= 0.0 || rnd(rng) >= q)\n"
       "                break;\n            // mutation")],
     ["test_furnace.py"]),
    ("beer_lambert_absent", "absorption de Beer-Lambert oubliée",
     [("integrator.slang", "st.beta.scale4(exp(-spec_eval(s.spectra, m.absorption, st.lam) * h.t));",
       "st.beta.scale4(float4(1.0));")],
     ["test_furnace.py"]),
    ("ggx_D_sans_carre", "D de GGX sans le carré du dénominateur",
     [("microfacet.slang", "return 1.0 / (PI * a2 * k * k);", "return 1.0 / (PI * a2 * k);")],
     ["test_microfacet.py"]),
    ("G1_sans_alpha", "G1 de Smith sans α",
     [("microfacet.slang", "sqrt(1.0 + alpha * alpha * (v.x * v.x + v.y * v.y) / z2)",
       "sqrt(1.0 + (v.x * v.x + v.y * v.y) / z2)")],
     ["test_microfacet.py"]),
    ("vndf_sans_alpha", "VNDF : v non étiré par α",
     [("microfacet.slang", "float3 vh = normalize(float3(alpha * v.x, alpha * v.y, v.z));", "float3 vh = normalize(v);")],
     ["test_microfacet.py"]),
    ("jacobien_inverse", "jacobien de transmission : η du mauvais côté",
     [("microfacet.slang", "float den = dih + doh / eta;", "float den = dih / eta + doh;")],
     ["test_microfacet.py"]),
    ("choix_RT_moitie", "choix réflexion / transmission à 50 % (pdf inchangée)",
     [("microfacet.slang", "if (u3 < F.R())", "if (u3 < 0.5)")],
     ["test_microfacet.py"]),
    ("miroir_rugueux_sans_R", "miroir rugueux : réflectance oubliée",
     [("materials.slang", "bs.it = Interaction(R * r.w);", "bs.it = Interaction(float4(r.w));")],
     ["test_furnace.py"]),
    # --- polarisation (phase 2) ---
    ("rotation_oubliee", "changement de repère de Stokes oublié (covecteur non tourné vers l'axe s)",
     [("throughput.slang", "float C = cs * cs - sn * sn;", "float C = 1.0;"),
      ("throughput.slang", "float S = 2.0 * cs * sn;", "float S = 0.0;")],
     POL_TESTS),
    ("rotation_signe", "rotation de repère de signe inversé",
     [("throughput.slang", "float sn = dot(it.wo, cross(it.s_axis, x));", "float sn = -dot(it.wo, cross(it.s_axis, x));")],
     POL_TESTS),
    ("mueller_transposee", "matrice de Mueller transposée (bloc de déphasage)",
     [("throughput.slang", "float4 n2 = it.weight * (it.c * q2 - it.sn * r3);",
       "float4 n2 = it.weight * (it.c * q2 + it.sn * r3);"),
      ("throughput.slang", "float4 n3 = it.weight * (it.sn * q2 + it.c * r3);",
       "float4 n3 = it.weight * (-it.sn * q2 + it.c * r3);")],
     POL_TESTS),
    ("dephasage_conducteur_oublie", "conducteur : déphasage δ oublié (amplitudes traitées comme réelles)",
     [("optics.slang", "return float4(0.5 * sum, (Rs - Rp) / sum, 2.0 * z.x / sum, -2.0 * z.y / sum);",
       "return float4(0.5 * sum, (Rs - Rp) / sum, -2.0 * sqrt(Rs * Rp) / sum, 0.0);")],
     POL_TESTS),
    ("s_p_echanges", "réflexion diélectrique : s et p échangés",
     [("optics.slang", "return float4(0.5 * sum, (Rs - Rp) / sum, 2.0 * rs * rp / sum, 0.0);",
       "return float4(0.5 * sum, (Rp - Rs) / sum, 2.0 * rs * rp / sum, 0.0);")],
     POL_TESTS),
    ("filtre_90", "filtre de la caméra à 90° du bon angle (base de l'analyseur tournée)",
     [("kernels.slang", "float3 analyzer_axis(float3 d, float3 up) { return normalize(cross(d, up)); }",
       "float3 analyzer_axis(float3 d, float3 up) { return normalize(cross(cross(d, up), d)); }")],
     POL_TESTS),
    ("lambert_polarisant", "Lambert ne dépolarise pas",
     [("throughput.slang", "r1 = float4(0.0);", "r1 *= it.weight;"),
      ("throughput.slang", "r2 = float4(0.0);", "r2 *= it.weight;"),
      ("throughput.slang", "r3 = float4(0.0);", "r3 *= it.weight;")],
     POL_TESTS),
    ("phase_rt_oubliee", "réflexion totale : déphasage oublié",
     [("optics.slang", "return float4(1.0, 0.0, (wr * wr - wi * wi) / n2, -2.0 * wr * wi / n2);",
       "return float4(1.0, 0.0, 1.0, 0.0);")],
     POL_TESTS),
    ("microfacette_repere", "diélectrique rugueux : Fresnel dans le plan d'incidence macroscopique",
     [("materials.slang", "bs.it = Interaction(float4(r.w), shape, s_axis_of(d, f.to_world(hl)), wo);",
       "bs.it = Interaction(float4(r.w), shape, s_axis_of(d, sp.n), wo);"),
      ("materials.slang", "e.it = Interaction(e.it.weight, shape, s_axis_of(d, f.to_world(hl)), -d);",
       "e.it = Interaction(e.it.weight, shape, s_axis_of(d, sp.n), -d);")],
     POL_TESTS),
    ("transmission_tp_sans_eta", "transmission : amplitude tp sans le facteur η",
     [("optics.slang", "float tp = (1.0 + rp) * eta;", "float tp = (1.0 + rp);")],
     POL_TESTS),
    ("polariseur_incline_projete", "feuille inclinée : axe de transmission projeté ⊥ d (au lieu de Korger 2013)",
     [("materials.slang", "float3 t = cross(d, cross(sp.n, polarizer_axis(m)));",
       "float3 t = cross(d, cross(d, polarizer_axis(m)));")],
     POL_TESTS),
    # --- débruitage (phase 3) ---
    ("aov_albedo_non_balance", "albédos RVB des AOV sans la balance des blancs (XYZ → sRGB brut)",
     [("pathtracer/denoise.py", "        return XYZ_TO_SRGB_BALANCED.copy()",
       "        from .spectral import XYZ_TO_LINEAR_SRGB\n        return XYZ_TO_LINEAR_SRGB.copy()")],
     DN_TESTS),
    ("aov_albedo_sans_teinte", "albédo vu à travers un miroir sans sa réflectance",
     [("aov.slang", "        albedo *= material_rgb[material].xyz;\n        normal = sp.n;",
       "        if (!specular_like(m)) albedo *= material_rgb[material].xyz;\n        normal = sp.n;")],
     DN_TESTS),
    ("aov_normale_geometrique", "normale géométrique au lieu de la normale d'ombrage",
     [("aov.slang", "        normal = sp.n;", "        normal = sp.ng;")],
     DN_TESTS),
    ("aov_normale_repere_vue", "normale écrite dans le repère de la caméra au lieu du monde",
     [("kernels.slang", "        sum_n += aov.normal;",
       "        sum_n += float3(dot(aov.normal, normalize(p.cam_right)), dot(aov.normal, normalize(p.cam_up)),\n"
       "                        dot(aov.normal, -p.cam_fwd));")],
     DN_TESTS),
    ("resolve_albedo_non_moyenne", "albédo transmis à OIDN : somme au lieu de la moyenne",
     [("kernels.slang", "    float3 alb = saturate(aux_albedo[pix].xyz * inv);", "    float3 alb = saturate(aux_albedo[pix].xyz);")],
     DN_TESTS),
    ("rvb_permutes", "canaux R et B permutés dans la couleur transmise à OIDN",
     [("kernels.slang", "    color[i] = float4(rgb, 0.0);", "    color[i] = float4(rgb.bgr, 0.0);")],
     DN_TESTS),
    ("debruitage_apres_tonemap", "OIDN appliqué à l'image exposée, écrêtée et encodée sRGB",
     [("kernels.slang", "    color[i] = float4(rgb, 0.0);", "    color[i] = float4(encode_srgb(rgb, 1.0).xyz, 0.0);")],
     DN_TESTS),
    ("demodule_non_remodule", "couleur démodulée par l'albédo, jamais remultipliée",
     [("kernels.slang", "    rgb[i] = float4(rgb[i].xyz * (albedo[i].xyz + eps), 0.0);", "    rgb[i] = float4(rgb[i].xyz, 0.0);")],
     DN_TESTS),
    # --- Milieux (phase 4) ---
    ("milieu_sans_albedo", "diffusion pondérée par σt au lieu de σs (albédo oublié)",
     [("integrator.slang", "mis_update(st, st.med.ss * T, st.med.st * T, true);",
       "mis_update(st, st.med.st * T, st.med.st * T, true);")],
     MED_TESTS),
    ("phase_non_normalisee", "fonction de phase HG sans le facteur 1/(4π)",
     [("medium.slang", "return (1.0 - g * g) / (4.0 * PI * denom * sqrt(denom));",
       "return (1.0 - g * g) / (denom * sqrt(denom));")],
     MED_TESTS),
    ("hg_signe_g", "tirage HG de signe inversé (vers l'arrière pour g > 0)",
     [("medium.slang", "float c = hg_sample_cos(g, u1);", "float c = hg_sample_cos(-g, u1);")],
     MED_TESTS),
    ("beer_lambert_entre_diffusions", "transmittance oubliée entre deux diffusions",
     [("integrator.slang", "mis_update(st, st.med.ss * T, st.med.st * T, true);",
       "mis_update(st, st.med.ss, st.med.st * T, true);")],
     MED_TESTS),
    ("beer_lambert_vers_frontiere", "transmittance oubliée jusqu'à la frontière",
     [("integrator.slang", "mis_update(st, T, T, false);", "mis_update(st, float4(1.0), T, false);")],
     MED_TESTS),
    ("mis_heros_seul", "MIS spectrale réduite au héros (densité du héros seule)",
     [("integrator.slang", "float4 r = st.r * (p / p.x);", "float4 r = st.r;")],
     MED_TESTS),
    ("mis_par_segment", "MIS spectrale segment par segment au lieu du chemin (biaisée)",
     [("integrator.slang", "float4 r = st.r * (p / p.x);", "float4 r = p / p.x;")],
     MED_TESTS),
    ("abandon_sans_mis", "abandon des λ secondaires après un milieu sans le facteur 1/r₀",
     [("integrator.slang", "        st.beta.scale(1.0 / st.r.x);\n", "")],
     MED_TESTS),
    ("diffusions_dans_max_depth", "diffusions du volume plafonnées par max_depth",
     [("integrator.slang", "if (st.n_vol >= cfg.max_volume_events)", "if (st.n_vol >= cfg.max_depth)")],
     MED_TESTS),
    ("depolarisation_oubliee", "diffusion sans dépolarisation (covecteur gardé)",
     [("integrator.slang", "st.beta.apply(Interaction(w));", "st.beta.scale4(w);")],
     MED_TESTS),
    # --- Diagnostic et scènes (phase 4, étapes 2 et 3) ---
    ("oracle_pmf_gardee", "oracle « toutes les sources » : MIS de l'émission avec la pmf du choix",
     [("integrator.slang", "                        pl /= s.lights[h.light].pmf;           // oracle : toutes les sources\n", "")],
     DIAG_TESTS),
    ("lambda_sources_sans_poids", "λ tirées selon les sources sans le poids 1/p(λ)",
     [("diag.slang", "            wl = source_wavelength_weights(s.lam_inv, lam);", "            wl = float4(1.0);")],
     DIAG_TESTS),
    ("compteur_nee_faux", "compteurs de NEE : rayon compté visible avant le test d'occlusion",
     [("integrator.slang", """                        if ((DIAG & DIAG_COUNT) != 0) diag_nee[cls].x += 1.0;
                        float3 po = offset_point(h.p,""", """                        if ((DIAG & DIAG_COUNT) != 0) { diag_nee[cls].x += 1.0; diag_nee[cls].y += 1.0; }
                        float3 po = offset_point(h.p,""")],
     DIAG_TESTS),
    ("led_sans_normalisation", "spectres des puces sans la normalisation de luminance",
     [("pathtracer/leds.py", " / luminous_integral(shape) * _Y_FLAT", "")],
     SCENE4_TESTS),
    ("lathe_sans_orientation", "solide de révolution non réorienté (profil parcouru à l'envers)",
     [("pathtracer/geometry.py", "    if vol < 0:\n        idx = idx[:, [0, 2, 1]]\n", "")],
     SCENE4_TESTS),
    # --- phase 4, étape 4, outil 1 : λ selon les sources -----------------------------------
    ("lam_sans_inv_p", "λ selon les sources : poids (1/400)/p(λ) oublié dans le moteur",
     [("kernels.slang",
       "        L *= source_wavelength_weights(s.lam_inv, lam);",
       "        L *= 1.0;")],
     TOOL1_TESTS),
    ("lam_poids_cellule_voisine", "λ selon les sources : poids pris dans la cellule suivante de la table F⁻¹",
     [("spectrum.slang",
       "    return (float(LAM_INV_N) / LAMBDA_RANGE) * (inv[j + 1] - inv[j]);\n}",
       "    j = min(j + 1, LAM_INV_N - 1);\n"
       "    return (float(LAM_INV_N) / LAMBDA_RANGE) * (inv[j + 1] - inv[j]);\n}")],
     TOOL1_TESTS),
    # λ_k = F⁻¹(u) + k·100 nm repliées ; le poids (fonction de λ seule) prend alors la densité
    # p(λ_k) au point où chacune tombe : erreur plausible
    ("lam_secondaires_non_tournees", "λ secondaires décalées de k·100 nm dans l'espace des λ (pas de la CDF)",
     [("spectrum.slang",
       "    return float4(lambda_from_table(inv, uk.x), lambda_from_table(inv, uk.y),\n"
       "                  lambda_from_table(inv, uk.z), lambda_from_table(inv, uk.w));",
       "    float l0 = lambda_from_table(inv, uk.x);\n"
       "    return LAMBDA_MIN + LAMBDA_RANGE * frac((l0 - LAMBDA_MIN) / LAMBDA_RANGE + float4(0.0, 0.25, 0.5, 0.75));")],
     TOOL1_TESTS),
    ("arbre_pmf_mis_differente", "arbre de sources : la MIS prend la pmf ∝ puissance au lieu de celle de l'arbre",
     [("lights.slang",
       "    float pmf = LIGHT_TREE ? tree_pmf(s.light_nodes, s.light_trails, s.lights, light, p, n) : L.pmf;",
       "    float pmf = L.pmf;")],
     TOOL2_TESTS),
    ("arbre_cone_signe", "arbre de sources : angle au cône des normales calculé avec le signe inversé",
     [("lights.slang",
       "    float cw = clamp(dot(nd.w_cos_e.xyz, wi), -1.0, 1.0)",
       "    float cw = clamp(-dot(nd.w_cos_e.xyz, wi), -1.0, 1.0)")],
     TOOL2_TESTS),
    ("arbre_feuille_uniforme", "arbre de sources : choix uniforme dans une feuille (la MIS garde ∝ puissance)",
     [("lights.slang", "                float q = lights[idx[n_lights + nd.info.x + j]].pmf / nd.bmin_phi.w;",
       "                float q = 1.0 / float(nd.info.z);")],
     TOOL2_TESTS),
    ("arbre_n_prev_oubliee", "arbre de sources : normale d'importance du sommet précédent non gardée (MIS ≠ tirage)",
     [("integrator.slang", "        st.n_prev = n_imp;\n", "")],
     TOOL2_TESTS),
    # itération 3, étape 1 : régime temporel (pathtracer/temporal.py, shaders/temporal.slang)
    ("temporel_materiau_non_verifie", "historique gardé quand le matériau du G-buffer change",
     [("temporal.slang", "    if (gn.w != gn_prev.w) return false;\n", "")],
     TEMPORAL_TESTS),
    ("temporel_exact_sans_remise_a_zero", "à l'arrêt, accumulation exacte non remise à zéro (échantillons d'avant l'arrêt)",
     [("pathtracer/temporal.py", "            r.reset(enc, seed=r.seed + 1)", "            pass")],
     TEMPORAL_TESTS),
    ("temporel_demi_pixel", "reprojection : centre du pixel décalé d'un demi-pixel",
     [("temporal.slang", "    px = float2((nx + 1.0) * 0.5 * float(size.x) - 0.5, (1.0 - ny) * 0.5 * float(size.y) - 0.5);",
       "    px = float2((nx + 1.0) * 0.5 * float(size.x), (1.0 - ny) * 0.5 * float(size.y));")],
     TEMPORAL_TESTS),
    # étape 2 : historique à travers le verre
    ("verre_recherche_coupee", "pixels à chaîne spéculaire : reprojection de la surface seule (étape 1)",
     [("temporal.slang", "        else if (chain)\n", "        else if (false)\n")],
     TEMPORAL_TESTS),
    ("verre_cle_non_verifiee", "recherche : clé (matériau vu, suite d'interfaces) non comparée",
     [("temporal.slang", "if (vnrm_prev[t].w != key || gnrm_prev[t].w != gn.w) continue;",
       "if (gnrm_prev[t].w != gn.w) continue;")],
     TEMPORAL_TESTS),
    ("verre_sans_affinage", "recherche : pas de position sous-pixel (lecture au pixel trouvé)",
     [("temporal.slang", "    return clamp(f, -1.0, 1.0);", "    return float2(0.0);")],
     TEMPORAL_TESTS),
    ("verre_lobe_inverse", "chaîne : lobe le plus faible de Fresnel suivi (réflexion au lieu de transmission)",
     [("temporal.slang", "transmit = !F.tir && R_lobe <= 0.5;", "transmit = !F.tir && R_lobe > 0.5;")],
     TEMPORAL_TESTS),
    # --- itération 3, étape 3 : couches minces (tests/test_films.py) ---
    ("film_rp_signe", "film : r12 de signe inversé en polarisation p",
     [("optics.slang", "    r12 = cdiv(b1 - b2, b1 + b2);", "    r12 = cdiv(b2 - b1, b1 + b2);")],
     FILM_TESTS),
    ("film_angle_critique_non_garde", "film : a1 = 0 exact (angle critique du film) laissé à 0/0",
     [("optics.slang", "    if (a1.x == 0.0 && a1.y == 0.0) a1 = float2(0.0, -1e-4);\n", "")],
     FILM_TESTS),
    ("film_rasant_non_garde", "film : incidence rasante exacte sans plancher de cos θ0",
     [("optics.slang", "    cos0 = max(cos0, 1e-3);\n", "")],
     FILM_TESTS),
    ("film_delta_sans_cos", "film : phase δ sans cos θ1 (n1 au lieu de n1 cos θ1)",
     [("optics.slang", "float2 beta = (TWO_PI * d / lam) * a1;", "float2 beta = (TWO_PI * d / lam) * n1;")],
     FILM_TESTS),
    ("film_phase_plus", "film : φ = exp(+iβ) au lieu de exp(−iβ)",
     [("optics.slang", "float2 phi = exp(beta.y) * float2(cos(beta.x), -sin(beta.x));",
       "float2 phi = exp(-beta.y) * float2(cos(beta.x), sin(beta.x));")],
     FILM_TESTS),
    ("film_choix_heros", "film : choix R/T selon R(héros) au lieu de la moyenne des R(λk)",
     [("materials.slang", "return hero_only ? R.x : 0.25 * (R.x + R.y + R.z + R.w);", "return R.x;")],
     FILM_TESTS),
    ("film_transmission_poids_1", "bulle : poids de transmission (1 − R(λk))/(1 − P) remplacé par 1",
     [("materials.slang", "bs.pass = true;\n            float4 w = (1.0 - t.R) / (1.0 - P);",
       "bs.pass = true;\n            float4 w = float4(1.0);")],
     FILM_TESTS),
    ("film_cote_interieur", "verre traité : n0 et n2 non échangés quand le rayon vient de l'intérieur",
     [("materials.slang", "float4 n0 = sp.front ? float4(1.0) : sp.refl;", "float4 n0 = float4(1.0);"),
      ("materials.slang", "float4 n2 = sp.front ? sp.refl : float4(1.0);", "float4 n2 = sp.refl;")],
     FILM_TESTS),
    ("film_pente_signe", "épaisseur : pente de signe inversé",
     [("materials.slang", "float d = f.d0 + f.slope * dot(by_position ? p : n_out, f.axis);",
       "float d = f.d0 - f.slope * dot(by_position ? p : n_out, f.axis);")],
     FILM_TESTS),
    ("film_normale_non_sortante", "épaisseur : normale tournée vers le rayon au lieu de la normale sortante",
     [("materials.slang", "float3 outward_normal(SurfacePoint sp) { return sp.front ? sp.n : -sp.n; }",
       "float3 outward_normal(SurfacePoint sp) { return sp.n; }")],
     FILM_TESTS),
    ("film_tourbillons_sans_frequence", "tourbillons : bruit lu en p au lieu de freq · p",
     [("materials.slang", "d *= 1.0 + f.swirl * film_fbm(abs(f.freq) * p);", "d *= 1.0 + f.swirl * film_fbm(p);")],
     FILM_TESTS),
    ("ombre_sans_transmittance", "ombres à travers les bulles : transmittance oubliée (T = 1)",
     [("integrator.slang", "        T *= 1.0 - t.R;\n", "        T *= 1.0;\n")],
     FILM_TESTS),
    ("feuille_sommet_mis", "traversée d'une feuille traitée comme un sommet delta pour la MIS (émission comptée en entier)",
     [("integrator.slang", "                n_pass++;\n", "                n_pass++;\n                st.count_emission = true;\n")],
     FILM_TESTS),
    ("gbuffer_feuille_miroir", "G-buffer : feuille suivie en réflexion au lieu de la traversée",
     [("temporal.slang", "                transmit = R <= 0.5;", "                transmit = false;")],
     FILM_TESTS),
    # --- scène « boîte » : volumes imbriqués (tests/test_nested.py) ---
    ("imbrication_priorite_inversee", "volumes imbriqués : le MOINS prioritaire l'emporte à l'entrée",
     [("integrator.slang", "(e >> 24) < (top >> 24);", "(e >> 24) > (top >> 24);")],
     NESTED_TESTS),
    ("imbrication_fausse_comptee", "volumes imbriqués : une fausse interface compte dans max_depth",
     [("integrator.slang", "                vol_set_medium(s, st);\n                st.o = offset_point(h.p, front ? -h.ng : h.ng);\n"
       "                depth--;", "                vol_set_medium(s, st);\n                st.o = offset_point(h.p, front ? -h.ng : h.ng);\n")],
     NESTED_TESTS),
    ("imbrication_voisin_sortie", "volumes imbriqués : à la sortie, voisin = volume quitté au lieu de celui de dessous",
     [("integrator.slang", "                other = vol_top(rest);", "                other = top;")],
     NESTED_TESTS),
    ("imbrication_sans_absorption", "volumes imbriqués : Beer-Lambert du volume courant oublié",
     [("integrator.slang", "                if (mv.absorption != 0)\n                    st.beta.scale4(",
       "                if (mv.absorption != 0 && false)\n                    st.beta.scale4(")],
     NESTED_TESTS),
    ("imbrication_indice_egal_reel", "volumes imbriqués : interface entre indices égaux comptée comme vraie (max_depth)",
     [("integrator.slang", "fake = all(n_m == n_other) && ", "fake = false && ")],
     NESTED_TESTS),
    ("debruite_perime_apres_reset", "débruitage : reset() n'invalide pas le résultat d'OIDN (vidéo : images identiques)",
     [("pathtracer/renderer.py", "reprenait l'ancien résultat d'OIDN\n        self._denoised_at = -1\n",
       "reprenait l'ancien résultat d'OIDN\n")],
     DN_TESTS),
    # --- scène « boîte » : films drainés, tonemap AgX, mousse ---
    ("film_position_ignoree", "épaisseur : mode « position » lu comme le mode « normale »",
     [("materials.slang", "dot(by_position ? p : n_out, f.axis)", "dot(n_out, f.axis)")],
     FILM_TESTS),
    ("film_origine_oubliee", "épaisseur (mode position) : origine non repliée dans d0 à l'enregistrement",
     [("pathtracer/materials.py", "d0 = self.d0 - self.slope * float(self.origin @ self.axis)", "d0 = self.d0")],
     FILM_TESTS),
    ("agx_matrices_transposees", "AgX : matrices GLSL (colonnes) lues comme des lignes",
     [("kernels.slang", "return c0 * v.x + c1 * v.y + c2 * v.z;", "return float3(dot(c0, v), dot(c1, v), dot(c2, v));")],
     TONEMAP_TESTS),
    ("agx_exposition_apres", "AgX : exposition appliquée après la courbe",
     [("kernels.slang", "return float4(agx_display(exposure * rgb), 1.0);", "return float4(exposure * agx_display(rgb), 1.0);")],
     TONEMAP_TESTS),
    ("mousse_bulle_dans_bulle", "mousse : petite bulle admise DANS une grosse (plan radical hors des centres)",
     [("pathtracer/foam.py", "if L < factor * (r + B.r[k]) or L * L < 1.1 * abs(r * r - B.r[k] ** 2):",
       "if L < factor * (r + B.r[k]):")],
     FOAM_TESTS),
    ("mousse_un_plan_au_coin", "mousse : un seul plan tangent par bulle contre la paroi (coins : calottes dans le verre)",
     [("pathtracer/foam.py", "for k in np.arange(-4, 5) * 0.25 * Rr[i]:", "for k in [0.0]:")],
     FOAM_TESTS),
    ("mousse_arete_fermante_oubliee", "mousse : arête de fermeture des parois sans bord de Plateau",
     [("pathtracer/foam.py", "            for a, b in zip(P, np.roll(P, -1, 0)):\n                border_seg.append((a, b, rm))",
       "            for a, b in zip(P[:-1], P[1:]):\n                border_seg.append((a, b, rm))")],
     FOAM_TESTS),
]

COMPILE_CHECK = (
    "import os, pathtracer, pathtracer.device as d; "
    "assert os.path.realpath(pathtracer.__file__).startswith(os.path.realpath(os.getcwd())), pathtracer.__file__; "
    "dev = d.get_device(); "
    "[d.kernel(dev, e, has_spheres=h, polarized=p, has_conductors=c, has_media=md) "
    "for e in ('render', 'probe', 'render_aov') "
    "for h in (True, False) for p in (False, True) for c in (False, True) for md in (False, True)]; "
    "[d.kernel(dev, e) for e in ('tonemap', 'resolve', 'remodulate', 'tonemap_rgb')]; "
    "[d.kernel(dev, 'render_diag', file='diag.slang', diag=g) for g in (0, 1, 2, 4, 7, 8)]; "
    "[d.kernel(dev, e, file='temporal.slang', has_spheres=h) for e in ('gbuffer', 'temporal', 'atrous', "
    "'to_oidn', 'oidn_to_tex', 'compose') for h in (True, False)]; "
    "[d.kernel(dev, e, polarized=p, sheet_shadows=sh) for e in ('render', 'probe') "
    "for p in (False, True) for sh in (False, True)]; "
    "[d.kernel(dev, e, polarized=p, has_nested=True, sheet_cross_max=32) for e in ('render', 'probe', 'render_aov') "
    "for p in (False, True)]; "
    "m = d.module(dev); m.t_fresnel; m.t_ggx_D; m.t_stokes_apply; m.t_hg_eval; m.t_film_reflection"
)


IMPORT_CHECK = COMPILE_CHECK.split("dev = d.get_device(); ")[0]


def _is_shader(fname: str) -> bool:
    return "/" not in fname or fname.endswith(".slang")


def _path(fname: str) -> str:
    """Chemin relatif à la racine du fichier visé par une mutation."""
    return fname if "/" in fname else f"pathtracer/shaders/{fname}"


def changed_files() -> set[str]:
    """Fichiers modifiés depuis le dernier commit (suivis ou non), chemins à « / »."""
    out = set()
    for cmd in (["git", "diff", "--name-only", "HEAD"], ["git", "ls-files", "--others", "--exclude-standard"]):
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if p.returncode != 0:
            raise SystemExit(f"--changed : git a échoué ({' '.join(cmd)}) : {p.stderr.strip()}")
        out |= {l.strip() for l in p.stdout.splitlines() if l.strip()}
    return out


def apply(dst: Path, edits) -> str | None:
    for fname, old, new in edits:
        f = dst / _path(fname)
        text = f.read_text(encoding="utf-8")
        if text.count(old) != 1:
            return f"{fname} : texte trouvé {text.count(old)} fois"
        f.write_text(text.replace(old, new), encoding="utf-8")
    return None


def run(name, desc, edits, tests) -> tuple[str, str, float]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"mut_{name}_") as tmp:
        dst = Path(tmp)
        skip = shutil.ignore_patterns("__pycache__", "*.pyc")
        for d in ("pathtracer", "tests"):
            shutil.copytree(ROOT / d, dst / d, ignore=skip)
        shutil.copy2(ROOT / "pyproject.toml", dst / "pyproject.toml")
        err = apply(dst, edits)
        if err:
            return "INVALIDE", err, 0.0
        env = dict(os.environ, PATHTRACER_SHADER_DIR=str(dst / "pathtracer" / "shaders"),
                   PATHTRACER_SHADER_CACHE=str(dst / "shader_cache"),   # neuf : partagé par les 2 étapes
                   PATHTRACER_OIDN_DIR=str(oidn.library_dir()), PYTHONDONTWRITEBYTECODE="1")
        # mutation Python seule : les shaders ne changent pas, seule la priorité de la copie
        # est vérifiée (la compilation complète serait faite pour rien)
        check = COMPILE_CHECK if any(_is_shader(f) for f, _, _ in edits) else IMPORT_CHECK
        c = subprocess.run([sys.executable, "-c", check], cwd=dst, env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if c.returncode != 0:
            return "NE COMPILE PAS", (c.stderr.strip().splitlines() or ["?"])[-1], time.perf_counter() - t0
        p = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q",
                            *[f"tests/{t}" for t in tests]],
                           cwd=dst, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        dt = time.perf_counter() - t0
        failed = [l.split(" - ")[0].replace("FAILED ", "") for l in p.stdout.splitlines() if l.startswith("FAILED")]
        last = (p.stdout.strip().splitlines() or [""])[-1]
        if p.returncode == 0 and "skipped" in last:
            return "NON DÉTECTÉE", f"tests sautés : {last} (OIDN absent ? python tools/get_oidn.py)", dt
        if p.returncode == 0:
            return "NON DÉTECTÉE", "tous les tests passent", dt
        if p.returncode == 1 and failed:
            return "détectée", failed[0], dt
        return "ERREUR", (p.stdout.strip().splitlines() or ["?"])[-1], dt


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="mutations à lancer (défaut : toutes)")
    ap.add_argument("-j", "--jobs", type=int, default=DEFAULT_JOBS,
                    help=f"mutations en parallèle (défaut {DEFAULT_JOBS})")
    ap.add_argument("--changed", action="store_true",
                    help="seulement les mutations dont un fichier visé ou un fichier de test a "
                         "changé depuis le dernier commit (en fin d'étape : toutes)")
    a = ap.parse_args(argv)
    unknown = set(a.names) - {m[0] for m in MUTATIONS}
    if unknown:
        print("mutations inconnues :", ", ".join(sorted(unknown)))
        return 2
    chosen = [m for m in MUTATIONS if not a.names or m[0] in a.names]
    if a.changed:
        ch = changed_files()
        chosen = [m for m in chosen
                  if any(_path(f) in ch for f, _, _ in m[2]) or any(f"tests/{t}" in ch for t in m[3])]
        print(f"--changed : {len(chosen)} mutation(s) concernée(s) par {len(ch)} fichier(s) modifié(s)\n")
    bad = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:    # sous-processus : des fils suffisent
        futs = {ex.submit(run, *m): m for m in chosen}
        for fut in as_completed(futs):
            name, desc = futs[fut][:2]
            verdict, detail, dt = fut.result()
            bad += verdict != "détectée"
            print(f"{verdict:14s} {name:26s} {dt:5.1f} s  {desc} -> {detail}", flush=True)
    print(f"\n{len(chosen) - bad}/{len(chosen)} mutations détectées en {time.perf_counter() - t0:.0f} s "
          f"({a.jobs} en parallèle)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
