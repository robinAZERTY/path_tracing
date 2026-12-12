"""Rendu de DIAGNOSTIC (phase 4, étape 3) : oracles qui retirent une source de bruit à la fois
(shaders/diag.slang). Jamais utilisé par le moteur ; sert à tools/diag_eval.py.

    r = DiagRenderer(scene, camera, w, h, max_depth=32)
    r.render_diag(spp, all_lights=True, lam_passes=4, lam_source=False, split=16, count=True)

Oracles (tous sans biais, vérifiés par tests/test_diag.py) :
- all_lights : NEE vers TOUTES les sources à chaque sommet NEE (un rayon d'ombre chacune ;
  MIS avec les densités sans la pmf du choix) : retire le bruit du choix de la source ;
- lam_passes = 4 : 16 λ stratifiées par chemin (même géométrie, valable si elle ne dépend
  pas de λ : `check_lambda_independent`) : retire l'essentiel du bruit spectral ;
- lam_source : λ tirées selon une densité ∝ (Σ spectres des sources) × (x̄ + ȳ + z̄), mêlée
  à 5 % d'uniforme (défensif) ; le remède réaliste au bruit spectral ;
- split = K : K continuations indépendantes après la 1re diffusion dans un milieu ;
- count : rayons d'ombre tirés, visibles et luminance apportée, par classe de face :
  0 diélectrique à milieu, normale −z (relief de la lithophanie, côté caméra), 1 normale +z
  (face plane, côté lumière), 2 tranches, 3 autres matériaux ;
- caustics : image à part des chemins « caustiques » (émission atteinte par tirage de la BSDF
  après un sommet non spéculaire puis un ou plusieurs sommets spéculaires : L S+ D … E),
  `caustic_xyz()` ; le reste de l'image s'en déduit par différence.
"""
from __future__ import annotations

import numpy as np
import slangpy as spy

from . import device as dev
from .materials import CONDUCTOR, Conductor, Dielectric, Lambertian, Light, Mirror
from .renderer import Renderer
from .scene import Scene, lambda_density
from .spectral import CMF_SCALE

DIAG_ALL_LIGHTS, DIAG_SPLIT, DIAG_COUNT, DIAG_CLASS = 1, 2, 4, 8
FACE_CLASSES = ("milieu, normale −z (relief)", "milieu, normale +z (plan)", "milieu, tranches", "autres")


def _constant(spec) -> bool:
    v = spec.bake()
    return float(np.ptp(v)) <= 1e-9 * max(1.0, float(np.abs(v).max()))


def check_lambda_independent(scene: Scene) -> None:
    """Lève ValueError si la géométrie des chemins peut dépendre de λ (oracle « λ denses ») :
    indice dispersif, albédo, réflectance ou σ non constants, conducteur."""
    for _, m in scene.objects:
        if isinstance(m, Light):
            continue
        if isinstance(m, Conductor):
            raise ValueError("conducteur : réflectance de Fresnel dépendant de λ")
        if isinstance(m, Dielectric):
            sp = m.spectra()
            for key in ("ior", "albedo", "emission", "absorption"):
                if key in sp and not _constant(sp[key]):
                    raise ValueError(f"diélectrique : {key} dépend de λ")
        elif isinstance(m, (Lambertian, Mirror)):
            for key, s in m.spectra().items():
                if not _constant(s):
                    raise ValueError(f"{type(m).__name__} : {key} dépend de λ")


def source_density(scene: Scene, uniform_mix: float = 0.05) -> np.ndarray:
    """Densité (par nm) constante par bins de 1 nm : ∝ (Σ émission × aire) × (x̄ + ȳ + z̄),
    mêlée à `uniform_mix` d'uniforme ; intégrale 1 sur [380, 780] nm. Depuis l'outil 1 de la
    phase 4, c'est la densité du moteur (`scene.lambda_density`)."""
    return lambda_density(scene.objects, uniform_mix)


class DiagRenderer(Renderer):
    """Renderer + point d'entrée render_diag (non polarisé, sans débruiteur)."""

    def __init__(self, scene: Scene, camera, width: int, height: int, **kw):
        if not isinstance(scene, Scene):
            raise TypeError("DiagRenderer : une Scene (pas une scène compilée)")
        self.scene = scene
        self.nee_stats = None                 # créé par resize (appelé par Renderer.__init__)
        super().__init__(scene, camera, width, height, **kw)
        self.lam_pdf = self.compiled.lam_pdf    # densité de λ selon les sources (par nm, bins de 1 nm)

    def resize(self, width: int, height: int):
        super().resize(width, height)
        self.nee_stats = self.device.create_buffer(element_count=4 * self.width * self.height, struct_size=16,
                                                   usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                                                   label="nee_stats")
        self.caustic_accum = self.device.create_buffer(element_count=self.width * self.height, struct_size=16,
                                                       usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
                                                       label="caustic_accum")
        self._clear_stats()

    def caustic_xyz(self) -> np.ndarray:
        """Part caustique de l'image XYZ moyenne (H, W, 3)."""
        a = self.caustic_accum.to_numpy().view(np.float32).reshape(self.height, self.width, 4).astype(np.float64)
        return a[..., :3] / np.maximum(a[..., 3:4], 1)

    def _clear_stats(self):
        if self.nee_stats is not None:
            self.nee_stats.copy_from_numpy(np.zeros((4 * self.width * self.height, 4), np.float32))
        if getattr(self, "caustic_accum", None) is not None:
            self.caustic_accum.copy_from_numpy(np.zeros((self.width * self.height, 4), np.float32))
        self.evaluations = 0

    def reset(self, encoder=None, seed=None):
        super().reset(encoder, seed)
        if getattr(self, "nee_stats", None) is not None:
            self._clear_stats()

    def render_diag(self, spp: int, all_lights: bool = False, lam_passes: int = 1, lam_source: bool = False,
                    split: int = 1, count: bool = False, chunk: int | None = None, budget: int | None = None,
                    caustics: bool = False):
        if self.polarized or self._denoise is not None:
            raise ValueError("render_diag : non polarisé, sans débruiteur")
        if lam_passes not in (1, 4):
            raise ValueError("lam_passes : 1 ou 4")
        if lam_passes == 4:
            check_lambda_independent(self.scene)
        mask = ((DIAG_ALL_LIGHTS if all_lights else 0) | (DIAG_SPLIT if split > 1 else 0) | (DIAG_COUNT if count else 0)
                | (DIAG_CLASS if caustics else 0))
        c = self.compiled
        tree = self.light_sampler == "tree" and c.n_lights > 0      # outil 2 (compteurs comparés)
        if tree and all_lights:
            raise ValueError("render_diag : all_lights sans l'arbre de sources (light_sampler='cdf')")
        k = dev.kernel(self.device, "render_diag", file="diag.slang", has_spheres=len(c.spheres) > 0,
                       has_conductors=bool((c.materials["kind"] == CONDUCTOR).any()), has_media=True, diag=mask,
                       light_tree=tree, has_films=c.n_films > 0)
        per = lam_passes * int(split)
        # coût d'un échantillon de pixel ≈ per × (nombre de sources si toutes) : lancements de
        # `budget` unités au plus, par tuiles et par paquets de spp
        cost = per * (max(1, c.n_lights) if all_lights else 1)
        budget = 1 << 22 if budget is None else int(budget)
        px = self.width * self.height
        if cost * px <= budget:
            tiles = [((0, 0), (self.width, self.height))]
            chunk = max(1, min(256, budget // (cost * px))) if chunk is None else chunk
        else:
            side = max(8, int((budget / cost) ** 0.5) // 8 * 8)
            tiles = [((x, y), (min(side, self.width - x), min(side, self.height - y)))
                     for y in range(0, self.height, side) for x in range(0, self.width, side)]
            chunk = 1
        # ressources inutilisées éliminées par le compilateur : ne lier que celles qui servent
        # (caustic_accum est écrit dans tous les modes, shaders/diag.slang) ; la table des λ
        # selon les sources est dans la scène (scene.lam_inv)
        res = {"accum": self.accum, "caustic_accum": self.caustic_accum}
        if count:
            res["nee_stats"] = self.nee_stats
        left = int(spp)
        while left > 0:
            n = min(chunk, left)
            p = self._render_params(n)
            p.pop("analyzer")
            p.update(lam_passes=int(lam_passes), split=int(split), lam_source=int(bool(lam_source)))
            for (ox, oy), (tw, th) in tiles:
                p.update(tile_origin=spy.uint2(ox, oy), tile_size=spy.uint2(tw, th))
                k.dispatch(thread_count=[tw, th, 1], P=p, scene=self.scene_data, **res)
                if len(tiles) > 1:
                    self.device.wait()
            self.sample_count += n
            self.evaluations += n * per
            left -= n

    def nee_counts(self) -> dict:
        """Par classe de face : rayons d'ombre tirés et visibles, luminance Y apportée (par
        échantillon de pixel, moyenne sur l'image ; unités de l'image)."""
        a = self.nee_stats.to_numpy().view(np.float32).reshape(self.height, self.width, 4, 4).astype(np.float64)
        n = max(self.evaluations, 1)
        out = {}
        for c, name in enumerate(FACE_CLASSES):
            t = a[:, :, c].sum(axis=(0, 1)) / (n * self.width * self.height)
            out[name] = {"tires": float(t[0]), "visibles": float(t[1]), "Y": float(t[2] * CMF_SCALE * 0.25)}
        return out
