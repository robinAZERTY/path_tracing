"""Rendu SlangPy : envoi de la scène compilée au GPU, structures accélératrices
matérielles (une BLAS par maillage, une BLAS d'AABB pour les sphères analytiques, une
TLAS), lancements des noyaux `render`, `probe` et `tonemap` de shaders/kernels.slang.

Mode polarisé (`polarized=True`) : noyaux `render_pol` / `probe_pol` (poids de Stokes) ;
la caméra mesure a·S pour l'analyseur `analyzer` (pathtracer/polarization.py).

Débruitage (`denoise="fast" | "balanced" | "high"`, pathtracer/denoise.py) : noyau
`render_aov` (même accumulation + albédo et normale), puis OIDN sur le RVB linéaire HDR.
`denoise=None` : aucun tampon ni noyau de plus, même code que la phase 2."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy

from . import device as dev
from . import denoise as dn
from .camera import Camera
from .materials import CONDUCTOR, FLAG_MEDIUM, FLAG_NESTED, THIN_SHEET
from .polarization import NO_FILTER, as_analyzer
from .lighttree import NODE_DTYPE
from .scene import CompiledScene, Scene
from .spectral import CMF_SCALE, XYZ_TO_SRGB_BALANCED, cie_xyz_bar

LAM_SAMPLINGS = ("uniform", "sources")      # tirage des λ (phase 4, outil 1)
LIGHT_SAMPLERS = ("cdf", "tree")            # choix de la source en NEE (phase 4, outil 2)
_SR = spy.BufferUsage.shader_resource
_AS_INPUT = spy.BufferUsage.acceleration_structure_build_input


def _buffer(device, data: np.ndarray, label: str, as_input: bool = False) -> spy.Buffer:
    """Tampon structuré ; un tableau vide devient un élément nul (aucun tampon de taille 0)."""
    data = np.ascontiguousarray(data)
    if len(data) == 0:
        data = np.zeros(1, dtype=data.dtype) if data.ndim == 1 else np.zeros((1, *data.shape[1:]), data.dtype)
    stride = data.itemsize * int(np.prod(data.shape[1:], dtype=int))
    raw = data.view(np.uint8).reshape(len(data), stride) if data.dtype.names else data
    return device.create_buffer(element_count=len(data), struct_size=stride, data=raw, label=label,
                                usage=_SR | (_AS_INPUT if as_input else spy.BufferUsage.none))


def _build(device, desc, kind, label):
    sizes = device.get_acceleration_structure_sizes(desc)
    scratch = device.create_buffer(size=max(sizes.scratch_size, 4), usage=spy.BufferUsage.unordered_access)
    acc = device.create_acceleration_structure(kind=kind, size=sizes.acceleration_structure_size, label=label)
    enc = device.create_command_encoder()
    enc.build_acceleration_structure(desc=desc, dst=acc, src=None, scratch_buffer=scratch)
    device.submit_command_buffer(enc.finish())
    return acc, scratch


@dataclass
class ProbeResult:
    """Chemins issus d'un même rayon : radiance L (n, 4) aux longueurs d'onde lam (n, 4)."""
    L: np.ndarray
    lam: np.ndarray

    def per_path(self) -> np.ndarray:
        """Estimateur par chemin de la radiance moyenne sur λ (spectre plat : la radiance)."""
        return self.L.mean(axis=1)

    def luminance(self) -> np.ndarray:
        """Estimateur par chemin de la luminance Y."""
        return CMF_SCALE * 0.25 * np.sum(self.L * cie_xyz_bar(self.lam)[..., 1], axis=1)

    @staticmethod
    def mean_se(x: np.ndarray) -> tuple[float, float]:
        return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))

    def mean(self) -> tuple[float, float]:
        return self.mean_se(self.per_path())


#: courbes d'affichage (index = `curve` des noyaux tonemap)
CURVES = ("clip", "agx")


class Renderer:
    def __init__(self, scene: Scene | CompiledScene, camera: Camera | None = None, width: int = 64,
                 height: int = 64, *, max_depth: int = 8, use_nee: bool = True, seed: int = 0,
                 max_volume_events: int = 1 << 16,
                 device: spy.Device | None = None, polarized: bool = False, analyzer=None,
                 denoise: str | None = None, demodulate: bool = False, working_space: str = "srgb",
                 aov_rough_threshold: float = 0.0, denoise_path: str = "shared",
                 lam_sampling: str = "uniform", light_sampler: str = "cdf", light_tree_leaf: int = 1,
                 sheet_shadows: bool = True, sheet_cross_max: int = 8, curve: str = "clip"):
        """denoise : None (rendu brut seul) ou qualité OIDN ; demodulate : couleur divisée par
        l'albédo avant OIDN puis remultipliée ; working_space : RVB linéaire de travail du
        débruiteur ("srgb" ou "rec2020") ; aov_rough_threshold : α sous lequel un GGX est
        traité comme spéculaire pour les AOV ; denoise_path : "shared" (sans copie) ou "copy" ;
        max_volume_events : diffusions au plus dans un milieu, par chemin, comptées à part de
        max_depth (au-delà le chemin s'arrête : biais mesuré, README) ;
        lam_sampling (phase 4, outil 1) : "uniform" (héros uniforme, comme avant) ou "sources"
        (λ selon les spectres des sources, poids 1/p(λ) ; sans biais, moins de bruit spectral) ;
        light_sampler (phase 4, outil 2) : "cdf" (source ∝ puissance, comme avant) ou "tree"
        (arbre de sources : source ∝ importance au point éclairé, pathtracer/lighttree.py) ;
        light_tree_leaf : sources d'un même émetteur au plus par feuille de l'arbre (moins de
        niveaux à descendre ; dans la feuille, choix ∝ puissance) ;
        sheet_shadows (itération 3, étape 3) : les rayons d'ombre traversent les ThinSheet
        (bulles) avec la transmittance 1 − R(λ) ; mode non polarisé seulement (en mode
        polarisé, les feuilles arrêtent les rayons d'ombre) ;
        sheet_cross_max (scène « boîte ») : traversées de feuilles au plus par segment (au-delà,
        le chemin et le rayon d'ombre s'arrêtent : biais mesuré pour une mousse) ;
        curve : courbe d'affichage, "clip" (écrêtage + sRGB, défaut) ou "agx" (tonemap filmique
        AgX, kernels.slang) ; modifiable ensuite (attribut `curve`)."""
        if curve not in CURVES:
            raise ValueError(f"curve : {curve!r} (attendu : {', '.join(CURVES)})")
        self.curve = curve
        self.sheet_cross_max = int(sheet_cross_max)
        self.sheet_shadows = bool(sheet_shadows)
        self.light_tree_leaf = int(light_tree_leaf)
        self.device = device or dev.get_device()
        self.lam_sampling = lam_sampling
        self.polarized = bool(polarized)
        self.analyzer = analyzer
        self.compiled = scene.compile() if isinstance(scene, Scene) else scene
        self.camera = camera or Camera((0, 0, -5), (0, 0, 0))
        self.max_depth = int(max_depth)
        self.use_nee = bool(use_nee)
        self.max_volume_events = int(max_volume_events)
        self._phase_test = 0            # mesure seulement (tools/polar_volume.py) : PHASE_TEST
        self.seed = int(seed)
        self.exposure = 1.0
        self.sample_count = 0
        self._upload()
        self.light_sampler = light_sampler
        self.k_tonemap = dev.kernel(self.device, "tonemap")
        self.accum = None
        self.aux = None
        self.denoiser = None
        self.demodulate = bool(demodulate)
        self.demod_eps = 1e-3
        self.aov_rough_threshold = float(aov_rough_threshold)
        self.denoise_path = denoise_path
        self.denoise_ms = {}
        self._denoised_at = -1
        self.working_space = working_space
        self.m_work = dn.working_matrix(working_space)
        self._material_rgb = None
        self._denoise = None
        if denoise is not None:
            self._check_quality(denoise)
            self._denoise = denoise
        self.resize(width, height)

    # ------------------------------------------------------------------
    @property
    def analyzer(self):
        """Analyseur de la caméra (covecteur de Stokes) ; None : sans filtre. Mode polarisé
        seulement ; le changer ne remet pas l'accumulation à zéro (à faire par l'appelant)."""
        return self._analyzer

    @analyzer.setter
    def analyzer(self, a):
        if a is not None and not self.polarized:
            raise ValueError("un analyseur (filtre polarisant) demande Renderer(polarized=True)")
        self._analyzer = None if a is None else as_analyzer(a)

    @property
    def lam_sampling(self) -> str:
        """Tirage des λ : "uniform" ou "sources" (outil 1). Le changer ne remet pas
        l'accumulation à zéro (à faire par l'appelant, comme pour l'analyseur)."""
        return self._lam_sampling

    @lam_sampling.setter
    def lam_sampling(self, v: str):
        if v not in LAM_SAMPLINGS:
            raise ValueError(f"lam_sampling : {' ou '.join(LAM_SAMPLINGS)}")
        self._lam_sampling = v

    @property
    def light_sampler(self) -> str:
        """Choix de la source en NEE : "cdf" ou "tree" (outil 2 ; arbre construit au premier
        usage). Le changer ne remet pas l'accumulation à zéro (à faire par l'appelant)."""
        return self._light_sampler

    @light_sampler.setter
    def light_sampler(self, v: str):
        if v not in LIGHT_SAMPLERS:
            raise ValueError(f"light_sampler : {' ou '.join(LIGHT_SAMPLERS)}")
        if v == "tree" and self.compiled.n_lights > 0 and self.light_tree is None:
            from .lighttree import build_light_tree
            self.light_tree = build_light_tree(self.compiled, leaf_size=self.light_tree_leaf)
            for k, a in (("light_nodes", self.light_tree.nodes), ("light_trails", self.light_tree.gpu_index())):
                self.buffers[k] = self.scene_data[k] = _buffer(self.device, a, k)
        self._light_sampler = v

    @staticmethod
    def _check_quality(q):
        if q not in dn.QUALITIES:
            raise ValueError(f"denoise : None ou {', '.join(dn.QUALITIES)}")

    @property
    def denoise(self) -> str | None:
        """Qualité du débruiteur (None : coupé). Activer remet l'accumulation à zéro (les
        sommes d'albédo et de normale doivent couvrir les mêmes échantillons)."""
        return self._denoise

    @denoise.setter
    def denoise(self, q):
        if q is not None:
            self._check_quality(q)
        was = self._denoise
        self._denoise = q
        if q is not None and was is None:
            self._alloc_denoise()
            self.reset()

    def _alloc_denoise(self):
        usage = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
        self.aux = {k: self.device.create_texture(format=spy.Format.rgba32_float, width=self.width,
                                                  height=self.height, usage=usage, label=f"aux_{k}")
                    for k in ("albedo", "normal")}
        if self._material_rgb is None:
            self._material_rgb = _buffer(self.device, dn.material_rgb(self.compiled, self.m_work), "material_rgb")
        self.denoiser = None                    # créé au premier débruitage (charge OIDN)
        self._denoised_at = -1

    def _get_denoiser(self) -> dn.Denoiser:
        if self.denoiser is None:
            self.denoiser = dn.Denoiser(self.device, self.width, self.height, self.denoise_path)
        return self.denoiser

    def _kernel(self, entry: str):
        c = self.compiled
        kw = {}
        if entry in ("render", "render_aov") and self._lam_sampling == "sources":
            kw["lam_source"] = True             # sinon : constante absente ou fausse, mêmes bits
        if self._light_sampler == "tree" and c.n_lights > 0:
            kw["light_tree"] = True
        return dev.kernel(self.device, entry, has_spheres=len(c.spheres) > 0, polarized=self.polarized,
                          has_conductors=bool((c.materials["kind"] == CONDUCTOR).any()),
                          has_media=bool((c.materials["flags"] & FLAG_MEDIUM).any()),
                          phase_test=self._phase_test, has_films=c.n_films > 0,
                          sheet_shadows=self.sheet_shadows and not self.polarized
                          and bool((c.materials["kind"] == THIN_SHEET).any()),
                          has_nested=bool((c.materials["flags"] & FLAG_NESTED).any()),
                          sheet_cross_max=self.sheet_cross_max, **kw)

    def _analyzer_vec(self, a=None):
        a = self._analyzer if a is None else as_analyzer(a)
        return spy.float4(*(NO_FILTER if a is None else a))

    def _upload(self):
        d, c = self.device, self.compiled
        self.light_tree = None
        self._keep = []                                  # tampons de construction gardés en vie
        self.buffers = {
            "positions": _buffer(d, c.positions, "positions"),
            "normals": _buffer(d, c.normals, "normals"),
            "indices": _buffer(d, c.indices, "indices"),
            "objects": _buffer(d, c.objects, "objects"),
            "spheres": _buffer(d, c.spheres, "spheres"),
            "materials": _buffer(d, c.materials, "materials"),
            "lights": _buffer(d, c.lights, "lights"),
            "light_cdf": _buffer(d, c.light_cdf, "light_cdf"),
            "lam_inv": _buffer(d, c.lam_inv, "lam_inv"),          # outil 1 (lue si LAM_SOURCE)
            "films": _buffer(d, c.films, "films"),                # couches minces (ligne factice sans film)
            # outil 2 : éléments factices jusqu'au premier usage de l'arbre (light_sampler)
            "light_nodes": _buffer(d, np.zeros(1, NODE_DTYPE), "light_nodes"),
            "light_trails": _buffer(d, np.zeros(1, np.uint32), "light_trails"),
        }
        self.buffers["spectra"] = {"values": _buffer(d, c.spectrum_values, "spectrum_values")}
        geom = spy.AccelerationStructureGeometryFlags.opaque
        blases = []
        for k, (pos, idx) in enumerate(c.meshes):
            p4 = np.zeros((len(pos), 4), np.float32)
            p4[:, :3] = pos
            pb = _buffer(d, p4, f"blas_pos{k}", as_input=True)
            ib = _buffer(d, idx.ravel(), f"blas_idx{k}", as_input=True)
            tri = spy.AccelerationStructureBuildInputTriangles({
                "vertex_buffers": [pb], "vertex_format": spy.Format.rgb32_float,
                "vertex_count": len(pos), "vertex_stride": 16,
                "index_buffer": ib, "index_format": spy.IndexFormat.uint32, "index_count": idx.size,
                "flags": geom})
            acc, scratch = _build(d, spy.AccelerationStructureBuildDesc({"inputs": [tri]}),
                                  spy.AccelerationStructureKind.bottom_level, f"blas{k}")
            blases.append((k, acc))
            self._keep += [pb, ib, scratch]
        if len(c.spheres):
            cr = c.spheres["center_radius"].astype(np.float64)
            aabb = np.concatenate([cr[:, :3] - cr[:, 3:], cr[:, :3] + cr[:, 3:]], axis=1).astype(np.float32)
            ab = _buffer(d, aabb, "sphere_aabbs", as_input=True)
            pp = spy.AccelerationStructureBuildInputProceduralPrimitives({
                "aabb_buffers": [ab], "aabb_stride": 24, "primitive_count": len(aabb), "flags": geom})
            acc, scratch = _build(d, spy.AccelerationStructureBuildDesc({"inputs": [pp]}),
                                  spy.AccelerationStructureKind.bottom_level, "blas_spheres")
            blases.append((len(c.objects) - 1, acc))
            self._keep += [ab, scratch]
        inst = d.create_acceleration_structure_instance_list(len(blases))
        for i, (obj, acc) in enumerate(blases):
            inst.write(i, {
                "transform": spy.float3x4.identity(), "instance_id": obj, "instance_mask": 0xFF,
                "instance_contribution_to_hit_group_index": 0,
                "flags": spy.AccelerationStructureInstanceFlags.none,
                "acceleration_structure": acc.handle})
        self.tlas, scratch = _build(d, spy.AccelerationStructureBuildDesc({"inputs": [inst.build_input_instances()]}),
                                    spy.AccelerationStructureKind.top_level, "tlas")
        d.wait()
        self._keep += [scratch, inst]
        self.blases = blases
        self.scene_data = dict(self.buffers, tlas=self.tlas, n_lights=c.n_lights, background=c.background)

    def _settings(self, max_depth=None, use_nee=None, max_volume_events=None) -> dict:
        return {"max_depth": int(self.max_depth if max_depth is None else max_depth),
                "use_nee": int(self.use_nee if use_nee is None else use_nee),
                "max_volume_events": int(self.max_volume_events if max_volume_events is None
                                         else max_volume_events)}

    # ------------------------------------------------------------------
    def resize(self, width: int, height: int):
        self.width, self.height = int(width), int(height)
        usage = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
        self.accum = self.device.create_texture(format=spy.Format.rgba32_float, width=self.width,
                                                height=self.height, usage=usage, label="accum")
        self.output = self.device.create_texture(format=spy.Format.rgba32_float, width=self.width,
                                                 height=self.height, usage=usage, label="output")
        self.aux = self.denoiser = None
        if self._denoise is not None:
            self._alloc_denoise()
        self.reset()

    def reset(self, encoder: spy.CommandEncoder | None = None, seed: int | None = None):
        """Remise à zéro de l'accumulation ; `seed` : nouvelle graine (sinon inchangée)."""
        if seed is not None:
            self.seed = int(seed)
        own = encoder is None
        enc = self.device.create_command_encoder() if own else encoder
        enc.clear_texture_float(self.accum, clear_value=spy.float4(0.0))
        if self.aux is not None:
            for tex in self.aux.values():
                enc.clear_texture_float(tex, clear_value=spy.float4(0.0))
        if own:
            self.device.submit_command_buffer(enc.finish())
        self.sample_count = 0
        # le débruité ne vaut plus : sans cela, une nouvelle accumulation arrivée au même nombre
        # de spp (images d'une vidéo) reprenait l'ancien résultat d'OIDN
        self._denoised_at = -1

    def _render_params(self, spp: int) -> dict:
        pos, right, up, fwd = self.camera.basis(self.width, self.height)
        f3 = lambda v: spy.float3(*map(float, v))
        return {"cam_pos": f3(pos), "cam_right": f3(right), "cam_up": f3(up), "cam_fwd": f3(fwd),
                "size": spy.uint2(self.width, self.height), "sample_base": self.sample_count,
                "spp": int(spp), "seed": self.seed & 0xFFFFFFFF, "cmf_scale": CMF_SCALE,
                "cfg": self._settings(), "analyzer": self._analyzer_vec()}

    def render(self, spp: int = 1, encoder: spy.CommandEncoder | None = None, chunk: int | None = None,
               target: spy.Texture | None = None):
        """Ajoute `spp` échantillons par pixel ; découpé en lancements de `chunk` spp au plus
        (par défaut ~4 M d'échantillons par lancement, sous le délai de garde de Windows).
        `target` (itération 3, pathtracer/temporal.py) : texture qui reçoit les sommes au lieu de
        `accum` (même noyau, même format (XYZ sommé, nombre d'échantillons)). Les indices
        d'échantillons continuent de `sample_count`, qui avance dans tous les cas."""
        if chunk is None:
            chunk = max(1, min(256, (1 << 22) // (self.width * self.height)))
        left = int(spp)
        dest = self.accum if target is None else target
        if self._denoise is not None:
            self._render_aov(left, encoder, chunk, dest)
            return
        k_render = self._kernel("render")
        while left > 0:
            n = min(chunk, left)
            k_render.dispatch(thread_count=[self.width, self.height, 1], command_encoder=encoder,
                              p=self._render_params(n), scene=self.scene_data, accum=dest)
            self.sample_count += n
            left -= n

    def _aov_params(self) -> dict:
        bg = dn.background_rgb(self.compiled, self.m_work)
        return {"background_rgb": spy.float3(*map(float, bg)), "rough_threshold": self.aov_rough_threshold}

    def _render_aov(self, left: int, encoder, chunk: int, dest):
        k = self._kernel("render_aov")
        ap = self._aov_params()
        while left > 0:
            n = min(chunk, left)
            k.dispatch(thread_count=[self.width, self.height, 1], command_encoder=encoder,
                       p=self._render_params(n), scene=self.scene_data, ap=ap, material_rgb=self._material_rgb,
                       accum=dest, aux_albedo=self.aux["albedo"], aux_normal=self.aux["normal"])
            self.sample_count += n
            left -= n

    # --- débruitage ------------------------------------------------------
    def _resolve(self, encoder):
        m = self.m_work
        f3 = lambda v: spy.float3(*map(float, v))
        b = self.denoiser.buffers
        p = {"size": spy.uint2(self.width, self.height), "m0": f3(m[0]), "m1": f3(m[1]), "m2": f3(m[2]),
             "clamp_negative": 1, "demodulate": int(self.demodulate), "eps": self.demod_eps}
        dev.kernel(self.device, "resolve").dispatch(
            thread_count=[self.width, self.height, 1], command_encoder=encoder, p=p, accum=self.accum,
            aux_albedo=self.aux["albedo"], aux_normal=self.aux["normal"],
            color=b["color"], albedo=b["albedo"], normal=b["normal"])

    def denoise_now(self, quality: str | None = None, aux: bool = True) -> dict:
        """Débruite l'accumulation courante (synchrone) ; rend les durées en ms : attente du
        GPU (rendu en file + resolve), OIDN, copies (chemin « copy »), remodulation."""
        q = quality or self._denoise
        if q is None or self.aux is None:
            raise RuntimeError("débruiteur coupé : Renderer(denoise=...) ou r.denoise = ...")
        self._get_denoiser()
        t0 = time.perf_counter()
        enc = self.device.create_command_encoder()
        self._resolve(enc)
        self.device.submit_command_buffer(enc.finish())
        self.device.wait()
        t1 = time.perf_counter()
        self.denoiser.run(q, aux)
        t2 = time.perf_counter()
        if self.demodulate:
            dev.kernel(self.device, "remodulate").dispatch(
                thread_count=[self.width * self.height, 1, 1], n=self.width * self.height, eps=self.demod_eps,
                albedo=self.denoiser.buffers["albedo"], rgb=self.denoiser.buffers["output"])
            self.device.wait()
        t3 = time.perf_counter()
        self._denoised_at = self.sample_count
        self.denoise_ms = {"wait": (t1 - t0) * 1e3, "oidn": self.denoiser.last_ms["oidn"],
                           "copy": self.denoiser.last_ms["copy"], "remod": (t3 - t2) * 1e3,
                           "total": (t3 - t0) * 1e3}
        return self.denoise_ms

    def denoise_signed(self, rgb: np.ndarray, quality: str | None = None) -> np.ndarray:
        """Débruite une image RVB SIGNÉE (H, W, 3), dans l'espace de travail, avec les AOV de
        l'accumulation courante — pour S1, S2, S3 de Stokes (2·I(analyseur) − S0). OIDN attend
        du HDR positif : parties positive et négative débruitées séparément, puis soustraites
        (mesuré meilleur que de débruiter les images d'analyseurs puis de les combiner,
        tools/denoise_eval.py --study polar). Sans démodulation."""
        q = quality or self._denoise
        self._ensure_denoised()                  # resolve : albédo et normale pour OIDN
        d = self.denoiser
        rgb = np.asarray(rgb, dtype=np.float64)
        out = []
        for part in (np.maximum(rgb, 0.0), np.maximum(-rgb, 0.0)):
            a = np.zeros((self.height, self.width, 4), np.float32)
            a[..., :3] = part
            d.buffers["color"].copy_from_numpy(a)
            self.device.wait()
            d.run(q)
            out.append(d.read("output").astype(np.float64))
        self._denoised_at = -1                   # tampons couleur et sortie réutilisés
        return out[0] - out[1]

    def _ensure_denoised(self):
        if self._denoised_at != self.sample_count:
            self.denoise_now()

    def tonemap(self, encoder: spy.CommandEncoder | None = None, source: str | None = None):
        """Image affichable dans `output`. source : "raw" (accumulation brute), "denoised",
        "albedo", "normal" ; par défaut "denoised" si le débruiteur est actif, sinon "raw".
        Les sources débruitées lisent le dernier `denoise_now()` (lancé ici s'il est périmé et
        qu'aucun encodeur n'est fourni)."""
        source = source or ("denoised" if self._denoise else "raw")
        f3 = lambda v: spy.float3(*map(float, v))
        if source != "raw":
            if self.aux is None:
                raise RuntimeError(f"source {source!r} : débruiteur coupé")
            if encoder is None or self.denoiser is None:
                self._ensure_denoised()
            md = XYZ_TO_SRGB_BALANCED @ np.linalg.inv(self.m_work)     # RVB de travail → sRGB
            buf = {"denoised": "output", "albedo": "albedo", "normal": "normal"}[source]
            dev.kernel(self.device, "tonemap_rgb").dispatch(
                thread_count=[self.width, self.height, 1], command_encoder=encoder,
                size=spy.uint2(self.width, self.height), m0=f3(md[0]), m1=f3(md[1]), m2=f3(md[2]),
                exposure=float(self.exposure if source == "denoised" else 1.0), as_normal=int(source == "normal"),
                curve=CURVES.index(self.curve) if source == "denoised" else 0, rgb=self.denoiser.buffers[buf], output=self.output)
            return
        m = XYZ_TO_SRGB_BALANCED
        self.k_tonemap.dispatch(
            thread_count=[self.width, self.height, 1], command_encoder=encoder,
            size=spy.uint2(self.width, self.height), m0=f3(m[0]), m1=f3(m[1]), m2=f3(m[2]),
            exposure=float(self.exposure), curve=CURVES.index(self.curve), accum=self.accum, output=self.output)

    # ------------------------------------------------------------------
    def xyz(self) -> np.ndarray:
        """Image XYZ moyenne (H, W, 3), float64."""
        a = self.accum.to_numpy().astype(np.float64)
        return a[..., :3] / np.maximum(a[..., 3:4], 1.0)

    def raw_rgb(self) -> np.ndarray:
        """Image brute en RVB linéaire de travail (H, W, 3), float64, sans écrêtage."""
        return self.xyz() @ self.m_work.T

    def denoised_rgb(self) -> np.ndarray:
        """Image débruitée (RVB linéaire de travail, HDR), float64."""
        self._ensure_denoised()
        return self.denoiser.read("output").astype(np.float64)

    def denoised_xyz(self) -> np.ndarray:
        """Image débruitée ramenée en XYZ (comparable à xyz())."""
        return self.denoised_rgb() @ np.linalg.inv(self.m_work).T

    def aov(self) -> tuple[np.ndarray, np.ndarray]:
        """(albédo, normale) moyens par pixel (H, W, 3), float64, lus dans les accumulateurs
        (sans OIDN) ; normale en espace monde, moyenne de normales unitaires."""
        if self.aux is None:
            raise RuntimeError("AOV : débruiteur coupé")
        n = np.maximum(self.accum.to_numpy()[..., 3:4].astype(np.float64), 1.0)
        return tuple(self.aux[k].to_numpy()[..., :3].astype(np.float64) / n for k in ("albedo", "normal"))

    def albedo(self) -> np.ndarray:
        """AOV albédo moyen par pixel (H, W, 3), tel que lu par OIDN."""
        self._ensure_denoised()
        return self.denoiser.read("albedo").astype(np.float64)

    def normal(self) -> np.ndarray:
        """AOV normale moyenne par pixel (H, W, 3), espace monde, tel que lu par OIDN."""
        self._ensure_denoised()
        return self.denoiser.read("normal").astype(np.float64)

    def save_png(self, path, source: str | None = None):
        self.tonemap(source=source)
        rgb = self.output.to_numpy()[..., :3]
        img = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        spy.Bitmap(np.ascontiguousarray(img)).write(str(path))

    def probe(self, origin, direction, n: int, seed: int = 0, wavelength: float | None = None,
              max_depth: int | None = None, use_nee: bool | None = None, analyzer=None,
              up=(0.0, 1.0, 0.0), max_volume_events: int | None = None) -> ProbeResult:
        """`n` chemins depuis `origin` dans la direction `direction` (normalisée ici).
        Mode polarisé : mesure par `analyzer` (défaut : celui du rendu) dans la base
        x = direction × up, y = haut."""
        if analyzer is not None and not self.polarized:
            raise ValueError("un analyseur demande Renderer(polarized=True)")
        o = np.asarray(origin, dtype=float)
        dvec = np.asarray(direction, dtype=float)
        dvec = dvec / np.linalg.norm(dvec)
        upv = np.asarray(up, dtype=float)
        if np.linalg.norm(np.cross(dvec, upv)) < 1e-6:
            raise ValueError("up ne doit pas être parallèle à la direction")
        k_probe = self._kernel("probe")
        out_L, out_lam = [], []
        chunk = 1 << 21
        for base in range(0, int(n), chunk):
            m = min(chunk, int(n) - base)
            bl = self.device.create_buffer(element_count=m, struct_size=16, usage=spy.BufferUsage.unordered_access)
            bw = self.device.create_buffer(element_count=m, struct_size=16, usage=spy.BufferUsage.unordered_access)
            params = {"origin": spy.float3(*o), "dir": spy.float3(*dvec), "n": m, "base": base,
                      "seed": int(seed) & 0xFFFFFFFF, "fixed_lambda": float(wavelength or 0.0),
                      "cfg": self._settings(max_depth, use_nee, max_volume_events), "analyzer": self._analyzer_vec(analyzer),
                      "up": spy.float3(*upv)}
            k_probe.dispatch(thread_count=[m, 1, 1], p=params, scene=self.scene_data, out_L=bl, out_lam=bw)
            out_L.append(bl.to_numpy().view(np.float32).reshape(m, 4))
            out_lam.append(bw.to_numpy().view(np.float32).reshape(m, 4))
        return ProbeResult(np.concatenate(out_L).astype(np.float64), np.concatenate(out_lam).astype(np.float64))
