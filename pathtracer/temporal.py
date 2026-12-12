"""Régime « en mouvement » du visualiseur (itération 3, étape 1) : réutilisation temporelle
des échantillons dans l'esprit de SVGF, puis filtre spatial (à trous, ou OIDN sur
l'historique). Noyaux : shaders/temporal.slang.

    tf = TemporalFilter(renderer, n_max=32, spatial="atrous")
    enc = tf.step(enc, camera, spp, moving)    # rend une image, met à jour l'historique
    tf.compose(enc)                            # → renderer.output (sRGB, exposition du Renderer)

Deux régimes :
- en mouvement : chaque image rend `spp` échantillons dans `frame` (même noyau `render`,
  autre texture), puis l'historique reprojeté (plafonné à `n_max` images) et le filtre
  spatial donnent l'image affichée. Biaisé, assumé : décalage de l'historique, traînées.
- à l'arrêt : à la première image immobile, l'accumulation EXACTE du Renderer (`accum`) est
  remise à zéro (nouvelle graine) ; chaque image y est ajoutée, avec les mêmes opérations
  que `Renderer.render` (mêmes bits si une image = un lancement). L'affichage passe en fondu
  de l'image filtrée à l'accumulation exacte entre `settle_spp` et 4 × `settle_spp`
  échantillons exacts. Pendant ce temps l'historique continue, sans plafond.

À travers le verre (étape 2, `through_glass`) : la reprojection de l'étape 1 suit le premier
impact ; à travers le verre et dans les miroirs, l'image vue se déplace autrement que la
surface. Le G-buffer suit donc aussi la chaîne spéculaire (λ = 550 nm, lobe dominant) jusqu'au
point « vu ». Pour un tel pixel, on cherche dans ± `search_radius` pixels autour de la
reprojection de la surface le pixel précédent dont le point vu est le plus proche (même clé :
même matériau vu, même suite d'interfaces), à moins de `search_k` empreintes de pixel ; puis la
position sous-pixel (gradient local du point vu, moindres carrés) et une lecture bilinéaire
validée. Point vu à l'infini (fond uniforme) : reprojection de la surface, avec la même clé.
Les pixels non spéculaires ne changent pas (mêmes bits).
"""
from __future__ import annotations

import time

import numpy as np
import slangpy as spy

from . import denoise as dn
from . import device as dev
from .camera import Camera
from .renderer import CURVES
from .spectral import XYZ_TO_SRGB_BALANCED

SPATIAL = (None, "atrous", "oidn")
NO_CAP = 1e30


def camera_params(cam: Camera, width: int, height: int) -> dict:
    pos, right, up, fwd = cam.basis(width, height)
    f3 = lambda v: spy.float3(*map(float, v))
    return {"pos": f3(pos), "right": f3(right), "up": f3(up), "fwd": f3(fwd)}


def _f3(v):
    return spy.float3(*map(float, v))


class TemporalFilter:
    def __init__(self, renderer, n_max: int = 32, spatial: str | None = "atrous", clamp: float = 0.0,
                 iterations: int = 5, settle_spp: int = 32, sigma_l: float = 4.0, sigma_n: float = 128.0,
                 sigma_p: float = 1.0, normal_cos: float = 0.9, plane_tol: float = 0.02, oidn_aux: bool = True,
                 through_glass: bool = True, search_radius: int = 4, search_k: float = 2.0):
        if spatial not in SPATIAL:
            raise ValueError(f"spatial : {SPATIAL}")
        self.r = renderer
        self.device = renderer.device
        self.n_max = n_max                  # images gardées en mouvement (None : aucun plafond)
        self.spatial = spatial
        self.clamp = float(clamp)           # k de l'écrêtage des pics (0 : coupé)
        self.iterations = int(iterations)
        self.settle_spp = int(settle_spp)
        self.sigma_l, self.sigma_n, self.sigma_p = float(sigma_l), float(sigma_n), float(sigma_p)
        self.normal_cos, self.plane_tol = float(normal_cos), float(plane_tol)
        self.oidn_aux = bool(oidn_aux)      # variante « oidn » : albédo et normale du G-buffer
        self.through_glass = bool(through_glass)
        self.search_radius, self.search_k = int(search_radius), float(search_k)
        if len(renderer.compiled.materials) >= 255:
            raise ValueError("clé du G-buffer : au plus 254 matériaux (shaders/temporal.slang)")
        self.exact_dn = None                # accumulation exacte débruitée (OIDN high), en XYZ
        self.oidn_ms = 0.0
        self.resize()

    # ------------------------------------------------------------------
    def _tex(self, label):
        usage = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
        return self.device.create_texture(format=spy.Format.rgba32_float, width=self.width, height=self.height,
                                          usage=usage, label=label)

    def resize(self):
        """(Ré)alloue les textures à la taille du Renderer ; l'historique est perdu."""
        self.width, self.height = self.r.width, self.r.height
        t = self._tex
        self.frame = t("tf_frame")
        self.gpos = [t("tf_gpos0"), t("tf_gpos1")]
        self.gnrm = [t("tf_gnrm0"), t("tf_gnrm1")]
        self.galb = t("tf_galb")
        self.vpos = [t("tf_vpos0"), t("tf_vpos1")]    # point vu (étape 2)
        self.vnrm = [t("tf_vnrm0"), t("tf_vnrm1")]
        self.hist = [t("tf_hist0"), t("tf_hist1")]
        self.mom = [t("tf_mom0"), t("tf_mom1")]
        self.col = t("tf_col")                        # sortie temporelle (XYZ moyen, variance)
        self.pp = [t("tf_pp0"), t("tf_pp1")]          # va-et-vient du filtre spatial
        self.filtered = self.col
        self.exact_tex = t("tf_exact_dn")
        self.exact_dn = None
        self.cur = 0
        self.prev_basis = None
        self.has_history = False
        self.was_still = False
        self.still_frames = 0

    def reset_history(self):
        """Oublie l'historique (changement de réglage qui modifie l'image)."""
        self.has_history = False
        self.was_still = False
        self.exact_dn = None

    @property
    def material_rgb(self):
        r = self.r
        if r._material_rgb is None:
            from .renderer import _buffer
            r._material_rgb = _buffer(self.device, dn.material_rgb(r.compiled, r.m_work), "material_rgb")
        return r._material_rgb

    def _kernel(self, entry):
        c = self.r.compiled
        return dev.kernel(self.device, entry, file="temporal.slang", has_spheres=len(c.spheres) > 0)

    # ------------------------------------------------------------------
    def step(self, enc: spy.CommandEncoder, camera: Camera, spp: int, moving: bool, timer=None) -> spy.CommandEncoder:
        """Rend une image de `spp` échantillons et met à jour l'historique. `enc` doit être un
        encodeur propre à l'appelant (la variante « oidn » le soumet pour lancer OIDN) ;
        renvoie l'encodeur à utiliser ensuite (le même, ou un nouveau). `timer` : GpuTimer
        (marques « rendu », « gbuffer », « temporel », « spatial »)."""
        mark = (lambda e, name: timer.mark(e, name)) if timer is not None else (lambda e, name: None)
        r = self.r
        w, h = self.width, self.height
        r.camera = camera
        basis = tuple(map(tuple, camera.basis(w, h)))
        same = self.prev_basis is not None and basis == self.prev_basis
        still = not moving
        if still and not self.was_still:
            r.reset(enc, seed=r.seed + 1)       # accumulation exacte : échantillons d'après l'arrêt
            self.exact_dn = None
        self.was_still = still
        self.still_frames = self.still_frames + 1 if still else 0

        enc.clear_texture_float(self.frame, clear_value=spy.float4(0.0))
        r.render(spp, enc, chunk=spp, target=self.frame)
        mark(enc, "rendu")
        c, p = self.cur, 1 - self.cur
        cam = camera_params(camera, w, h)
        size = spy.uint2(w, h)
        bg = dn.background_rgb(r.compiled, r.m_work)
        self._kernel("gbuffer").dispatch(
            thread_count=[w, h, 1], command_encoder=enc, size=size, cam=cam, scene=r.scene_data,
            background_rgb=_f3(bg), material_rgb=self.material_rgb, through_glass=int(self.through_glass),
            gpos=self.gpos[c], gnrm=self.gnrm[c], galb=self.galb, vpos=self.vpos[c], vnrm=self.vnrm[c])
        mark(enc, "gbuffer")
        cap_frames = NO_CAP if (still or self.n_max is None) else float(max(self.n_max - 1, 0))
        tp = {"size": size,
              "prev": camera_params(camera, w, h) if self.prev_basis is None else self._prev_cam,
              "same_camera": int(same), "has_history": int(self.has_history),
              "cap": NO_CAP if cap_frames >= NO_CAP else cap_frames * spp, "frame_cap": cap_frames,
              "still": int(still), "clamp_k": self.clamp if moving else 0.0,
              "normal_cos": self.normal_cos, "plane_tol": self.plane_tol,
              "search_radius": self.search_radius, "search_k": self.search_k,
              "footprint": self._footprint(camera)}
        self._kernel("temporal").dispatch(
            thread_count=[w, h, 1], command_encoder=enc, p=tp, frame=self.frame,
            gpos=self.gpos[c], gnrm=self.gnrm[c], gpos_prev=self.gpos[p], gnrm_prev=self.gnrm[p],
            hist_prev=self.hist[p], mom_prev=self.mom[p], vpos=self.vpos[c], vnrm=self.vnrm[c],
            vpos_prev=self.vpos[p], vnrm_prev=self.vnrm[p], hist=self.hist[c], mom=self.mom[c],
            col=self.col, accum=r.accum)
        mark(enc, "temporel")
        self.filtered = self.col
        if self.spatial == "atrous":
            self._atrous(enc, camera)
        elif self.spatial == "oidn":
            enc = self._oidn(enc, "fast", self.col, self.pp[0])
            self.filtered = self.pp[0]
        if self.spatial is not None:
            mark(enc, "spatial")
        self.prev_basis = basis
        self._prev_cam = cam
        self.has_history = True
        self.cur = p
        return enc

    def _footprint(self, camera):
        """Empreinte d'un pixel à la distance 1 (2 tan(fov/2) / hauteur)."""
        return float(2.0 * np.tan(np.radians(camera.fov_y_deg) / 2) / self.height)

    def _atrous(self, enc, camera):
        w, h = self.width, self.height
        fp = self._footprint(camera)
        k = self._kernel("atrous")
        c = self.cur            # step() n'a pas encore échangé : G-buffer courant = self.cur
        src = self.col
        for i in range(self.iterations):
            dst = self.pp[i % 2]
            ap = {"size": spy.uint2(w, h), "step": 1 << i, "sigma_l": self.sigma_l, "sigma_n": self.sigma_n,
                  "sigma_p": self.sigma_p, "footprint": float(fp)}
            k.dispatch(thread_count=[w, h, 1], command_encoder=enc, p=ap, col_in=src,
                       gnrm=self.gnrm[c], vpos=self.vpos[c], vnrm=self.vnrm[c], col_out=dst)
            src = dst
        self.filtered = src

    def _oidn(self, enc, quality, src, dst):
        """Historique (src) → OIDN → dst (XYZ). Soumet `enc`, attend le GPU, renvoie un nouvel
        encodeur (OIDN ne lit les tampons qu'une fois le GPU au repos)."""
        r = self.r
        w, h = self.width, self.height
        d = r._get_denoiser()
        m = r.m_work
        self._kernel("to_oidn").dispatch(
            thread_count=[w, h, 1], command_encoder=enc, size=spy.uint2(w, h), m0=_f3(m[0]), m1=_f3(m[1]),
            m2=_f3(m[2]), col=src, gnrm=self.gnrm[self.cur], galb=self.galb,
            color=d.buffers["color"], albedo=d.buffers["albedo"], normal=d.buffers["normal"])
        self.device.submit_command_buffer(enc.finish())
        t0 = time.perf_counter()
        self.device.wait()
        d.run(quality, self.oidn_aux)
        self.oidn_ms = (time.perf_counter() - t0) * 1e3
        enc = self.device.create_command_encoder()
        self._to_tex(enc, d.buffers["output"], dst)
        r._denoised_at = -1                     # tampons d'OIDN réutilisés
        return enc

    def _to_tex(self, enc, buf, dst):
        mi = np.linalg.inv(self.r.m_work)
        self._kernel("oidn_to_tex").dispatch(
            thread_count=[self.width, self.height, 1], command_encoder=enc, size=spy.uint2(self.width, self.height),
            m0=_f3(mi[0]), m1=_f3(mi[1]), m2=_f3(mi[2]), rgb=buf, out_xyz=dst)

    # ------------------------------------------------------------------
    def denoise_exact(self, enc: spy.CommandEncoder, quality: str = "high") -> spy.CommandEncoder:
        """OIDN sur l'accumulation exacte (demande Renderer.denoise ≠ None : AOV accumulés).
        Soumet `enc` ; renvoie un nouvel encodeur."""
        r = self.r
        self.device.submit_command_buffer(enc.finish())
        ms = r.denoise_now(quality)
        self.oidn_ms = ms["total"]
        enc = self.device.create_command_encoder()
        self._to_tex(enc, r.denoiser.buffers["output"], self.exact_tex)
        self.exact_dn = r.sample_count
        return enc

    def exact_weight(self) -> float:
        """Part de l'accumulation exacte dans l'image affichée (0 en mouvement)."""
        if not self.was_still:
            return 0.0
        n, m = self.r.sample_count, self.settle_spp
        return float(np.clip((n - m) / (3.0 * m), 0.0, 1.0))

    def compose(self, enc: spy.CommandEncoder, view: str = "auto"):
        """Image affichée dans renderer.output. view : "auto" (filtrée, puis fondu vers
        l'exacte à l'arrêt), "historique" (sans filtre spatial), "filtré", "exact"."""
        r = self.r
        t = {"auto": self.exact_weight(), "historique": 0.0, "filtré": 0.0, "exact": 1.0}[view]
        src = self.col if view == "historique" else self.filtered
        exact = self.exact_tex if self.exact_dn is not None else r.accum
        m = XYZ_TO_SRGB_BALANCED
        self._kernel("compose").dispatch(
            thread_count=[self.width, self.height, 1], command_encoder=enc, size=spy.uint2(self.width, self.height),
            t=float(t), m0=_f3(m[0]), m1=_f3(m[1]), m2=_f3(m[2]), exposure=float(r.exposure),
            curve=CURVES.index(r.curve), filtered=src, exact=exact, output=r.output)

    # --- lecture (tests, mesures) -------------------------------------
    def read(self, name: str) -> np.ndarray:
        """Texture (H, W, 4) float64 : "hist", "mom", "gpos", "gnrm", "vpos", "vnrm" (de la
        dernière image), "filtered", "col", "frame", "galb"."""
        last = 1 - self.cur
        tex = {"hist": self.hist[last], "mom": self.mom[last], "gpos": self.gpos[last], "gnrm": self.gnrm[last],
               "vpos": self.vpos[last], "vnrm": self.vnrm[last],
               "filtered": self.filtered, "col": self.col, "frame": self.frame, "galb": self.galb}[name]
        return tex.to_numpy().astype(np.float64)

    def filtered_xyz(self) -> np.ndarray:
        return self.read("filtered")[..., :3]

    def history_xyz(self) -> np.ndarray:
        h = self.read("hist")
        return h[..., :3] / np.maximum(h[..., 3:4], 1e-30)
