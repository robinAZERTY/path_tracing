"""Visualiseur temps réel (fenêtre SlangPy : l'image reste sur le GPU), porté de la phase 0.

    python -m pathtracer.viewer [--scene cornell|vitrine|polarisation|lithophanie]
                                [--width 1280 --height 720] [--polarized] [--denoise]
                                [--leds 50 --layout dos|pourtour --colors blanc|arc-en-ciel
                                 --step 1 --light leds|tube]      (lithophanie seulement)
                                [--path]   trajectoire scriptée (tools/camera_path.py), en boucle

Clavier (positions AZERTY ; la fenêtre reçoit des codes de touches PHYSIQUES) :
  Z/S avancer/reculer, Q/D gauche/droite, A/E descendre/monter, Maj : vitesse ×4,
  flèches ou clic gauche glissé : orienter, molette : vitesse, R : vue initiale,
  Espace : pause, P : capture PNG dans renders/.
Pendant le déplacement l'image est bruitée ; à l'arrêt, les échantillons s'accumulent.
Réglages : mode polarisé (Stokes-Mueller) et filtre polarisant de la caméra (aucun,
linéaire d'angle réglable — compté depuis l'horizontale de l'image, vers le haut —,
circulaire droit ou gauche ; un filtre active le mode polarisé). Tout changement remet
l'accumulation à zéro. Les scènes à milieu diffusant (lithophanie) ont un curseur du
nombre maximal de diffusions par chemin (puissance de 2), compté à part des rebonds.
Débruiteur (OIDN, phase 3) : qualité « fast » à chaque image pendant le déplacement ;
« high » à l'arrêt, relancé quand l'accumulation a progressé de moitié (au moins 16 spp) —
entre deux, l'image débruitée précédente reste affichée. Affichage : débruité, brut, albédo
ou normale (AOV). Le temps du débruiteur (attente du GPU comprise) est affiché.

Régime temporel (itération 3, pathtracer/temporal.py ; activé par défaut, case « temporel ») :
en mouvement, l'historique est reprojeté d'une image à l'autre (au plus N images) puis filtré
(à trous, OIDN fast sur l'historique, ou rien) ; à l'arrêt, l'accumulation exacte repart de
zéro et l'affichage passe en fondu de l'image filtrée à l'image exacte (débruitée en « high »
si la case du débruiteur est cochée). Un réglage qui change l'image efface l'historique ;
un déplacement de la caméra ne l'efface pas. Case « à travers le verre » (étape 2) :
l'historique des pixels vus dans un verre ou un miroir suit le point vu (recherche dans
± R pixels) au lieu de la surface du verre.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import slangpy as spy
from slangpy import ui

from . import device as dev
from . import polarization as P
from .camera import Camera
from .materials import FLAG_MEDIUM, THIN_SHEET
from .renderer import CURVES, Renderer
from .scenes import SCENES, VIEW_DEFAULTS
from .temporal import TemporalFilter
from .timing import GpuTimer

ROOT = Path(__file__).resolve().parents[1]
K = spy.KeyCode
# Codes physiques (disposition US) → touches AZERTY de l'ancien visualiseur
FILTERS = ("aucun", "linéaire", "circulaire droit", "circulaire gauche")
VIEWS = ("débruité", "brut", "albédo", "normale")
VIEW_SOURCES = ("denoised", "raw", "albedo", "normal")
SPATIAL = ("aucun", "à trous", "OIDN fast")
SPATIAL_KEYS = (None, "atrous", "oidn")
T_VIEWS = ("auto", "historique", "filtré", "exact")
MOVE = {K.w: (0, 0, 1), K.s: (0, 0, -1), K.a: (-1, 0, 0), K.d: (1, 0, 0), K.q: (0, -1, 0), K.e: (0, 1, 0)}


class FlyCamera:
    """Caméra vol libre : lacet autour de y, tangage ; mêmes conventions que Camera."""

    def __init__(self, cam: Camera):
        self.initial = cam
        self.reset()

    def reset(self):
        c = self.initial
        self.pos = np.asarray(c.position, dtype=float)
        f = np.asarray(c.look_at, dtype=float) - self.pos
        f /= np.linalg.norm(f)
        self.yaw = math.atan2(f[0], f[2])
        self.pitch = math.asin(np.clip(f[1], -1, 1))
        self.fov = c.fov_y_deg

    def forward(self):
        cp = math.cos(self.pitch)
        return np.array([math.sin(self.yaw) * cp, math.sin(self.pitch), math.cos(self.yaw) * cp])

    def camera(self) -> Camera:
        return Camera(tuple(self.pos), tuple(self.pos + self.forward()), self.fov)

    def move(self, local, dist):
        f = self.forward()
        right = np.cross(f, (0.0, 1.0, 0.0))
        right /= np.linalg.norm(right)
        self.pos = self.pos + dist * (local[0] * right + local[1] * np.array([0.0, 1.0, 0.0]) + local[2] * f)

    def rotate(self, dyaw, dpitch):
        self.yaw -= dyaw                     # glisser vers la droite tourne la vue vers la droite
        self.pitch = float(np.clip(self.pitch + dpitch, -1.5, 1.5))


class Viewer(spy.AppWindow):
    def __init__(self, app: spy.App, scene_name: str, width: int, height: int, frames: int = 0,
                 polarized: bool = False, denoise: bool = False, scene_kw: dict | None = None,
                 path: bool = False, temporal: bool = True):
        super().__init__(app, width=width, height=height, title=f"pathtracer — {scene_name}", resizable=True)
        self.app = app
        self.max_frames = frames          # > 0 : fermeture automatique (essais sans interaction)
        self.frame_index = 0
        scene, cam = SCENES[scene_name](**(scene_kw or {}))
        defaults = VIEW_DEFAULTS.get(scene_name, {})
        self.fly = FlyCamera(cam)
        self.path = None
        if path:                          # trajectoire scriptée : une caméra par image, en boucle
            import sys
            sys.path.insert(0, str(ROOT / "tools"))
            from camera_path import lateral_pan
            self.path = lateral_pan(cam, n=120)
        self.r = Renderer(scene, self.fly.camera(), width, height, device=self.device, polarized=polarized,
                          light_sampler=defaults.get("light_sampler", "cdf"),
                          sheet_cross_max=defaults.get("sheet_cross_max", 8), curve=defaults.get("curve", "clip"))
        self.keys: set = set()
        self.drag = None
        # vitesse ∝ distance caméra → cible (les scènes vont du mètre au millimètre)
        self.speed = 0.25 * float(np.linalg.norm(np.subtract(cam.look_at, cam.position)))
        self.paused = False
        self.dirty = True
        self.last = time.perf_counter()
        self.frame_ms = 0.0
        self.capture = False
        self.moving = True
        self.high_at = 0                  # spp de la dernière passe « high » (0 : aucune)
        self.dn_ms = 0.0
        self.dn_info = ""
        self.settings_dirty = True        # réglage changé : l'historique temporel est effacé
        self.tf = TemporalFilter(self.r)

        w = ui.Window(self.screen, "Réglages", size=spy.float2(360, 400))
        self.stats = ui.Text(w, "")
        ui.Text(w, f"{scene.triangle_count / 1e6:.2f} M triangles, {len(self.r.compiled.spheres)} sphères, "
                   f"{self.r.compiled.n_lights} sources, {self.device.info.api_name}")
        self.spp = ui.SliderInt(w, "spp / image", value=4, min=1, max=64)
        self.depth = ui.SliderInt(w, "rebonds max", value=defaults.get("max_depth", 8), min=1, max=64,
                                  callback=lambda v: self._set_dirty())
        has_media = bool((self.r.compiled.materials["flags"] & FLAG_MEDIUM).any())
        self.vol = ui.SliderInt(w, "diffusions max (2^k)", value=16, min=0, max=16,
                                callback=lambda v: self._set_dirty()) if has_media else None
        self.nee = ui.CheckBox(w, "NEE + MIS", value=True, callback=lambda v: self._set_dirty())
        # itération 3, étape 3 : rayons d'ombre à travers les bulles (non polarisé)
        if bool((self.r.compiled.materials["kind"] == THIN_SHEET).any()):
            self.sheet = ui.CheckBox(w, "ombres à travers les bulles", value=True, callback=self._on_sheet)
        self.exposure = ui.SliderFloat(w, "exposition", value=defaults.get("exposure", 1.0), min=0.05, max=8.0)
        self.curve = ui.ComboBox(w, "courbe d'affichage", value=CURVES.index(self.r.curve), items=list(CURVES),
                                 callback=lambda v: setattr(self.r, "curve", CURVES[v]))
        self.pol = ui.CheckBox(w, "polarisé (Stokes)", value=polarized, callback=self._on_polarized)
        self.filt = ui.ComboBox(w, "filtre", value=0, items=list(FILTERS), callback=lambda v: self._apply_filter())
        self.angle = ui.SliderFloat(w, "angle du filtre (°)", value=0.0, min=0.0, max=180.0, format="%.1f",
                                    callback=lambda v: self._apply_filter())
        self.dn = ui.CheckBox(w, "débruiteur (OIDN)", value=denoise, callback=self._on_denoise)
        self.view = ui.ComboBox(w, "affichage", value=0, items=list(VIEWS))
        # outils de la phase 4 (étape 4) : un interrupteur chacun, temps GPU de chaque passe
        ui.Text(w, "outils (phase 4)")
        self.tool_lam = ui.CheckBox(w, "λ selon les sources", value=False, callback=self._on_tools)
        self.tool_tree = ui.CheckBox(w, "arbre de sources", value=self.r.light_sampler == "tree",
                                     callback=self._on_tools)
        ui.Text(w, "régime temporel (itération 3)")
        self.temporal = ui.CheckBox(w, "temporel", value=temporal, callback=lambda v: self._set_dirty())
        self.n_max = ui.SliderInt(w, "images gardées (N max)", value=32, min=1, max=128)
        self.spatial = ui.ComboBox(w, "filtre spatial", value=1, items=list(SPATIAL))
        self.clamp = ui.SliderFloat(w, "écrêtage k (0 : coupé)", value=0.0, min=0.0, max=16.0, format="%.1f")
        self.through_glass = ui.CheckBox(w, "à travers le verre", value=True)
        self.search_radius = ui.SliderInt(w, "rayon de recherche R (px)", value=4, min=1, max=8)
        self.t_view = ui.ComboBox(w, "affichage (temporel)", value=0, items=list(T_VIEWS))
        self.timer = GpuTimer(self.device)
        self._apply_filter()
        self._on_denoise(denoise)

    def _on_sheet(self, on: bool):
        self.r.sheet_shadows = bool(on)
        self._set_dirty()

    def _on_denoise(self, on: bool):
        self.device.wait()
        self.r.denoise = "high" if on else None      # activer remet l'accumulation à zéro
        self.view.enabled = on
        self.high_at = 0
        self.dirty = True
        self.settings_dirty = True

    def _set_dirty(self):
        self.dirty = True
        self.settings_dirty = True

    def _on_tools(self, _=None):
        """Réglages des outils de la phase 4 d'après les cases ; remet l'accumulation à zéro."""
        self.r.lam_sampling = "sources" if self.tool_lam.value else "uniform"
        self.r.light_sampler = "tree" if self.tool_tree.value else "cdf"
        self.dirty = True
        self.settings_dirty = True

    def _on_polarized(self, on: bool):
        if not on:
            self.filt.value = 0                        # sans le mode polarisé, pas de filtre
        self._apply_filter()

    def _apply_filter(self):
        """Mode et analyseur du Renderer d'après les réglages ; remet l'accumulation à zéro."""
        f = self.filt.value
        if f != 0:
            self.pol.value = True                      # un filtre demande le mode polarisé
        r = self.r
        if self.pol.value:
            r.polarized = True
            r.analyzer = (P.NO_FILTER, P.linear(self.angle.value), P.circular(1), P.circular(-1))[f]
        else:
            r.analyzer = None
            r.polarized = False
        self.angle.enabled = f == 1
        self.dirty = True
        self.settings_dirty = True

    # --- événements -------------------------------------------------------
    def on_keyboard_event(self, ev: spy.KeyboardEvent):
        if ev.type == spy.KeyboardEventType.key_press:
            self.keys.add(ev.key)
            if ev.key == K.r:
                self.fly.reset()
                self.dirty = True
            elif ev.key == K.space:
                self.paused = not self.paused
            elif ev.key == K.p:
                self.capture = True
        elif ev.type == spy.KeyboardEventType.key_release:
            self.keys.discard(ev.key)

    def on_mouse_event(self, ev: spy.MouseEvent):
        if ev.type == spy.MouseEventType.button_down and ev.button == spy.MouseButton.left:
            self.drag = (ev.pos.x, ev.pos.y)
        elif ev.type == spy.MouseEventType.button_up and ev.button == spy.MouseButton.left:
            self.drag = None
        elif ev.type == spy.MouseEventType.move and self.drag is not None:
            dx, dy = ev.pos.x - self.drag[0], ev.pos.y - self.drag[1]
            self.drag = (ev.pos.x, ev.pos.y)
            self.fly.rotate(dx * 0.003, -dy * 0.003)
            self.dirty = True
        elif ev.type == spy.MouseEventType.scroll:
            self.speed *= 1.2 ** ev.scroll.y

    def on_resize(self, width: int, height: int):
        if width > 0 and height > 0:
            self.device.wait()
            self.r.resize(width, height)
            self.tf.resize()
            self.dirty = True
            self.settings_dirty = True

    # --- image ------------------------------------------------------------
    def _update_camera(self, dt: float):
        boost = 4.0 if (K.left_shift in self.keys or K.right_shift in self.keys) else 1.0
        step = self.speed * boost * dt
        for key, local in MOVE.items():
            if key in self.keys:
                self.fly.move(local, step)
                self.dirty = True
        rot = 1.5 * dt
        for key, (dyaw, dpitch) in {K.left: (-rot, 0), K.right: (rot, 0), K.up: (0, rot), K.down: (0, -rot)}.items():
            if key in self.keys:
                self.fly.rotate(dyaw, dpitch)
                self.dirty = True

    def render(self, ctx: spy.AppWindow.RenderContext):
        now = time.perf_counter()
        dt = min(now - self.last, 0.1)
        self.last = now
        self.frame_ms = 0.9 * self.frame_ms + 0.1 * dt * 1e3
        self._update_camera(dt)
        if self.path is not None and not self.paused:
            self.dirty = True                 # régime « en mouvement » à chaque image
        r = self.r
        r.max_depth = self.depth.value
        r.use_nee = self.nee.value
        if self.vol is not None:
            r.max_volume_events = 1 << self.vol.value
        if self.temporal.value:
            self._render_temporal(ctx)
        else:
            self._render_classic(ctx)
        self._after_frame()

    def _render_temporal(self, ctx: spy.AppWindow.RenderContext):
        """Régime temporel : reprojection en mouvement, accumulation exacte à l'arrêt."""
        r, tf = self.r, self.tf
        if self.settings_dirty:
            tf.reset_history()
            self.settings_dirty = False
            self.high_at = 0
        moving = self.dirty
        self.moving = moving
        self.dirty = False
        tf.n_max = self.n_max.value
        tf.spatial = SPATIAL_KEYS[self.spatial.value]
        tf.clamp = self.clamp.value
        tf.through_glass = self.through_glass.value          # sans remise à zéro : clés différentes,
        tf.search_radius = self.search_radius.value          # l'historique du verre repart seul
        cam = self.fly.camera() if self.path is None else self.path[self.frame_index % len(self.path)]
        enc = self.device.create_command_encoder()
        self.timer.begin_frame()
        self.timer.mark(enc, "début")
        if not self.paused:
            enc = tf.step(enc, cam, self.spp.value, moving, timer=self.timer)
        self.timer.end_frame()
        r.exposure = self.exposure.value
        info = ""
        if r.denoise is not None and not moving and not self.paused and r.sample_count > 0 and \
                (self.high_at == 0 or r.sample_count >= max(self.high_at + 16, 1.5 * self.high_at)):
            enc = tf.denoise_exact(enc, "high")
            self.high_at = r.sample_count
            self.dn_ms = tf.oidn_ms
            self.dn_info = f"high à {r.sample_count} spp (exact)"
        elif tf.spatial == "oidn":
            self.dn_ms = tf.oidn_ms
            self.dn_info = "fast sur l'historique"
        tf.compose(enc, T_VIEWS[self.t_view.value])
        self.device.submit_command_buffer(enc.finish())
        ctx.command_encoder.blit(ctx.surface_texture, r.output)
        info = (f"temporel : {'mouvement' if moving else 'arrêt'}, exact {r.sample_count if tf.was_still else 0} spp, "
                f"part de l'exact {tf.exact_weight():.2f}")
        self._stats(info, r.denoise is not None or tf.spatial == "oidn")

    def _render_classic(self, ctx: spy.AppWindow.RenderContext):
        """Régime des phases 1 à 4 : accumulation remise à zéro à chaque changement."""
        r = self.r
        if self.settings_dirty:
            self.settings_dirty = False
        denoising = r.denoise is not None
        # Débruiteur : rendu soumis à part (OIDN ne lit les tampons qu'une fois le GPU au repos)
        enc = self.device.create_command_encoder() if denoising else ctx.command_encoder
        self.moving = self.dirty
        if self.dirty:
            r.camera = self.fly.camera() if self.path is None else self.path[self.frame_index % len(self.path)]
            r.reset(enc, seed=r.seed + 1)            # nouvelle graine à chaque remise à zéro
            self.dirty = False
            self.high_at = 0
        self.timer.begin_frame()
        self.timer.mark(enc, "début")
        if not self.paused:
            r.render(self.spp.value, enc, chunk=self.spp.value)
        self.timer.mark(enc, "rendu")
        self.timer.end_frame()
        r.exposure = self.exposure.value
        if denoising:
            self.device.submit_command_buffer(enc.finish())
            enc = ctx.command_encoder
            if self.moving:
                ms = r.denoise_now("fast")
                self.dn_info = f"fast à {r.sample_count} spp"
            elif self.high_at == 0 or r.sample_count >= max(self.high_at + 16, 1.5 * self.high_at):
                ms = r.denoise_now("high")
                self.high_at = r.sample_count
                self.dn_info = f"high à {r.sample_count} spp"
            else:
                ms = None
            if ms is not None:
                self.dn_ms = ms["total"]
            r.tonemap(enc, source=VIEW_SOURCES[self.view.value])
        else:
            r.tonemap(enc)
        enc.blit(ctx.surface_texture, r.output)
        self._stats(f"accumulé : {r.sample_count} spp", denoising)

    def _stats(self, line: str, denoising: bool):
        r = self.r
        mode = "polarisé" if r.polarized else "non polarisé"
        if r.polarized and self.filt.value:
            mode += f", filtre {FILTERS[self.filt.value]}" + (f" {self.angle.value:.1f}°" if self.filt.value == 1 else "")
        self.stats.text = (f"{r.width}x{r.height}  {self.frame_ms:5.1f} ms/image ({1e3 / max(self.frame_ms, 1e-3):4.0f} i/s)\n"
                           + line + ("  [pause]" if self.paused else "") + f"\n{mode}"
                           + f"\nGPU (ms) : {self.timer.text()}"
                           + ("\nλ selon les sources" if r.lam_sampling == "sources" else "")
                           + ("\narbre de sources" if r.light_sampler == "tree" else "")
                           + (f"\ndébruiteur : {self.dn_ms:5.1f} ms ({self.dn_info})" if denoising else ""))

    def _after_frame(self):
        r = self.r
        if self.capture:
            self.capture = False
            path = ROOT / "renders" / f"capture_{time.strftime('%Y%m%d_%H%M%S')}.png"
            if self.temporal.value:                    # image affichée (composée), telle quelle
                self.device.wait()
                rgb = r.output.to_numpy()[..., :3]
                path.parent.mkdir(parents=True, exist_ok=True)
                spy.Bitmap(np.ascontiguousarray(np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8))).write(str(path))
            else:
                r.save_png(path)
            print("capture :", path, flush=True)
        self.frame_index += 1
        if self.max_frames:
            if self.frame_index == self.max_frames // 8:  # essai : débruiteur basculé
                self.dn.value = not self.dn.value
                self._on_denoise(self.dn.value)
            if self.frame_index == 3 * self.max_frames // 16:     # essai : outils 1 et 2 basculés
                self.tool_lam.value = True
                self.tool_tree.value = not self.tool_tree.value
                self._on_tools()
            if self.frame_index == self.max_frames // 4:  # essai : filtre linéaire à 30°
                self.filt.value, self.angle.value = 1, 30.0
                self._apply_filter()
            if self.frame_index == self.max_frames // 2:
                self.keys.add(K.w)                      # essai : déplacement simulé (remise à zéro)
            if self.frame_index == self.max_frames // 2 + 5:
                self.keys.discard(K.w)
            if self.frame_index >= self.max_frames:
                print(f"{self.frame_index} images, {self.frame_ms:.2f} ms/image, accumulé {r.sample_count} spp, "
                      f"polarisé {r.polarized}, analyseur {r.analyzer}, débruiteur {r.denoise} "
                      f"({self.dn_ms:.2f} ms, {self.dn_info}), λ {r.lam_sampling}, sources {r.light_sampler}, "
                      f"temporel {self.temporal.value} (filtre {SPATIAL[self.spatial.value]}), GPU (ms) : {self.timer.text()}",
                      flush=True)
                self.app.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=sorted(SCENES), default="vitrine")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--frames", type=int, default=0, help="fermer après N images (essai)")
    ap.add_argument("--polarized", action="store_true", help="démarrer en mode polarisé")
    ap.add_argument("--denoise", action="store_true", help="démarrer avec le débruiteur")
    ap.add_argument("--path", action="store_true", help="trajectoire scriptée (tools/camera_path.py)")
    ap.add_argument("--no-temporal", action="store_true", help="régime des phases 1 à 4 (sans historique)")
    g = ap.add_argument_group("lithophanie")
    g.add_argument("--leds", type=int, default=50, help="nombre de LED du bandeau")
    g.add_argument("--layout", choices=("dos", "pourtour"), default="dos")
    g.add_argument("--colors", choices=("blanc", "arc-en-ciel"), default="blanc")
    g.add_argument("--light", choices=("leds", "tube"), default="leds")
    g.add_argument("--step", type=int, default=1, help="sous-échantillonnage de la carte de hauteur")
    a = ap.parse_args()
    kw = (dict(n_leds=a.leds, layout=a.layout, colors=a.colors, light=a.light, step=a.step)
          if a.scene == "lithophanie" else {})
    app = spy.App(device=dev.get_device())
    Viewer(app, a.scene, a.width, a.height, a.frames, a.polarized, a.denoise, kw, a.path, not a.no_temporal)
    app.run()


if __name__ == "__main__":
    main()
