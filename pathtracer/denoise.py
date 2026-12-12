"""Débruitage par OIDN (phase 3) : espace RVB de travail, albédos des matériaux pour les
AOV, tampons partagés entre SlangPy (D3D12 / Vulkan) et OIDN (CUDA), filtres « RT ».

Chaîne (Renderer, `denoise` ≠ None) :
  render_aov  → accumulation XYZ (la même que le rendu brut) + sommes d'albédo et de normale
  resolve     → moyennes par pixel : couleur RVB linéaire HDR (avant exposition et tonemap),
                albédo, normale, dans des tampons linéaires partagés
  OIDN (RT)   → sortie RVB linéaire débruitée, dans un tampon partagé
  remodulate  → seulement si la couleur a été démodulée par l'albédo
  tonemap_rgb → affichage (exposition, écrêtage, sRGB)
Le débruiteur est un outil d'affichage : `Renderer.xyz()` rend toujours l'image brute.
"""
from __future__ import annotations

import time

import numpy as np
import slangpy as spy

from . import oidn
from .materials import LIGHT
from .spectral import XYZ_TO_SRGB_BALANCED, XYZ_WHITE_E, spectrum_to_xyz

QUALITIES = ("fast", "balanced", "high")

# Primaires et blanc (chromaticités xy) : IEC 61966-2-1 (sRGB) et ITU-R BT.2020
PRIMARIES = {"srgb": ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)),
             "rec2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046))}
D65 = (0.3127, 0.3290)


def rgb_to_xyz_matrix(primaries, white) -> np.ndarray:
    """Matrice RVB linéaire → XYZ d'après les chromaticités (blanc RVB (1,1,1) → blanc, Y = 1)."""
    xyz = lambda c: np.array([c[0] / c[1], 1.0, (1 - c[0] - c[1]) / c[1]])
    P = np.stack([xyz(c) for c in primaries], axis=1)
    return P * np.linalg.solve(P, xyz(white))[None, :]


def working_matrix(space: str) -> np.ndarray:
    """XYZ → RVB linéaire de travail, balancé sur l'illuminant E (spectre plat → (1, 1, 1),
    comme l'affichage : spectral.XYZ_TO_SRGB_BALANCED). « srgb » : exactement la matrice de
    l'affichage."""
    if space == "srgb":
        return XYZ_TO_SRGB_BALANCED.copy()
    if space not in PRIMARIES:
        raise ValueError(f"espace de travail : {', '.join(PRIMARIES)}")
    m = np.linalg.inv(rgb_to_xyz_matrix(PRIMARIES[space], D65))
    return m / (m @ XYZ_WHITE_E)[:, None]


def spectrum_rgb(values, M: np.ndarray) -> np.ndarray:
    """RVB (espace de M) d'un spectre sur LAMBDA_GRID, ou d'une constante (gris exact)."""
    if np.isscalar(values):
        return np.full(3, float(values))
    return M @ spectrum_to_xyz(values)


def _normalized(rgb: np.ndarray) -> np.ndarray:
    rgb = np.maximum(rgb, 0.0)
    m = rgb.max()
    return rgb / m if m > 0 else rgb


def material_rgb(compiled, M: np.ndarray) -> np.ndarray:
    """(Nm, 4) float32 : albédo RVB de chaque matériau pour les AOV (aov.slang), dans [0, 1] ;
    sources : couleur de l'émission normalisée (maximum 1)."""
    out = np.zeros((max(len(compiled.material_objects), 1), 4), np.float32)
    for i, m in enumerate(compiled.material_objects):
        rgb = spectrum_rgb(m.aov_albedo(), M)
        out[i, :3] = _normalized(rgb) if m.kind == LIGHT else np.clip(rgb, 0.0, 1.0)
    return out


def background_rgb(compiled, M: np.ndarray) -> np.ndarray:
    bg = getattr(compiled, "background_spectrum", None)
    return np.zeros(3) if bg is None else _normalized(spectrum_rgb(bg, M))


# ---------------------------------------------------------------------------
_oidn_devices: dict = {}


def oidn_device(device: spy.Device) -> oidn.Device:
    """Périphérique OIDN (CUDA) du même GPU que l'appareil SlangPy (LUID), un par appareil."""
    key = id(device)
    if key not in _oidn_devices:
        luid = bytes(device.info.luid)[:8] if hasattr(device.info, "luid") else None
        if luid is None:
            api = device.info.type
            luid = next((bytes(a.luid)[:8] for a in spy.Device.enumerate_adapters(api)
                         if a.name == device.info.adapter_name), None)
        _oidn_devices[key] = oidn.Device(luid=luid)
    return _oidn_devices[key]


class Denoiser:
    """Tampons (couleur, albédo, normale, sortie : float4 par pixel, ligne par ligne) et
    filtres RT. `path` : « shared » (OIDN lit et écrit les tampons SlangPy, sans copie) ou
    « copy » (repli : aller-retour par la mémoire centrale, pour mesure)."""

    NAMES = ("color", "albedo", "normal", "output")

    def __init__(self, device: spy.Device, width: int, height: int, path: str = "shared"):
        if path not in ("shared", "copy"):
            raise ValueError("path : 'shared' ou 'copy'")
        self.device, self.width, self.height, self.path = device, int(width), int(height), path
        self.od = oidn_device(device)
        n = self.width * self.height
        usage = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource
        if path == "shared":
            usage |= spy.BufferUsage.shared
        self.buffers = {k: device.create_buffer(element_count=n, struct_size=16, usage=usage, label=f"dn_{k}")
                        for k in self.NAMES}
        if path == "shared":
            kind = oidn.MEM_D3D12_RESOURCE if device.info.type == spy.DeviceType.d3d12 else oidn.MEM_OPAQUE_WIN32
            self.ob = {k: self.od.import_win32(b.shared_handle.value, b.size, kind) for k, b in self.buffers.items()}
        else:
            self.ob = {k: self.od.buffer(n * 16) for k in self.NAMES}
        self.filters: dict = {}
        self.last_ms = {"oidn": 0.0, "copy": 0.0}

    def filter(self, quality: str, aux: bool = True) -> oidn.Filter:
        if quality not in QUALITIES:
            raise ValueError(f"qualité : {', '.join(QUALITIES)}")
        key = (quality, aux)
        if key not in self.filters:
            f = self.od.filter("RT")
            for k in (self.NAMES if aux else ("color", "output")):
                f.image(k, self.ob[k], self.width, self.height, oidn.FORMAT_FLOAT3, pixel_stride=16)
            f.set("hdr", True)
            f.set("cleanAux", False)                     # AOV bruités (moyennes d'échantillons)
            f.set("quality", oidn.QUALITY[quality])
            f.commit()
            self.filters[key] = f
        return self.filters[key]

    def run(self, quality: str, aux: bool = True):
        """Débruite (les tampons d'entrée doivent être écrits et le GPU au repos)."""
        f = self.filter(quality, aux)
        t0 = time.perf_counter()
        if self.path == "copy":
            for k in ("color", "albedo", "normal"):
                self.ob[k].write(self.buffers[k].to_numpy().view(np.float32))
        t1 = time.perf_counter()
        f.execute()
        t2 = time.perf_counter()
        if self.path == "copy":
            out = self.ob["output"].read((self.width * self.height, 4))
            out[:, 3] = 0.0
            self.buffers["output"].copy_from_numpy(out)
            self.device.wait()
        t3 = time.perf_counter()
        self.last_ms = {"oidn": (t2 - t1) * 1e3, "copy": ((t1 - t0) + (t3 - t2)) * 1e3}

    def read(self, name: str) -> np.ndarray:
        """Contenu d'un tampon (H, W, 3), float32."""
        a = self.buffers[name].to_numpy().view(np.float32).reshape(self.height, self.width, 4)
        return a[..., :3].copy()
