"""Enveloppe ctypes de l'API C d'Intel Open Image Denoise 2.x (binaires officiels).

Il n'existe pas de liaisons Python officielles ; `pyoidn` (non officielle) ne passe par CUDA
qu'avec des tenseurs PyTorch et n'importe pas de mémoire D3D12. On enveloppe donc
directement `OpenImageDenoise.dll` (third_party/oidn-<version>/bin, installé par
tools/get_oidn.py, ou dossier donné par PATHTRACER_OIDN_DIR) — seulement ce qui sert ici :
périphériques, tampons (dont import d'une ressource D3D12 / Vulkan par poignée Win32),
filtre « RT ». Référence : include/OpenImageDenoise/oidn.h de la même archive.
"""
from __future__ import annotations

import ctypes as C
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "third_party" / "oidn-2.5.1" / "bin"

# oidn.h : OIDNDeviceType, OIDNFormat, OIDNQuality, OIDNExternalMemoryTypeFlag
DEVICE_CPU, DEVICE_CUDA = 1, 3
FORMAT_FLOAT3, FORMAT_FLOAT4 = 3, 4
QUALITY = {"fast": 4, "balanced": 5, "high": 6}
MEM_OPAQUE_WIN32 = 1 << 2
MEM_D3D12_RESOURCE = 1 << 9
MEM_DEDICATED = 1 << 30
_ERRORS = {1: "erreur inconnue", 2: "argument invalide", 3: "opération interdite",
           4: "mémoire insuffisante", 5: "matériel non pris en charge", 6: "annulé"}


class OIDNError(RuntimeError):
    pass


_lib = None


def library_dir() -> Path:
    return Path(os.environ.get("PATHTRACER_OIDN_DIR", DEFAULT_DIR)).resolve()


def _load():
    global _lib
    if _lib is not None:
        return _lib
    d = library_dir()
    dll = d / "OpenImageDenoise.dll"
    if not dll.exists():
        raise OIDNError(f"OIDN introuvable ({dll}) : lancer `python tools/get_oidn.py` "
                        "ou définir PATHTRACER_OIDN_DIR")
    # Périphériques SYCL (Intel) et HIP (AMD) inutiles ici : sans eux, l'énumération passe
    # de 0,83 s à 0,15 s (mesuré, RTX 5060 + UHD Intel). Variables lues par OIDN.
    for var in ("OIDN_DEVICE_SYCL", "OIDN_DEVICE_HIP"):
        os.environ.setdefault(var, "0")
    os.add_dll_directory(str(d))                   # _core et _device_cuda sont chargés par OIDN
    lib = C.CDLL(str(dll))
    vp, sz, cs, i, b, f = C.c_void_p, C.c_size_t, C.c_char_p, C.c_int, C.c_bool, C.c_float
    sig = {
        "oidnGetNumPhysicalDevices": (i, []),
        "oidnGetPhysicalDeviceBool": (b, [i, cs]),
        "oidnGetPhysicalDeviceInt": (i, [i, cs]),
        "oidnGetPhysicalDeviceString": (cs, [i, cs]),
        "oidnGetPhysicalDeviceData": (vp, [i, cs, C.POINTER(sz)]),
        "oidnNewDevice": (vp, [i]),
        "oidnNewDeviceByID": (vp, [i]),
        "oidnNewDeviceByLUID": (vp, [vp]),
        "oidnSetDeviceInt": (None, [vp, cs, i]),
        "oidnGetDeviceInt": (i, [vp, cs]),
        "oidnCommitDevice": (None, [vp]),
        "oidnSyncDevice": (None, [vp]),
        "oidnReleaseDevice": (None, [vp]),
        "oidnGetDeviceError": (i, [vp, C.POINTER(cs)]),
        "oidnNewBuffer": (vp, [vp, sz]),
        "oidnNewSharedBufferFromWin32Handle": (vp, [vp, i, vp, vp, sz]),
        "oidnReadBuffer": (None, [vp, sz, sz, vp]),
        "oidnWriteBuffer": (None, [vp, sz, sz, vp]),
        "oidnReleaseBuffer": (None, [vp]),
        "oidnNewFilter": (vp, [vp, cs]),
        "oidnSetFilterImage": (None, [vp, cs, vp, i, sz, sz, sz, sz, sz]),
        "oidnUnsetFilterImage": (None, [vp, cs]),
        "oidnSetFilterBool": (None, [vp, cs, b]),
        "oidnSetFilterInt": (None, [vp, cs, i]),
        "oidnSetFilterFloat": (None, [vp, cs, f]),
        "oidnCommitFilter": (None, [vp]),
        "oidnExecuteFilter": (None, [vp]),
        "oidnReleaseFilter": (None, [vp]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    _lib = lib
    return lib


def available() -> bool:
    try:
        _load()
        return True
    except (OIDNError, OSError):
        return False


@dataclass
class PhysicalDevice:
    id: int
    type: int
    name: str
    luid: bytes | None

    @property
    def is_cuda(self) -> bool:
        return self.type == DEVICE_CUDA


def physical_devices() -> list[PhysicalDevice]:
    lib = _load()
    out = []
    for k in range(lib.oidnGetNumPhysicalDevices()):
        luid = None
        if lib.oidnGetPhysicalDeviceBool(k, b"luidSupported"):
            n = C.c_size_t(0)
            p = lib.oidnGetPhysicalDeviceData(k, b"luid", C.byref(n))
            luid = C.string_at(p, n.value) if p else None
        out.append(PhysicalDevice(k, lib.oidnGetPhysicalDeviceInt(k, b"type"),
                                  (lib.oidnGetPhysicalDeviceString(k, b"name") or b"").decode(), luid))
    return out


class Device:
    """Périphérique OIDN. `luid` (8 octets) : même GPU que l'appareil D3D12 / Vulkan (import de
    mémoire) ; sinon premier périphérique CUDA ; `cpu=True` : périphérique CPU (mesures)."""

    def __init__(self, luid: bytes | None = None, cpu: bool = False):
        self.lib = lib = _load()
        if cpu:
            h = lib.oidnNewDevice(DEVICE_CPU)
        elif luid is not None:
            h = lib.oidnNewDeviceByLUID(C.c_char_p(bytes(luid)))
        else:
            cuda = [p for p in physical_devices() if p.is_cuda]
            if not cuda:
                raise OIDNError("aucun périphérique CUDA vu par OIDN")
            h = lib.oidnNewDeviceByID(cuda[0].id)
        if not h:
            raise OIDNError("création du périphérique OIDN impossible")
        self.h = h
        lib.oidnCommitDevice(h)
        self.check("création du périphérique")
        self.type = lib.oidnGetDeviceInt(h, b"type")
        self.external_memory_types = lib.oidnGetDeviceInt(h, b"externalMemoryTypes")

    def check(self, what: str = ""):
        msg = C.c_char_p()
        err = self.lib.oidnGetDeviceError(self.h, C.byref(msg))
        if err:
            text = (msg.value or b"").decode(errors="replace")
            raise OIDNError(f"OIDN, {what} : {_ERRORS.get(err, err)} — {text}")

    def buffer(self, nbytes: int) -> "Buffer":
        return Buffer(self, self.lib.oidnNewBuffer(self.h, int(nbytes)), int(nbytes))

    def import_win32(self, handle: int, nbytes: int, kind: int = MEM_D3D12_RESOURCE) -> "Buffer":
        """Tampon OIDN sur une ressource GPU d'une autre API (poignée NT, non transférée)."""
        h = self.lib.oidnNewSharedBufferFromWin32Handle(self.h, int(kind), C.c_void_p(int(handle)), None, int(nbytes))
        self.check("import de mémoire externe")
        if not h:
            raise OIDNError("import de mémoire externe refusé")
        return Buffer(self, h, int(nbytes))

    def filter(self, kind: str = "RT") -> "Filter":
        return Filter(self, self.lib.oidnNewFilter(self.h, kind.encode()))

    def sync(self):
        self.lib.oidnSyncDevice(self.h)

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.oidnReleaseDevice(self.h)
            self.h = None


class Buffer:
    def __init__(self, device: Device, h, nbytes: int):
        if not h:
            device.check("création d'un tampon")
            raise OIDNError("création d'un tampon impossible")
        self.device, self.h, self.nbytes = device, h, nbytes

    def write(self, a: np.ndarray):
        a = np.ascontiguousarray(a, dtype=np.float32)
        assert a.nbytes <= self.nbytes
        self.device.lib.oidnWriteBuffer(self.h, 0, a.nbytes, a.ctypes.data)

    def read(self, shape) -> np.ndarray:
        out = np.empty(shape, np.float32)
        self.device.lib.oidnReadBuffer(self.h, 0, out.nbytes, out.ctypes.data)
        return out

    def __del__(self):
        if getattr(self, "h", None):
            self.device.lib.oidnReleaseBuffer(self.h)
            self.h = None


class Filter:
    def __init__(self, device: Device, h):
        if not h:
            device.check("création du filtre")
        self.device, self.h = device, h
        self._keep = {}                       # tampons gardés en vie tant qu'ils sont liés

    def image(self, name: str, buf: Buffer, width: int, height: int, fmt: int = FORMAT_FLOAT3,
              pixel_stride: int = 0, offset: int = 0):
        self.device.lib.oidnSetFilterImage(self.h, name.encode(), buf.h, fmt, width, height, offset,
                                           pixel_stride, 0)
        self._keep[name] = buf

    def unset(self, name: str):
        self.device.lib.oidnUnsetFilterImage(self.h, name.encode())
        self._keep.pop(name, None)

    def set(self, name: str, value):
        lib, n = self.device.lib, name.encode()
        if isinstance(value, bool):
            lib.oidnSetFilterBool(self.h, n, value)
        elif isinstance(value, int):
            lib.oidnSetFilterInt(self.h, n, value)
        else:
            lib.oidnSetFilterFloat(self.h, n, float(value))

    def commit(self):
        self.device.lib.oidnCommitFilter(self.h)
        self.device.check("préparation du filtre")

    def execute(self):
        """Exécution synchrone (rend la main quand la sortie est écrite)."""
        self.device.lib.oidnExecuteFilter(self.h)
        self.device.check("exécution du filtre")

    def __del__(self):
        if getattr(self, "h", None):
            self.device.lib.oidnReleaseFilter(self.h)
            self.h = None
