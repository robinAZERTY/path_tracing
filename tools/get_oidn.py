"""Installe les binaires officiels d'Intel Open Image Denoise (OIDN) pour Windows x64.

    python tools/get_oidn.py [--zip ARCHIVE_DÉJÀ_TÉLÉCHARGÉE]

Télécharge l'archive publiée sur https://github.com/RenderKit/oidn/releases (v2.5.1),
vérifie son empreinte sha256 (relevée sur la page de la version) AVANT d'extraire, puis
l'extrait dans third_party/oidn-2.5.1/. pathtracer/oidn.py y cherche les DLL (ou dans le
dossier donné par PATHTRACER_OIDN_DIR). L'archive contient les périphériques CPU, CUDA,
HIP et SYCL ; seuls OpenImageDenoise.dll, _core et _device_cuda servent ici.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2.5.1"
URL = f"https://github.com/RenderKit/oidn/releases/download/v{VERSION}/oidn-{VERSION}.x64.windows.zip"
SHA256 = "f11f91bc072a5e3a564515724cb72ab8fcfbc445c84a84c197ff9b16cc01396f"
DEST = ROOT / "third_party" / f"oidn-{VERSION}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, help="archive déjà téléchargée (vérifiée quand même)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="oidn_") as tmp:
        archive = a.zip
        if archive is None:
            archive = Path(tmp) / "oidn.zip"
            print("téléchargement :", URL, flush=True)
            urllib.request.urlretrieve(URL, archive)
        got = sha256(archive)
        if got != SHA256:
            print(f"empreinte inattendue : {got} (attendue {SHA256}) ; rien n'est extrait")
            return 1
        out = Path(tmp) / "x"
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():                      # pas de chemin sortant du dossier
                if name.startswith("/") or ".." in Path(name).parts:
                    print("archive suspecte :", name)
                    return 1
            z.extractall(out)
        src = out / f"oidn-{VERSION}.x64.windows"
        if DEST.exists():
            shutil.rmtree(DEST)
        DEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, DEST)
    need = ["OpenImageDenoise.dll", "OpenImageDenoise_core.dll", "OpenImageDenoise_device_cuda.dll"]
    missing = [n for n in need if not (DEST / "bin" / n).exists()]
    print(f"OIDN {VERSION} installé dans {DEST}" + (f" ; MANQUE : {missing}" if missing else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
