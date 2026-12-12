"""Appareil SlangPy partagé et programmes compilés (une fois par appareil).

Le dossier des shaders peut être remplacé par la variable d'environnement
PATHTRACER_SHADER_DIR (tests « à rebours » de tools/mutations.py : copie modifiée du
noyau) ; le cache disque des shaders est alors désactivé, sauf si PATHTRACER_SHADER_CACHE
désigne un dossier (mutations.py : un dossier NEUF par copie, partagé par la vérification
de compilation et pytest ; jamais réutilisé, donc pas de cache périmé).
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import slangpy as spy

PACKAGE_SHADERS = Path(__file__).resolve().parent / "shaders"
_devices: dict = {}
_kernels: dict = {}
_modules: dict = {}
_device_dirs: dict = {}         # dossier de shaders de chaque appareil (copies figées : bench)


def shader_dir() -> Path:
    return Path(os.environ.get("PATHTRACER_SHADER_DIR", PACKAGE_SHADERS)).resolve()


def create_device(device_type: spy.DeviceType = spy.DeviceType.automatic) -> spy.Device:
    """Nouvel appareil avec les shaders du moteur dans le chemin d'inclusion."""
    sdir = shader_dir()
    kw = {}
    if os.environ.get("PATHTRACER_SHADER_CACHE"):
        kw["shader_cache_path"] = os.environ["PATHTRACER_SHADER_CACHE"]
    elif sdir == PACKAGE_SHADERS:
        cache = Path(tempfile.gettempdir()) / "pathtracer_slang_cache"
        kw["shader_cache_path"] = str(cache)
    opts = spy.SlangCompilerOptions({"include_paths": [str(sdir), str(spy.SHADER_PATH)]})
    device = spy.Device(type=device_type, compiler_options=opts, enable_hot_reload=False, **kw)
    for feat in (spy.Feature.acceleration_structure, spy.Feature.ray_query):
        if not device.has_feature(feat):
            raise RuntimeError(f"le GPU ou l'API {device.info.api_name} ne gère pas {feat}")
    _device_dirs[id(device)] = sdir
    return device


def get_device(device_type: spy.DeviceType = spy.DeviceType.automatic) -> spy.Device:
    """Appareil partagé (un par type d'API)."""
    if device_type not in _devices:
        _devices[device_type] = create_device(device_type)
    return _devices[device_type]


_declared: dict = {}


def _declares(device: spy.Device, name: str) -> bool:
    """Le dossier de shaders de l'appareil déclare-t-il la constante `name` ? (les copies
    figées d'un noyau antérieur, tools/ref_shaders/, ne connaissent pas les constantes ajoutées)"""
    sdir = _device_dirs.get(id(device), shader_dir())
    key = (str(sdir), name)
    if key not in _declared:
        decl = f" {name};"
        _declared[key] = any(("extern static const" in line and decl in line)
                             for f in sdir.glob("*.slang") for line in f.read_text(encoding="utf-8").splitlines())
    return _declared[key]


def kernel(device: spy.Device, entry: str, file: str = "kernels.slang", has_spheres: bool = True,
           polarized: bool = False, has_conductors: bool = True, has_media: bool = True,
           phase_test: int = 0, diag: int = 0, lam_source: bool = False,
           light_tree: bool = False, has_films: bool = True, sheet_shadows: bool = False,
           has_nested: bool = False, sheet_cross_max: int = 8) -> spy.ComputeKernel:
    """Noyau compilé ; constantes d'édition de liens : `has_spheres` (HAS_SPHERES : sans
    sphères, les requêtes de rayons sautent le procédural), `has_conductors`
    (HAS_CONDUCTORS : sans conducteur, la branche n + ik disparaît) et `has_media`
    (HAS_MEDIA, shaders/integrator.slang : sans milieu, la marche aléatoire disparaît).
    `polarized` : point d'entrée `<entry>_pol` (poids de Stokes, shaders/throughput.slang).
    `phase_test` : PHASE_TEST (shaders/medium.slang), variante de MESURE de la fonction de
    phase (0 = Henyey-Greenstein, la seule du moteur ; 1, 2 = Rayleigh, tools/polar_volume.py).
    `diag` : DIAG (shaders/integrator.slang), masque des oracles du diagnostic (pathtracer/diag.py) ;
    0 dans le moteur.
    `lam_source` : LAM_SOURCE (shaders/kernels.slang, phase 4, outil 1) : λ tirées selon les
    spectres des sources (false : mêmes bits qu'avant l'outil).
    `light_tree` : LIGHT_TREE (shaders/lights.slang, phase 4, outil 2) : choix de la source par
    l'arbre de sources (false : table cumulée ∝ puissance, mêmes bits).
    `has_films` : HAS_FILMS (itération 3, étape 3 ; shaders/scene.slang) : sans couche mince,
    leur code disparaît. `sheet_shadows` : SHEET_SHADOWS (shaders/integrator.slang) : les
    rayons d'ombre traversent les ThinSheet (transmittance 1 − R), non polarisé seulement.
    `has_nested` : HAS_NESTED (shaders/integrator.slang, scène « boîte ») : diélectriques
    imbriqués à priorités ; faux : code d'avant. `sheet_cross_max` : SHEET_CROSS_MAX, traversées
    de feuilles au plus par segment (8 ; davantage pour une mousse)."""
    if polarized:
        entry = f"{entry}_pol"
    media = _declares(device, "HAS_MEDIA")
    lam_decl = _declares(device, "LAM_SOURCE")
    if lam_source and not lam_decl:
        raise ValueError("ce dossier de shaders ne connaît pas LAM_SOURCE (copie antérieure à l'outil 1)")
    tree_decl = _declares(device, "LIGHT_TREE")
    if light_tree and not tree_decl:
        raise ValueError("ce dossier de shaders ne connaît pas LIGHT_TREE (copie antérieure à l'outil 2)")
    if light_tree and diag & 1:
        raise ValueError("oracle « toutes les sources » (DIAG_ALL_LIGHTS) : sans l'arbre (il divise par la pmf de la table)")
    films_decl = _declares(device, "HAS_FILMS")
    if not films_decl:
        has_films, sheet_shadows = False, False
    nested_decl = _declares(device, "HAS_NESTED")
    if has_nested and not nested_decl:
        raise ValueError("ce dossier de shaders ne connaît pas HAS_NESTED (copie antérieure à la scène « boîte »)")
    cross_decl = _declares(device, "SHEET_CROSS_MAX")
    if int(sheet_cross_max) != 8 and not cross_decl:
        raise ValueError("ce dossier de shaders a SHEET_CROSS_MAX = 8 en dur")
    key = (id(device), file, entry, bool(has_spheres), bool(has_conductors), bool(has_media) and media,
           int(phase_test), int(diag), bool(lam_source), bool(light_tree), bool(has_films), bool(sheet_shadows),
           bool(has_nested), int(sheet_cross_max))
    if key not in _kernels:
        flag = lambda b: "true" if b else "false"
        link = (f"export static const bool HAS_SPHERES = {flag(has_spheres)};\n"
                f"export static const bool HAS_CONDUCTORS = {flag(has_conductors)};")
        if media:
            link += f"\nexport static const bool HAS_MEDIA = {flag(has_media)};"
        if _declares(device, "PHASE_TEST"):
            link += f"\nexport static const uint PHASE_TEST = {int(phase_test)};"
        if _declares(device, "DIAG"):
            link += f"\nexport static const uint DIAG = {int(diag)};"
        if lam_decl:
            link += f"\nexport static const bool LAM_SOURCE = {flag(lam_source)};"
        if tree_decl:
            link += f"\nexport static const bool LIGHT_TREE = {flag(light_tree)};"
        if films_decl:
            link += f"\nexport static const bool HAS_FILMS = {flag(has_films)};"
        if _declares(device, "SHEET_SHADOWS"):
            link += f"\nexport static const bool SHEET_SHADOWS = {flag(sheet_shadows)};"
        if nested_decl:
            link += f"\nexport static const bool HAS_NESTED = {flag(has_nested)};"
        if cross_decl:
            link += f"\nexport static const uint SHEET_CROSS_MAX = {int(sheet_cross_max)};"
        _kernels[key] = device.create_compute_kernel(device.load_program(file, [entry], additional_source=link))
    return _kernels[key]


def module(device: spy.Device, file: str = "testing.slang") -> spy.Module:
    """Module SlangPy (appels fonctionnels vectorisés, tests unitaires du noyau)."""
    key = (id(device), file)
    if key not in _modules:
        _modules[key] = spy.Module.load_from_file(device, file)
    return _modules[key]
