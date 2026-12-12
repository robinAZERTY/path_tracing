"""Banc de vitesse : noyau modulaire (pathtracer) contre le prototype de phase 0
(prototypes/phase0/pt0.slang) et, en option, contre une copie figée d'un noyau antérieur ;
mode scalaire et mode polarisé ; même GPU, même boîte de Cornell.

    python tools/bench.py [--spp 256] [--repeats 5] [--api d3d12|vulkan] [--ref-shaders DIR]

--ref-shaders DIR : dossier de shaders d'une version antérieure (ex. tools/ref_shaders/phase2,
copie figée du noyau de la phase 2), compilé sur un second appareil et piloté par le
Renderer actuel (les champs de paramètres ajoutés depuis sont ignorés) : mesure qu'un
changement ne ralentit pas le mode scalaire. La variante « actuel AOV » est le rendu de la
phase 3 avec débruiteur (noyau render_aov : albédo et normale en plus), sans OIDN.

Mesure : temps GPU par échantillon de pixel (ns), 1 spp par lancement (comme une image du
visualiseur), max_depth 8. Chaque configuration est mesurée `repeats` fois en alternance ;
on publie la médiane et l'étendue (min–max).

Avec --ref-shaders, le banc compare d'abord AU BIT PRÈS les tampons d'accumulation du noyau
actuel et de la copie figée (scènes sans milieu : Cornell maillée et analytique, vitrine,
polarisation ; NEE coupée ou non ; polarisé ou non ; avec AOV si la copie les connaît), puis
mesure. Les mesures de vitesse exigent le secteur (tools/power.py ; --force pour passer outre).
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASE0 = ROOT / "prototypes" / "phase0"
sys.dont_write_bytecode = True                      # le prototype reste intact


def timed(render, reset, wait, spp):
    render(1)                                       # chauffe
    wait()
    reset()
    t = time.perf_counter()
    for _ in range(spp):
        render(1)
    wait()
    return time.perf_counter() - t


def check_bits(d1, d_ref, ref_dir: Path) -> bool:
    """Mêmes bits (accumulation XYZ, et AOV si la copie les a) : scènes sans milieu ; si la
    copie connaît les milieux (phase 4), aussi lithophanie (réduite), intérieur, verrerie,
    et le point d'entrée render_diag si la copie l'a."""
    import numpy as np
    from pathtracer import Renderer
    from pathtracer.scenes import cornell_box, glassware, interior, lithophane, polarization_demo, showcase

    has_aov = (ref_dir / "aov.slang").exists()
    has_media = (ref_dir / "medium.slang").exists()
    scenes = {"Cornell maillée": cornell_box(meshed_spheres=64), "Cornell analytique": cornell_box(),
              "vitrine": showcase(), "polarisation": polarization_demo()}
    if has_media:
        scenes.update({"lithophanie dos": lithophane(n_leds=10, layout="dos", step=20),
                       "lithophanie pourtour": lithophane(n_leds=10, layout="pourtour", step=20),
                       "intérieur": interior(), "verrerie": glassware()})
    ok = True
    if (ref_dir / "diag.slang").exists():
        ok &= _check_bits_diag(d1, d_ref, {k: scenes[k] for k in ("lithophanie dos", "intérieur")})
    for name, (s, cam) in scenes.items():
        for pol in (False, True):
            for nee in (True, False):
                for aov in ((None, "fast") if has_aov else (None,)):
                    out = []
                    for d in (d1, d_ref):
                        r = Renderer(s, cam, 64, 48, max_depth=8, device=d, polarized=pol, use_nee=nee,
                                     seed=7, denoise=aov)
                        r.render(16)
                        a = [r.accum.to_numpy()]
                        if aov:
                            a += [t.to_numpy() for t in r.aux.values()]
                        out.append(np.concatenate([x.ravel() for x in a]))
                    same = out[0].tobytes() == out[1].tobytes()
                    ok &= same
                    print(f"  bits {name:20s} polarisé={pol!s:5s} NEE={nee!s:5s} AOV={aov is not None!s:5s} : "
                          + ("identiques" if same else f"DIFFÉRENTS (max |Δ| {np.abs(out[0] - out[1]).max():.3g})"),
                          flush=True)
    return ok


def _check_bits_diag(d1, d_ref, scenes) -> bool:
    """Point d'entrée render_diag (il partage l'intégrateur) : base, toutes les sources,
    dédoublement, compteurs. Pas « λ selon les sources » : depuis l'outil 1 de la phase 4, ce
    mode appelle le tirage du moteur (outil actif), qui n'a pas à garder les bits de l'oracle.

    Tolérance d'arrondi : `lam_source` est ici un paramètre lu à l'exécution, donc les deux
    branches sont compilées ; depuis que la branche « sources » appelle la table du moteur, le
    compilateur du pilote ordonne autrement le noyau commun (constaté : écarts relatifs ≤ 1,4e-5,
    sans divergence de chemin). Au-delà de REL_TOL (1e-4), l'écart compte comme une différence ;
    une vraie modification d'un estimateur le dépasse de loin. Le moteur, lui, reste au bit près."""
    import numpy as np
    from pathtracer.diag import DiagRenderer

    REL_TOL = 1e-4
    ok = True
    modes = {"base": {}, "toutes sources": dict(all_lights=True),
             "dédoublement": dict(split=4), "compteurs": dict(count=True)}
    for name, (s, cam) in scenes.items():
        for mname, mode in modes.items():
            out = []
            for d in (d1, d_ref):
                r = DiagRenderer(s, cam, 32, 24, max_depth=8, device=d, seed=7)
                r.render_diag(4, **mode)
                out.append(np.concatenate([r.accum.to_numpy().ravel(), r.nee_stats.to_numpy().view(np.float32).ravel()]))
            same = out[0].tobytes() == out[1].tobytes()
            delta = np.abs(out[0].astype(np.float64) - out[1])
            rel = float((delta / np.maximum(np.abs(out[1]), 1e-30)).max())
            close = same or rel <= REL_TOL
            ok &= close
            print(f"  bits render_diag {name:20s} {mname:15s} : "
                  + ("identiques" if same else f"arrondi (rel max {rel:.2g})" if close
                     else f"DIFFÉRENTS (max |Δ| {delta.max():.3g}, rel max {rel:.3g})"), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--api", choices=["auto", "d3d12", "vulkan"], default="auto")
    ap.add_argument("--ref-shaders", type=Path, default=None, help="shaders d'une version antérieure")
    ap.add_argument("--no-pt0", action="store_true", help="sans le prototype de phase 0")
    ap.add_argument("--bits-only", action="store_true", help="comparaison au bit près seulement")
    ap.add_argument("--force", action="store_true", help="mesurer même sur batterie")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import power

    import slangpy as spy
    from pathtracer import Renderer
    from pathtracer import device as dev
    from pathtracer.scenes import cornell_box

    api = {"auto": spy.DeviceType.automatic, "d3d12": spy.DeviceType.d3d12, "vulkan": spy.DeviceType.vulkan}[a.api]
    d1 = dev.get_device(api)
    d_ref = None
    if a.ref_shaders is not None:
        os.environ["PATHTRACER_SHADER_DIR"] = str(a.ref_shaders.resolve())
        d_ref = dev.create_device(api)
        del os.environ["PATHTRACER_SHADER_DIR"]
        print(f"Comparaison au bit près avec {a.ref_shaders} :", flush=True)
        same = check_bits(d1, d_ref, a.ref_shaders.resolve())
        print("  => " + ("tous identiques" if same else "ÉCARTS"), end="\n\n", flush=True)
        if a.bits_only:
            sys.exit(0 if same else 1)
    power.require_mains(a.force)
    if not a.no_pt0 and not PHASE0.is_dir():
        print(f"{PHASE0} absent (prototype de la phase 0, non publié) : comparaison sautée "
              "(équivaut à --no-pt0)\n", flush=True)
        a.no_pt0 = True
    if not a.no_pt0:
        sys.path.insert(0, str(PHASE0))
        import render0
        import scene0
        d0 = render0.create_device(api)
    print(f"GPU : {d1.info.adapter_name} ({d1.info.api_name}), {a.spp} spp, {a.repeats} répétitions"
          + (f" ; référence : {a.ref_shaders}" if d_ref else "") + "\n", flush=True)

    variants = [("actuel", d1, False, {}), ("actuel AOV", d1, False, {"denoise": "fast"}),
                ("actuel polarisé", d1, True, {})]
    if d_ref is not None:
        variants.insert(0, ("référence", d_ref, False, {}))
    for (w, h) in ((800, 600), (1920, 1080)):
        configs = {}
        if not a.no_pt0:
            s0, c0 = scene0.cornell_box()
            r0 = render0.Renderer0(d0, s0, c0, w, h, max_depth=8)
            configs[f"phase 0 (pt0), Cornell maillée ({s0.triangle_count} tri)"] = (
                lambda n, r=r0: r.render(n), r0.reset, d0.wait)
        for label, kw in (("Cornell maillée", dict(meshed_spheres=256)),
                          ("Cornell sphères analytiques", {}),
                          ("+ sphère bosselée 1 M tri", dict(dense_mesh_triangles=1_000_000))):
            s, cam = cornell_box(**kw)
            for vname, device, pol, extra in variants:
                r = Renderer(s, cam, w, h, max_depth=8, device=device, polarized=pol, **extra)
                configs[f"{vname:16s} {label} ({s.triangle_count} tri)"] = (
                    lambda n, r=r: r.render(n, chunk=1), r.reset, device.wait)
        times = {k: [] for k in configs}
        for _ in range(a.repeats):
            for k, (render, reset, wait) in configs.items():
                times[k].append(timed(render, reset, wait, a.spp))
        print(f"{w}x{h} :")
        for k, ts in times.items():
            ns = [t / (w * h * a.spp) * 1e9 for t in ts]
            print(f"  {k:68s} {statistics.median(ns):6.3f} ns/éch. [{min(ns):.3f}–{max(ns):.3f}]  "
                  f"{statistics.median(ts) / a.spp * 1e3:6.2f} ms/spp", flush=True)
        del configs


if __name__ == "__main__":
    main()
