"""Description de scène : validations, compilation, table des sources."""
import numpy as np
import pytest

from pathtracer import (GLASSES, Blackbody, Constant, Dielectric, Lambertian, Light, Mesh, Mirror,
                        Renderer, Scene, Sphere, quad)
from pathtracer import materials as M
from pathtracer import scene as S


def test_material_validation():
    with pytest.raises(ValueError):
        Lambertian(1.2)
    with pytest.raises(ValueError):
        Mirror(0.5, roughness=1e-6)
    with pytest.raises(ValueError):
        Dielectric(0.9)
    with pytest.raises(ValueError):
        Dielectric(1.5, roughness=1.5)
    with pytest.raises(ValueError):
        Light(-1.0)
    assert Dielectric(GLASSES["N-BK7"]).dispersive and not Dielectric(1.5).dispersive


def test_geometry_validation():
    with pytest.raises(ValueError):
        Sphere((0, 0, 0), 0.0)
    with pytest.raises(ValueError):
        Mesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])             # triangle dégénéré
    with pytest.raises(ValueError):
        Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 3]])
    with pytest.raises(ValueError):
        Scene().compile()
    with pytest.raises(TypeError):
        Scene().add("sphère", Lambertian())


def test_light_table_proportional_to_power():
    s = Scene()
    s.add(quad((0, 0, 0), (1, 0, 0), (0, 2, 0)), Light(Constant(3.0)))        # aire 2 → 2 triangles
    s.add(Sphere((0, 0, 5), 0.5), Light(Constant(1.0)))                      # aire π
    s.add(Sphere((0, 0, 9), 0.5), Lambertian(0.5))
    c = s.compile()
    assert c.n_lights == 3
    power = np.array([3.0, 3.0, np.pi])                                     # 3 × 1 par triangle
    assert np.allclose(c.lights["pmf"], power / power.sum(), rtol=1e-6)
    assert c.light_cdf[-1] == 1.0 and np.all(np.diff(c.light_cdf) > 0)
    assert list(c.spheres["light"]) == [2, S.NO_LIGHT]
    assert c.objects[0]["light_base"] == 0
    assert c.objects[-1]["flags"] == S.OBJ_SPHERES


def test_spectra_are_shared_and_material_table_filled():
    glass = Dielectric(GLASSES["N-SF11"], roughness=0.3)
    s = Scene(background=Blackbody(5000)).add(Sphere((0, 0, 0), 1), glass).add(Sphere((3, 0, 0), 1), glass)
    c = s.compile()
    assert len(c.materials) == 1
    m = c.materials[0]
    assert m["kind"] == M.DIELECTRIC and m["flags"] == M.FLAG_DISPERSIVE
    assert m["alpha"] == pytest.approx(0.3)
    h = int(m["ior"])
    assert h & S.SPEC_FINE == 0                                            # lisse : stocké à 1 nm
    assert np.allclose(c.spectrum_values[h:h + S.N_COARSE], GLASSES["N-SF11"].bake()[::10], rtol=1e-6)
    assert c.background != 0 and c.spectra.shape[1] == 4001


def test_polarization_materials_and_analyzer(kmod):
    """Phase 2 : constantes partagées avec le noyau, tables du conducteur et du polariseur,
    données des métaux, validations de l'analyseur."""
    from pathtracer import METALS, Conductor, Polarizer, polarization as P
    assert tuple(kmod.t_material_kinds2(_result="numpy")) == (M.CONDUCTOR, M.POLARIZER)
    au, pol = Conductor("Au", roughness=0.2), Polarizer((0, 2, 0))
    c = Scene().add(Sphere((0, 0, 0), 1), au).add(quad((0, 0, 3), (1, 0, 0), (0, 1, 0)), pol).compile()
    m_au, m_pol = c.materials
    n, k = M.metal_nk("Au")
    assert m_au["kind"] == M.CONDUCTOR and m_au["alpha"] == pytest.approx(0.2)
    for key, spec in (("ior", n), ("k", k)):
        h = int(m_au[key])
        start, fine = h & ~S.SPEC_FINE, bool(h & S.SPEC_FINE)
        vals = c.spectrum_values[start:start + (4001 if fine else S.N_COARSE)]
        assert np.allclose(vals, spec.bake()[:: 1 if fine else 10], rtol=1e-6)
    axis = np.array([m_pol[f] for f in ("albedo", "ior", "absorption")], np.uint32).view(np.float32)
    assert np.allclose(axis, (0, 1, 0))
    # données : valeurs du fichier aux points mesurés (Johnson & Christy : Au à 0,5486 µm)
    assert set(METALS) == {"Au", "Ag", "Cu", "Al"}
    assert (float(n(548.6)), float(k(548.6))) == pytest.approx((0.43, 2.455))
    with pytest.raises(ValueError):
        Conductor("Pt")
    with pytest.raises(ValueError):
        Conductor(n=1.0)
    with pytest.raises(ValueError):
        Polarizer((0, 0, 0))
    s = Scene().add(Sphere((0, 0, 0), 1), Lambertian())
    with pytest.raises(ValueError):
        Renderer(s, analyzer=P.linear(0))                    # filtre sans mode polarisé
    with pytest.raises(ValueError):
        Renderer(s, polarized=True, analyzer=(1, 1, 1, 0))   # covecteur non physique
    r = Renderer(s, polarized=True, analyzer=P.circular(-1))
    assert r.analyzer == (0.5, 0.0, 0.0, -0.5)
    assert P.linear(90) == pytest.approx((0.5, -0.5, 0.0, 0.0))
