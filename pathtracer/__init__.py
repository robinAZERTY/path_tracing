"""pathtracer — moteur de rendu spectral (itération 2) : description de scène en Python,
physique dans le noyau Slang (shaders/), lancer de rayons matériel via SlangPy."""
from .camera import Camera
from .geometry import Mesh, Sphere, box, icosphere, quad, uv_sphere
from .materials import METALS, Conductor, Dielectric, Lambertian, Light, Medium, Mirror, Polarizer, ThinFilm, ThinSheet
from . import polarization
from .renderer import ProbeResult, Renderer
from .scene import CompiledScene, Scene
from .spectral import (D65, GLASSES, Blackbody, Cauchy, Constant, GaussianLine, RGBIlluminant,
                       RGBReflectance, Sellmeier, Spectrum, Tabulated)

__all__ = [
    "Camera", "Mesh", "Sphere", "box", "icosphere", "quad", "uv_sphere",
    "METALS", "Conductor", "Dielectric", "Lambertian", "Light", "Medium", "Mirror", "Polarizer", "ThinFilm", "ThinSheet", "polarization",
    "ProbeResult", "Renderer",
    "CompiledScene", "Scene", "GLASSES", "D65", "Blackbody", "Cauchy", "Constant", "GaussianLine",
    "RGBIlluminant", "RGBReflectance", "Sellmeier", "Spectrum", "Tabulated",
]
