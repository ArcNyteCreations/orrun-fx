"""Orrastra Render: the path tracer on the unified field, written in Slang (orrunrender.slang: Vulkan ships, the same
shaders compile for D3D12, Mesa lavapipe is the software fallback). This package also holds its scene description,
brick-store readers, materials, spectra and the benchmark scenes. The Warp renderer it was ported from is retired.
"""

from .scene import Camera, Gaussians, Material, Mesh, Scene

__all__ = ["Camera", "Gaussians", "Material", "Mesh", "Scene"]
__version__ = "0.2.0"
