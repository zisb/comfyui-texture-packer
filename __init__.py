"""
ComfyUI Texture Packer - Alpha Edge Solidify Node

Converts RGBA-style assets (RGB + MASK) into fully solid RGB textures
by bleeding edge colours outward from the alpha mask.

Intended for foliage, grass, decals, and cutout assets to prevent
edge halos and mipmap bleeding in game engines.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
