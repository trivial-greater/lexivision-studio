"""Computer Vision feature extraction, spatial patch grids, and synthetic GT scene generation."""

from lexivision.vision.features import VisualFeatureExtractor, load_rgb_image
from lexivision.vision.patches import PatchGrid, PatchGridExtractor, render_heatmap_overlay
from lexivision.vision.synthetic_dataset import (
    SceneObject,
    SyntheticScene,
    generate_multimodal_scenes,
)

__all__ = [
    "PatchGrid",
    "PatchGridExtractor",
    "SceneObject",
    "SyntheticScene",
    "VisualFeatureExtractor",
    "generate_multimodal_scenes",
    "load_rgb_image",
    "render_heatmap_overlay",
]
