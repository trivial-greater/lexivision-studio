"""LexiVision Studio: From-scratch Multimodal Vision-Language Engine & Desktop Web App."""

from lexivision.app import GalleryItem, GalleryStore, StudioEngine, StudioServer, create_server
from lexivision.multimodal import (
    CLIPContrastiveAligner,
    ContrastiveHistory,
    GroundingMetrics,
    GroundingResult,
    RegularizedCCA,
    RetrievalMetrics,
    VisualGrounder,
    evaluate_grounding,
    evaluate_retrieval,
)
from lexivision.nlp import (
    BPESubwordTokenizer,
    ParsedQuery,
    SemanticTextEmbedder,
    StructuredQueryParser,
)
from lexivision.vision import (
    PatchGrid,
    PatchGridExtractor,
    SceneObject,
    SyntheticScene,
    VisualFeatureExtractor,
    generate_multimodal_scenes,
    load_rgb_image,
    render_heatmap_overlay,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BPESubwordTokenizer",
    "CLIPContrastiveAligner",
    "ContrastiveHistory",
    "GalleryItem",
    "GalleryStore",
    "GroundingMetrics",
    "GroundingResult",
    "ParsedQuery",
    "PatchGrid",
    "PatchGridExtractor",
    "RegularizedCCA",
    "RetrievalMetrics",
    "SceneObject",
    "SemanticTextEmbedder",
    "StructuredQueryParser",
    "StudioEngine",
    "StudioServer",
    "SyntheticScene",
    "VisualFeatureExtractor",
    "VisualGrounder",
    "create_server",
    "evaluate_grounding",
    "evaluate_retrieval",
    "generate_multimodal_scenes",
    "load_rgb_image",
    "render_heatmap_overlay",
]
