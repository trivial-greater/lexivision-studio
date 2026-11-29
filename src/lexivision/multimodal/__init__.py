"""Cross-modal alignment (CLIP-style symmetric InfoNCE, Regularized CCA), Visual Grounding, and metrics."""

from lexivision.multimodal.cca import RegularizedCCA
from lexivision.multimodal.contrastive import CLIPContrastiveAligner, ContrastiveHistory
from lexivision.multimodal.grounding import GroundingResult, VisualGrounder
from lexivision.multimodal.metrics import (
    GroundingMetrics,
    RetrievalMetrics,
    bbox_iou,
    evaluate_grounding,
    evaluate_retrieval,
    point_in_bbox,
)

__all__ = [
    "CLIPContrastiveAligner",
    "ContrastiveHistory",
    "GroundingMetrics",
    "GroundingResult",
    "RegularizedCCA",
    "RetrievalMetrics",
    "VisualGrounder",
    "bbox_iou",
    "evaluate_grounding",
    "evaluate_retrieval",
    "point_in_bbox",
]
