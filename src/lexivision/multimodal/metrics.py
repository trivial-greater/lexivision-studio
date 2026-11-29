"""Evaluation metrics for cross-modal retrieval (Recall@K, MRR) and Visual Grounding (Pointing Game, IoU)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RetrievalMetrics:
    r1_t2i: float
    r5_t2i: float
    r10_t2i: float
    mrr_t2i: float
    med_rank_t2i: float
    r1_i2t: float
    r5_i2t: float
    r10_i2t: float
    mrr_i2t: float
    med_rank_i2t: float

    def to_dict(self) -> dict[str, float]:
        return {
            "r1_t2i": round(self.r1_t2i, 4),
            "r5_t2i": round(self.r5_t2i, 4),
            "r10_t2i": round(self.r10_t2i, 4),
            "mrr_t2i": round(self.mrr_t2i, 4),
            "med_rank_t2i": round(self.med_rank_t2i, 2),
            "r1_i2t": round(self.r1_i2t, 4),
            "r5_i2t": round(self.r5_i2t, 4),
            "r10_i2t": round(self.r10_i2t, 4),
            "mrr_i2t": round(self.mrr_i2t, 4),
            "med_rank_i2t": round(self.med_rank_i2t, 2),
        }


def _ranks_from_sim(sim_matrix: np.ndarray) -> np.ndarray:
    """Compute 1-indexed rank of diagonal ground-truth pair for each row."""
    n = sim_matrix.shape[0]
    order = np.argsort(-sim_matrix, axis=1)
    ranks = np.empty(n, dtype=np.float64)
    for i in range(n):
        pos = np.where(order[i] == i)[0]
        ranks[i] = float(pos[0] + 1)
    return ranks


def evaluate_retrieval(image_embeds: np.ndarray, text_embeds: np.ndarray) -> RetrievalMetrics:
    """Evaluate bidirectional Text->Image and Image->Text retrieval metrics."""
    sim_i2t = np.asarray(image_embeds, dtype=np.float64) @ np.asarray(text_embeds, dtype=np.float64).T
    sim_t2i = sim_i2t.T

    ranks_t2i = _ranks_from_sim(sim_t2i)
    ranks_i2t = _ranks_from_sim(sim_i2t)

    return RetrievalMetrics(
        r1_t2i=float(np.mean(ranks_t2i <= 1)),
        r5_t2i=float(np.mean(ranks_t2i <= 5)),
        r10_t2i=float(np.mean(ranks_t2i <= 10)),
        mrr_t2i=float(np.mean(1.0 / ranks_t2i)),
        med_rank_t2i=float(np.median(ranks_t2i)),
        r1_i2t=float(np.mean(ranks_i2t <= 1)),
        r5_i2t=float(np.mean(ranks_i2t <= 5)),
        r10_i2t=float(np.mean(ranks_i2t <= 10)),
        mrr_i2t=float(np.mean(1.0 / ranks_i2t)),
        med_rank_i2t=float(np.median(ranks_i2t)),
    )


def point_in_bbox(point_xy: tuple[float, float], bbox: tuple[float, float, float, float], margin: float = 0.04) -> bool:
    """Check whether peak point (x, y) falls within ground-truth box (with small grid tolerance)."""
    px, py = point_xy
    x1, y1, x2, y2 = bbox
    return (x1 - margin) <= px <= (x2 + margin) and (y1 - margin) <= py <= (y2 + margin)


def bbox_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union (IoU) between two normalized [x1, y1, x2, y2] boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-12 else 0.0


@dataclass(frozen=True)
class GroundingMetrics:
    pointing_acc: float
    mean_iou: float
    iou_at_25: float
    n_queries: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "pointing_acc": round(self.pointing_acc, 4),
            "mean_iou": round(self.mean_iou, 4),
            "iou_at_25": round(self.iou_at_25, 4),
            "n_queries": self.n_queries,
        }


def evaluate_grounding(
    pred_peaks: list[tuple[float, float]],
    pred_boxes: list[tuple[float, float, float, float]],
    gt_boxes: list[tuple[float, float, float, float]],
) -> GroundingMetrics:
    hits = [1.0 if point_in_bbox(pk, gt) else 0.0 for pk, gt in zip(pred_peaks, gt_boxes)]
    ious = [bbox_iou(pb, gt) for pb, gt in zip(pred_boxes, gt_boxes)]
    return GroundingMetrics(
        pointing_acc=float(np.mean(hits)) if hits else 0.0,
        mean_iou=float(np.mean(ious)) if ious else 0.0,
        iou_at_25=float(np.mean([1.0 if v >= 0.25 else 0.0 for v in ious])) if ious else 0.0,
        n_queries=len(gt_boxes),
    )
