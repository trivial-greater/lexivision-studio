"""Patch-level Cross-Modal Visual Grounding & Leave-One-Out Token Attribution Engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lexivision.multimodal.contrastive import CLIPContrastiveAligner
from lexivision.nlp.embedder import ParsedQuery, SemanticTextEmbedder
from lexivision.vision.patches import PatchGrid, PatchGridExtractor, render_heatmap_overlay


@dataclass(frozen=True)
class GroundingResult:
    """Output of cross-modal patch-level visual grounding for an (image, query) pair."""

    query: str
    parsed: ParsedQuery
    global_similarity: float
    score_grid: np.ndarray  # (grid_rows, grid_cols)
    peak_xy_norm: tuple[float, float]
    pred_bbox_norm: tuple[float, float, float, float]
    token_contributions: list[tuple[str, float]]
    overlay_rgb: np.ndarray


class VisualGrounder:
    """Zero-shot & region-aligned cross-modal spatial grounding over overlapping image patches.

    Computes patch-text cosine similarity in the shared InfoNCE embedding space,
    optionally fuses structured 2D spatial priors from `ParsedQuery`, synthesizes
    a Turbo attention heatmap overlay + predicted bounding box, and explains
    retrieval via Leave-One-Out per-token attribution scores.
    """

    def __init__(
        self,
        aligner: CLIPContrastiveAligner,
        text_embedder: SemanticTextEmbedder,
        patch_extractor: PatchGridExtractor | None = None,
        spatial_weight: float = 0.42,
    ) -> None:
        self.aligner = aligner
        self.text_embedder = text_embedder
        self.patch_extractor = patch_extractor if patch_extractor is not None else PatchGridExtractor(grid_rows=5, grid_cols=5)
        self.spatial_weight = float(spatial_weight)

    def token_attributions(self, image_embed: np.ndarray, query: str) -> list[tuple[str, float]]:
        """Compute Leave-One-Out contribution of each positive query token to image-text similarity."""
        q_raw, parsed = self.text_embedder.encode_query(query)
        q_joint = self.aligner.encode_text(q_raw)
        base_sim = float(np.dot(image_embed, q_joint))

        terms = [t for t in parsed.positive_terms if len(t) >= 2]
        if not terms:
            return []
        if len(terms) == 1:
            return [(terms[0], round(base_sim, 4))]

        contribs: list[tuple[str, float]] = []
        seen: set[str] = set()
        for idx, term in enumerate(terms):
            if term in seen:
                continue
            seen.add(term)
            reduced = " ".join(t for j, t in enumerate(terms) if j != idx)
            if parsed.negative_text:
                reduced = f"{reduced} not {parsed.negative_text}"
            q_red_raw, _ = self.text_embedder.encode_query(reduced)
            q_red_joint = self.aligner.encode_text(q_red_raw)
            delta = base_sim - float(np.dot(image_embed, q_red_joint))
            contribs.append((term, round(delta, 4)))

        contribs.sort(key=lambda item: item[1], reverse=True)
        return contribs[:8]

    def ground(
        self,
        image_rgb: np.ndarray,
        query: str,
        render_overlay: bool = True,
        patch_grid: PatchGrid | None = None,
        image_global_embed: np.ndarray | None = None,
    ) -> GroundingResult:
        """Ground a natural-language query onto spatial regions of `image_rgb`."""
        q_raw, parsed = self.text_embedder.encode_query(query)
        q_joint = self.aligner.encode_text(q_raw)

        # Global similarity
        if image_global_embed is not None:
            img_global_joint = image_global_embed
        else:
            img_global_raw = self.patch_extractor.extractor.extract(image_rgb)
            img_global_joint = self.aligner.encode_image(img_global_raw)
        global_sim = float(np.dot(img_global_joint, q_joint))

        # Patch-level cross-modal similarity (reuses pre-extracted patch grid when provided)
        grid = patch_grid if patch_grid is not None else self.patch_extractor.extract_grid(image_rgb, include_global_patch_feats=True)
        patch_joint = self.aligner.encode_image(grid.global_features)
        raw_patch_scores = patch_joint @ q_joint  # (N_patches,)

        # Normalize cross-modal patch similarity to [0, 1] before optional spatial prior fusion
        s_min, s_max = float(np.min(raw_patch_scores)), float(np.max(raw_patch_scores))
        norm_scores = (raw_patch_scores - s_min) / max(s_max - s_min, 1e-8)

        spatial_prior = parsed.spatial_prior_map(grid.centers_norm)
        if spatial_prior is not None:
            combined = (1.0 - self.spatial_weight) * norm_scores + self.spatial_weight * spatial_prior
        else:
            combined = norm_scores

        score_grid = combined.reshape(grid.grid_rows, grid.grid_cols)
        best_idx = int(np.argmax(combined))
        peak_xy = (float(grid.centers_norm[best_idx, 0]), float(grid.centers_norm[best_idx, 1]))

        # Adaptive Top-Region BBox: merge patches within top 15% of peak score adjacent to peak
        threshold = float(np.max(combined) - 0.14 * (np.max(combined) - np.min(combined)))
        active = np.where(combined >= threshold)[0]
        # Keep patches spatially close to peak so scattered noise doesn't bloat the box
        dists = np.linalg.norm(grid.centers_norm[active] - np.array(peak_xy), axis=1)
        near_active = active[dists <= 0.34]
        if len(near_active) == 0:
            near_active = np.array([best_idx])

        boxes = grid.boxes_norm[near_active]
        pred_bbox = (
            float(np.min(boxes[:, 0])),
            float(np.min(boxes[:, 1])),
            float(np.max(boxes[:, 2])),
            float(np.max(boxes[:, 3])),
        )

        contribs = self.token_attributions(img_global_joint, query)
        overlay = (
            render_heatmap_overlay(image_rgb, score_grid, pred_bbox_norm=pred_bbox, peak_xy_norm=peak_xy)
            if render_overlay
            else image_rgb
        )

        return GroundingResult(
            query=query,
            parsed=parsed,
            global_similarity=global_sim,
            score_grid=score_grid,
            peak_xy_norm=peak_xy,
            pred_bbox_norm=pred_bbox,
            token_contributions=contribs,
            overlay_rgb=overlay,
        )
