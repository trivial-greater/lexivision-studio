"""Spatial patch grid extraction and cross-modal attention heatmap rendering."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from lexivision.vision.features import VisualFeatureExtractor, load_rgb_image


@dataclass(frozen=True)
class PatchGrid:
    """Grid of overlapping spatial patches and their visual descriptors."""

    grid_rows: int
    grid_cols: int
    boxes_norm: np.ndarray  # (N, 4) normalized [x1, y1, x2, y2] in [0, 1]
    centers_norm: np.ndarray  # (N, 2) normalized [cx, cy] in [0, 1]
    region_features: np.ndarray  # (N, d_region)
    global_features: np.ndarray  # (N, d_global) optional full-extractor patch vectors


class PatchGridExtractor:
    """Extract overlapping spatial patch descriptors for cross-modal visual grounding."""

    def __init__(
        self,
        extractor: VisualFeatureExtractor | None = None,
        grid_rows: int = 5,
        grid_cols: int = 5,
        overlap: float = 0.35,
    ) -> None:
        self.extractor = extractor if extractor is not None else VisualFeatureExtractor()
        self.grid_rows = int(grid_rows)
        self.grid_cols = int(grid_cols)
        self.overlap = float(np.clip(overlap, 0.0, 0.7))

    def extract_grid(self, image: np.ndarray, include_global_patch_feats: bool = True) -> PatchGrid:
        rgb = load_rgb_image(image)
        h, w = rgb.shape[:2]

        base_h = 1.0 / self.grid_rows
        base_w = 1.0 / self.grid_cols
        pad_h = base_h * self.overlap
        pad_w = base_w * self.overlap

        boxes: list[tuple[float, float, float, float]] = []
        centers: list[tuple[float, float]] = []
        reg_feats: list[np.ndarray] = []
        glob_feats: list[np.ndarray] = []

        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                y1_n = max(0.0, r * base_h - pad_h)
                y2_n = min(1.0, (r + 1) * base_h + pad_h)
                x1_n = max(0.0, c * base_w - pad_w)
                x2_n = min(1.0, (c + 1) * base_w + pad_w)

                x1, y1 = int(round(x1_n * w)), int(round(y1_n * h))
                x2, y2 = max(x1 + 4, int(round(x2_n * w))), max(y1 + 4, int(round(y2_n * h)))
                crop = rgb[y1:y2, x1:x2]

                boxes.append((x1_n, y1_n, x2_n, y2_n))
                centers.append(((x1_n + x2_n) * 0.5, (y1_n + y2_n) * 0.5))
                reg_feats.append(self.extractor.extract_region(crop))
                if include_global_patch_feats:
                    glob_feats.append(self.extractor.extract(crop))

        return PatchGrid(
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            boxes_norm=np.asarray(boxes, dtype=np.float64),
            centers_norm=np.asarray(centers, dtype=np.float64),
            region_features=np.vstack(reg_feats),
            global_features=np.vstack(glob_feats) if include_global_patch_feats else np.empty((0, 0)),
        )


def render_heatmap_overlay(
    image: np.ndarray,
    score_grid: np.ndarray,
    alpha: float = 0.52,
    pred_bbox_norm: tuple[float, float, float, float] | None = None,
    peak_xy_norm: tuple[float, float] | None = None,
) -> np.ndarray:
    """Blend a smooth cross-modal attention heatmap and optional localization box onto RGB image."""
    rgb = load_rgb_image(image).copy()
    h, w = rgb.shape[:2]

    grid = np.asarray(score_grid, dtype=np.float32)
    g_min, g_max = float(np.min(grid)), float(np.max(grid))
    if g_max - g_min > 1e-8:
        norm_grid = (grid - g_min) / (g_max - g_min)
    else:
        norm_grid = np.zeros_like(grid)

    # Sharpen focus slightly so attention peaks stand out crisply
    norm_grid = np.power(np.clip(norm_grid, 0.0, 1.0), 1.35)

    up = cv2.resize(norm_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    ksize = max(5, (min(h, w) // 10) | 1)
    up = cv2.GaussianBlur(up, (ksize, ksize), 0)
    up = np.clip(up, 0.0, 1.0)

    heat_u8 = (up * 255.0).astype(np.uint8)
    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    heat_bgr = cv2.applyColorMap(heat_u8, colormap)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    # Spatially adaptive alpha so low-attention background stays crisp and visible
    spatial_alpha = (alpha * (0.18 + 0.82 * up))[:, :, None]
    blended = (1.0 - spatial_alpha) * rgb.astype(np.float32) + spatial_alpha * heat_rgb.astype(np.float32)
    out = np.clip(blended, 0, 255).astype(np.uint8)

    if pred_bbox_norm is not None:
        x1 = int(round(pred_bbox_norm[0] * w))
        y1 = int(round(pred_bbox_norm[1] * h))
        x2 = int(round(pred_bbox_norm[2] * w))
        y2 = int(round(pred_bbox_norm[3] * h))
        cv2.rectangle(out, (x1, y1), (x2, y2), (16, 245, 185), thickness=max(2, min(h, w) // 90))

    if peak_xy_norm is not None:
        px = int(round(peak_xy_norm[0] * w))
        py = int(round(peak_xy_norm[1] * h))
        rad = max(5, min(h, w) // 36)
        cv2.circle(out, (px, py), rad, (255, 255, 255), thickness=2)
        cv2.circle(out, (px, py), 2, (239, 68, 68), thickness=-1)

    return out
