"""Multi-scale Computer Vision feature extraction (HOG, Gabor Bank, LAB/HSV SPM, Spectral).

Implemented transparently with NumPy and OpenCV without external pretrained weights.
"""

from __future__ import annotations

import io
import pathlib

import cv2
import numpy as np
from PIL import Image


def load_rgb_image(source: np.ndarray | Image.Image | str | pathlib.Path | bytes) -> np.ndarray:
    """Load an image from ndarray, PIL.Image, file path, or raw bytes as uint8 RGB (H, W, 3)."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    if isinstance(source, Image.Image):
        return np.ascontiguousarray(np.array(source.convert("RGB"), dtype=np.uint8))

    if isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(source)) as img:
            return np.ascontiguousarray(np.array(img.convert("RGB"), dtype=np.uint8))

    with Image.open(pathlib.Path(source)) as img:
        return np.ascontiguousarray(np.array(img.convert("RGB"), dtype=np.uint8))


def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, eps)


class VisualFeatureExtractor:
    """Extracts rich global and region-level visual representations in pure NumPy/OpenCV.

    Global descriptor combines:
      1. Spatial Pyramid Color (LAB moments + HSV histograms across global + 2x2 quadrants)
      2. From-scratch Multi-Cell HOG (9 orientation bins over 4x4 spatial cells)
      3. 8-channel Multi-Orientation/Multi-Scale Gabor Texture Filter Bank
      4. Spectral (2D FFT frequency band energy) & edge/luminance composition descriptors

    Region descriptor uses an aligned compact descriptor (color + local HOG + Gabor + edge)
    so global and patch-level visual spaces remain directly comparable for Visual Grounding.
    """

    def __init__(self, image_size: int = 128) -> None:
        self.image_size = int(image_size)
        self._gabor_kernels = self._build_gabor_bank()

    @staticmethod
    def _build_gabor_bank() -> list[np.ndarray]:
        kernels: list[np.ndarray] = []
        for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
            for lambd in (5.0, 10.0):
                k = cv2.getGaborKernel(
                    ksize=(11, 11),
                    sigma=2.5,
                    theta=theta,
                    lambd=lambd,
                    gamma=0.6,
                    psi=0.0,
                    ktype=cv2.CV_32F,
                )
                k -= np.mean(k)
                norm = float(np.linalg.norm(k))
                if norm > 1e-8:
                    k /= norm
                kernels.append(k)
        return kernels

    @staticmethod
    def _color_histogram(rgb: np.ndarray, h_bins: int = 12, s_bins: int = 4, v_bins: int = 4) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Weighted Hue histogram emphasizing saturated foreground regions
        sat_weights = (hsv[:, :, 1].astype(np.float32) / 255.0) ** 1.5 + 0.05
        h_hist, _ = np.histogram(hsv[:, :, 0], bins=h_bins, range=(0, 180), weights=sat_weights)
        h_hist = h_hist.astype(np.float32) / max(float(np.sum(h_hist)), 1e-8)

        s_hist, _ = np.histogram(hsv[:, :, 1], bins=s_bins, range=(0, 256))
        s_hist = s_hist.astype(np.float32) / max(float(np.sum(s_hist)), 1e-8)

        v_hist, _ = np.histogram(hsv[:, :, 2], bins=v_bins, range=(0, 256))
        v_hist = v_hist.astype(np.float32) / max(float(np.sum(v_hist)), 1e-8)

        # Normalized LAB mean & std
        lab_mean = np.mean(lab, axis=(0, 1)) / 255.0
        lab_std = np.std(lab, axis=(0, 1)) / 128.0

        # Warm/cool and RGB dominance cues
        rgb_f = rgb.astype(np.float32) / 255.0
        rgb_mean = np.mean(rgb_f, axis=(0, 1))
        rgb_q90 = np.percentile(rgb_f, 90, axis=(0, 1))
        return np.concatenate([h_hist, s_hist, v_hist, lab_mean, lab_std, rgb_mean, rgb_q90]).astype(np.float64)

    @staticmethod
    def _hog_descriptor(gray: np.ndarray, grid_cells: int = 4, n_bins: int = 9) -> np.ndarray:
        """From-scratch unsigned HOG descriptor over a (grid_cells x grid_cells) lattice."""
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0)

        h, w = gray.shape
        ch = max(1, h // grid_cells)
        cw = max(1, w // grid_cells)
        cell_hists: list[np.ndarray] = []

        for r in range(grid_cells):
            for c in range(grid_cells):
                r0, r1 = r * ch, h if r == grid_cells - 1 else (r + 1) * ch
                c0, c1 = c * cw, w if c == grid_cells - 1 else (c + 1) * cw
                m_cell = mag[r0:r1, c0:c1]
                a_cell = ang[r0:r1, c0:c1]
                hist, _ = np.histogram(a_cell, bins=n_bins, range=(0.0, 180.0), weights=m_cell)
                hist = hist.astype(np.float64)
                # L2-Hys normalization per cell
                hist = hist / np.sqrt(float(np.sum(hist * hist)) + 1e-6)
                hist = np.minimum(hist, 0.25)
                hist = hist / np.sqrt(float(np.sum(hist * hist)) + 1e-6)
                cell_hists.append(hist)

        return np.concatenate(cell_hists)

    def _gabor_descriptor(self, gray: np.ndarray) -> np.ndarray:
        gray_f = gray.astype(np.float32) / 255.0
        feats: list[float] = []
        for kernel in self._gabor_kernels:
            resp = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
            abs_resp = np.abs(resp)
            feats.append(float(np.mean(abs_resp)))
            feats.append(float(np.std(abs_resp)))
        return _l2_normalize(np.asarray(feats, dtype=np.float64))

    @staticmethod
    def _spectral_and_edge_descriptor(gray: np.ndarray) -> np.ndarray:
        gray_f = gray.astype(np.float32) / 255.0
        fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(gray_f - np.mean(gray_f))))
        h, w = gray.shape
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        max_r = max(cy, cx)
        low_e = float(np.mean(fft_mag[dist < 0.15 * max_r]))
        mid_e = float(np.mean(fft_mag[(dist >= 0.15 * max_r) & (dist < 0.45 * max_r)]))
        high_e = float(np.mean(fft_mag[dist >= 0.45 * max_r]))
        total_e = low_e + mid_e + high_e + 1e-8

        edges = cv2.Canny(gray, 60, 150)
        edge_density = float(np.mean(edges > 0))

        # Horizontal vs vertical gradient energy ratio (detects stripes / architectural lines)
        gx = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))
        grad_sum = float(np.mean(gx) + np.mean(gy) + 1e-8)
        horiz_ratio = float(np.mean(gy) / grad_sum)
        vert_ratio = float(np.mean(gx) / grad_sum)

        # Foreground contrast / luminance spread
        contrast = float(np.std(gray_f))
        p10, p90 = np.percentile(gray_f, [10, 90])

        return np.array(
            [
                low_e / total_e,
                mid_e / total_e,
                high_e / total_e,
                edge_density,
                horiz_ratio,
                vert_ratio,
                contrast,
                float(p90 - p10),
            ],
            dtype=np.float64,
        )

    def extract_region(self, patch_rgb: np.ndarray) -> np.ndarray:
        """Extract compact semantic descriptor for a local spatial region/patch (fixed dim=68)."""
        rgb = cv2.resize(load_rgb_image(patch_rgb), (48, 48), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        c_feat = _l2_normalize(self._color_histogram(rgb, h_bins=12, s_bins=4, v_bins=4))  # 32
        hog_feat = _l2_normalize(self._hog_descriptor(gray, grid_cells=2, n_bins=6))  # 24
        gabor_feat = self._gabor_descriptor(gray)[:8]  # 8 (4 orientations x mean/std)
        spec_feat = _l2_normalize(self._spectral_and_edge_descriptor(gray)[:4])  # 4
        return _l2_normalize(np.concatenate([1.4 * c_feat, 0.9 * hog_feat, 0.7 * gabor_feat, 0.5 * spec_feat]))

    def extract(self, image: np.ndarray | Image.Image | str | pathlib.Path | bytes) -> np.ndarray:
        """Extract full global multi-scale visual embedding for an image."""
        rgb = cv2.resize(load_rgb_image(image), (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = self.image_size, self.image_size
        mh, mw = h // 2, w // 2

        # Spatial Pyramid Color: global + 4 quadrants (TL, TR, BL, BR)
        c_global = _l2_normalize(self._color_histogram(rgb))
        c_tl = _l2_normalize(self._color_histogram(rgb[:mh, :mw]))
        c_tr = _l2_normalize(self._color_histogram(rgb[:mh, mw:]))
        c_bl = _l2_normalize(self._color_histogram(rgb[mh:, :mw]))
        c_br = _l2_normalize(self._color_histogram(rgb[mh:, mw:]))
        color_spm = np.concatenate([1.3 * c_global, 0.75 * c_tl, 0.75 * c_tr, 0.75 * c_bl, 0.75 * c_br])

        hog = _l2_normalize(self._hog_descriptor(gray, grid_cells=4, n_bins=9))
        gabor = self._gabor_descriptor(gray)
        spectral = _l2_normalize(self._spectral_and_edge_descriptor(gray))

        # Combine modalities with balanced weighting
        combined = np.concatenate([1.5 * color_spm, 1.1 * hog, 0.9 * gabor, 0.7 * spectral])
        return _l2_normalize(combined)

    @property
    def global_dim(self) -> int:
        dummy = np.zeros((32, 32, 3), dtype=np.uint8)
        return int(self.extract(dummy).shape[0])

    @property
    def region_dim(self) -> int:
        dummy = np.zeros((32, 32, 3), dtype=np.uint8)
        return int(self.extract_region(dummy).shape[0])
