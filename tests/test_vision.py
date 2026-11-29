"""Unit tests for CV feature extraction, spatial patch grids, heatmap overlay, and synthetic scenes."""

from __future__ import annotations

import unittest

import numpy as np

from lexivision.vision import (
    PatchGridExtractor,
    VisualFeatureExtractor,
    generate_multimodal_scenes,
    render_heatmap_overlay,
)


class TestVisionEngine(unittest.TestCase):
    def test_global_and_region_features_discriminate_colors_and_shapes(self) -> None:
        ext = VisualFeatureExtractor(image_size=96)
        red_img = np.zeros((96, 96, 3), dtype=np.uint8)
        red_img[:, :, 0] = 220
        blue_img = np.zeros((96, 96, 3), dtype=np.uint8)
        blue_img[:, :, 2] = 220

        f_red = ext.extract(red_img)
        f_blue = ext.extract(blue_img)
        self.assertEqual(f_red.shape, f_blue.shape)
        self.assertAlmostEqual(float(np.linalg.norm(f_red)), 1.0, places=5)
        self.assertLess(float(np.dot(f_red, f_blue)), 0.75)

        r_red = ext.extract_region(red_img)
        r_blue = ext.extract_region(blue_img)
        self.assertEqual(r_red.shape[0], ext.region_dim)
        self.assertLess(float(np.dot(r_red, r_blue)), 0.85)

    def test_patch_grid_and_heatmap_overlay(self) -> None:
        scenes = generate_multimodal_scenes(n_scenes=4, image_size=160, seed=11)
        scene = scenes[0]
        grid_ext = PatchGridExtractor(grid_rows=4, grid_cols=4, overlap=0.3)
        grid = grid_ext.extract_grid(scene.image_rgb, include_global_patch_feats=False)

        self.assertEqual(grid.boxes_norm.shape, (16, 4))
        self.assertEqual(grid.centers_norm.shape, (16, 2))
        self.assertEqual(grid.region_features.shape[0], 16)
        self.assertTrue(np.all(np.isfinite(grid.region_features)))

        scores = np.linspace(0.0, 1.0, 16).reshape(4, 4)
        overlay = render_heatmap_overlay(
            scene.image_rgb,
            scores,
            pred_bbox_norm=scene.objects[0].bbox_norm,
            peak_xy_norm=(0.3, 0.3),
        )
        self.assertEqual(overlay.shape, scene.image_rgb.shape)
        self.assertEqual(overlay.dtype, np.uint8)

    def test_synthetic_dataset_has_valid_ground_truth_boxes(self) -> None:
        scenes = generate_multimodal_scenes(n_scenes=12, image_size=192, seed=7)
        self.assertEqual(len(scenes), 12)
        for s in scenes:
            self.assertEqual(s.image_rgb.shape, (192, 192, 3))
            self.assertEqual(len(s.objects), 2)
            for obj in s.objects:
                x1, y1, x2, y2 = obj.bbox_norm
                self.assertTrue(0.0 <= x1 < x2 <= 1.0)
                self.assertTrue(0.0 <= y1 < y2 <= 1.0)
                self.assertIn(obj.shape, s.caption)


if __name__ == "__main__":
    unittest.main()
