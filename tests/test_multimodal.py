"""Unit tests for CLIP InfoNCE gradient verification, Reg-CCA, Retrieval, and Visual Grounding."""

from __future__ import annotations

import unittest

import numpy as np

from lexivision.multimodal import (
    CLIPContrastiveAligner,
    RegularizedCCA,
    VisualGrounder,
    evaluate_grounding,
    evaluate_retrieval,
)
from lexivision.nlp import SemanticTextEmbedder
from lexivision.vision import PatchGridExtractor, VisualFeatureExtractor, generate_multimodal_scenes


class TestMultimodalAlignment(unittest.TestCase):
    def test_infonce_exact_analytical_backprop_matches_finite_differences(self) -> None:
        """Central finite-difference gradcheck across ALL 9 parameter tensors including L2-norm Jacobian & logit_scale."""
        rng = np.random.default_rng(17)
        v_batch = rng.normal(size=(8, 6))
        t_batch = rng.normal(size=(8, 5))

        aligner = CLIPContrastiveAligner(embed_dim=4, hidden_dim=7, seed=17)
        aligner._init_params(d_v=6, d_t=5)
        _, grads, _ = aligner.loss_and_grads(v_batch, t_batch, l2_reg=0.05)

        eps = 1e-6
        for key, param in aligner.params_.items():
            num_grad = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(param[idx])
                param[idx] = orig + eps
                f_plus, _, _ = aligner.loss_and_grads(v_batch, t_batch, l2_reg=0.05)
                param[idx] = orig - eps
                f_minus, _, _ = aligner.loss_and_grads(v_batch, t_batch, l2_reg=0.05)
                param[idx] = orig
                num_grad[idx] = (f_plus - f_minus) / (2.0 * eps)
                it.iternext()
            np.testing.assert_allclose(
                grads[key],
                num_grad,
                rtol=1e-4,
                atol=1e-5,
                err_msg=f"Analytical gradient mismatch for parameter '{key}'",
            )

    def test_infonce_and_cca_cross_modal_retrieval_and_grounding(self) -> None:
        scenes = generate_multimodal_scenes(n_scenes=72, image_size=128, seed=42)
        vis_ext = VisualFeatureExtractor(image_size=96)
        v_all = np.vstack([vis_ext.extract(s.image_rgb) for s in scenes])
        captions = [s.caption for s in scenes]

        txt_emb = SemanticTextEmbedder(latent_dim=36).fit(captions[:54])
        t_all = txt_emb.encode(captions)

        # Split train / held-out test
        v_tr, t_tr = v_all[:54], t_all[:54]
        v_te, t_te = v_all[54:], t_all[54:]

        clip = CLIPContrastiveAligner(embed_dim=40, hidden_dim=80, epochs=140, lr=6e-3, weight_decay=0.02, seed=42).fit(
            v_tr, t_tr, v_val=v_te, t_val=t_te
        )
        m_clip = evaluate_retrieval(clip.encode_image(v_te), clip.encode_text(t_te))
        self.assertGreaterEqual(m_clip.r5_t2i, 0.85)
        self.assertGreater(m_clip.mrr_t2i, 0.65)

        cca = RegularizedCCA(embed_dim=24, reg_v=0.25, reg_t=0.25).fit(v_tr, t_tr)
        m_cca = evaluate_retrieval(cca.encode_image(v_te), cca.encode_text(t_te))
        self.assertGreaterEqual(m_cca.r5_t2i, 0.80)

        # Test Visual Grounding Pointing Game on held-out scenes (both full & zero-spatial queries)
        grounder = VisualGrounder(
            aligner=clip,
            text_embedder=txt_emb,
            patch_extractor=PatchGridExtractor(extractor=vis_ext, grid_rows=5, grid_cols=5),
        )
        peaks, pboxes, gtboxes = [], [], []
        for s in scenes[54:66]:
            for obj in s.objects:
                res = grounder.ground(s.image_rgb, obj.phrase, render_overlay=False)
                peaks.append(res.peak_xy_norm)
                pboxes.append(res.pred_bbox_norm)
                gtboxes.append(obj.bbox_norm)
                self.assertGreater(len(res.token_contributions), 0)

        gm = evaluate_grounding(peaks, pboxes, gtboxes)
        self.assertGreaterEqual(gm.pointing_acc, 0.75)


if __name__ == "__main__":
    unittest.main()
