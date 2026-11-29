#!/usr/bin/env python3
"""Reproducible multimodal retrieval & visual grounding benchmark suite for LexiVision Studio.

Produces:
  - results/benchmark_summary.json
  - figures/retrieval_benchmark.png
  - figures/grounding_showcase.png
  - figures/embedding_space.png
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from sklearn.decomposition import PCA

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lexivision.multimodal import (
    CLIPContrastiveAligner,
    RegularizedCCA,
    VisualGrounder,
    evaluate_grounding,
    evaluate_retrieval,
)
from lexivision.nlp import SemanticTextEmbedder
from lexivision.vision import PatchGridExtractor, VisualFeatureExtractor, generate_multimodal_scenes

FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "#f8fafc",
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    }
)


def main() -> int:
    print("Running LexiVision Studio multimodal benchmark suite (120 scenes: 90 train / 30 held-out test)...")
    scenes = generate_multimodal_scenes(n_scenes=120, image_size=224, seed=42)
    vis_ext = VisualFeatureExtractor(image_size=96)

    t0 = time.perf_counter()
    v_all = np.vstack([vis_ext.extract(s.image_rgb) for s in scenes])
    t_vis = time.perf_counter() - t0

    captions = [s.caption for s in scenes]
    txt_emb = SemanticTextEmbedder(latent_dim=40).fit(captions[:90])
    t_all = txt_emb.encode(captions)

    v_tr, t_tr = v_all[:90], t_all[:90]
    v_te, t_te = v_all[90:], t_all[90:]
    test_scenes = scenes[90:]

    # 1. Random Untrained Dual-Encoder Baseline
    rng = np.random.default_rng(42)
    u_rand = rng.normal(size=(len(v_te), 48))
    u_rand /= np.linalg.norm(u_rand, axis=1, keepdims=True)
    z_rand = rng.normal(size=(len(t_te), 48))
    z_rand /= np.linalg.norm(z_rand, axis=1, keepdims=True)
    m_rand = evaluate_retrieval(u_rand, z_rand)

    # 2. Regularized CCA Baseline
    t0 = time.perf_counter()
    cca = RegularizedCCA(embed_dim=32, reg_v=0.25, reg_t=0.25).fit(v_tr, t_tr)
    t_cca = time.perf_counter() - t0
    u_cca = cca.encode_image(v_te)
    z_cca = cca.encode_text(t_te)
    m_cca = evaluate_retrieval(u_cca, z_cca)

    # 3. Pure-NumPy CLIP Symmetric InfoNCE Dual-Encoder
    t0 = time.perf_counter()
    clip = CLIPContrastiveAligner(
        embed_dim=48, hidden_dim=96, init_temperature=0.07, lr=6e-3, weight_decay=0.03, epochs=180, seed=42
    ).fit(v_tr, t_tr, v_val=v_te, t_val=t_te)
    t_clip = time.perf_counter() - t0
    u_clip = clip.encode_image(v_te)
    z_clip = clip.encode_text(t_te)
    m_clip = evaluate_retrieval(u_clip, z_clip)

    # 4. Patch-Level Visual Grounding on Held-Out Scenes (60 object queries)
    patch_ext = PatchGridExtractor(extractor=vis_ext, grid_rows=5, grid_cols=5, overlap=0.35)
    grounder = VisualGrounder(aligner=clip, text_embedder=txt_emb, patch_extractor=patch_ext, spatial_weight=0.42)

    peaks_full, boxes_full, gt_boxes = [], [], []
    peaks_zero, boxes_zero = [], []
    peaks_rand, boxes_rand = [], []
    showcase_samples = []

    for idx_s, s in enumerate(test_scenes):
        # Pre-extract spatial patch grid ONCE per scene (4x faster multi-phrase grounding!)
        grid = patch_ext.extract_grid(s.image_rgb, include_global_patch_feats=True)
        img_embed = u_clip[idx_s]
        for idx_o, obj in enumerate(s.objects):
            r_full = grounder.ground(
                s.image_rgb,
                obj.phrase,
                render_overlay=(idx_s < 4 and idx_o == 0),
                patch_grid=grid,
                image_global_embed=img_embed,
            )
            r_zero = grounder.ground(
                s.image_rgb,
                f"{obj.color} {obj.shape}",
                render_overlay=False,
                patch_grid=grid,
                image_global_embed=img_embed,
            )
            peaks_full.append(r_full.peak_xy_norm)
            boxes_full.append(r_full.pred_bbox_norm)
            peaks_zero.append(r_zero.peak_xy_norm)
            boxes_zero.append(r_zero.pred_bbox_norm)
            gt_boxes.append(obj.bbox_norm)

            # Random patch baseline
            rx, ry = float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.1, 0.9))
            peaks_rand.append((rx, ry))
            boxes_rand.append((max(0.0, rx - 0.16), max(0.0, ry - 0.16), min(1.0, rx + 0.16), min(1.0, ry + 0.16)))

            if idx_s < 4 and idx_o == 0:
                showcase_samples.append((s, obj, r_full))

    gm_full = evaluate_grounding(peaks_full, boxes_full, gt_boxes)
    gm_zero = evaluate_grounding(peaks_zero, boxes_zero, gt_boxes)
    gm_rand = evaluate_grounding(peaks_rand, boxes_rand, gt_boxes)

    # --- Figure 1: Cross-Modal Retrieval Benchmark + InfoNCE Training Dynamics + Similarity Matrix ---
    fig = plt.figure(figsize=(15.5, 4.8), dpi=220)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.15, 1.05], wspace=0.30)

    ax1 = fig.add_subplot(gs[0, 0])
    metric_keys = ["r1_t2i", "r5_t2i", "r1_i2t", "r5_i2t", "mrr_t2i"]
    metric_labels = ["T2I R@1", "T2I R@5", "I2T R@1", "I2T R@5", "T2I MRR"]
    x_pos = np.arange(len(metric_keys))
    w = 0.25

    for idx_m, (name, m_obj, col) in enumerate(
        [
            ("Random Baseline", m_rand.to_dict(), "#94a3b8"),
            ("Reg-CCA (Linear)", m_cca.to_dict(), "#0d9488"),
            ("CLIP InfoNCE (MLP)", m_clip.to_dict(), "#2563eb"),
        ]
    ):
        vals = [m_obj[k] for k in metric_keys]
        bars = ax1.bar(x_pos + (idx_m - 1) * w, vals, width=w * 0.92, label=name, color=col, edgecolor="#1e293b", linewidth=0.6)
        for b in bars:
            hv = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, hv + 0.02, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(metric_labels)
    ax1.set_ylim(0, 1.28)
    ax1.set_ylabel("Score (Held-Out N = 30)")
    ax1.set_title("(a) Cross-Modal Retrieval (90 Train / 30 Test)")
    ax1.grid(axis="y")
    ax1.legend(loc="upper center", ncol=3, fontsize=7.6, facecolor="white", frameon=True)

    # Panel B: InfoNCE Loss & Recall@1 Curves
    ax2 = fig.add_subplot(gs[0, 1])
    hist = clip.history_
    l1 = ax2.plot(hist.epochs, hist.loss, color="#2563eb", linewidth=2.2, label="InfoNCE Loss")
    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Symmetric InfoNCE Loss", color="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#2563eb")
    ax2.grid(True)

    ax2b = ax2.twinx()
    l2 = ax2b.plot(hist.epochs, hist.val_r1, color="#16a34a", linewidth=2.1, label="Val Recall@1")
    l3 = ax2b.plot(hist.epochs, hist.train_r1, color="#7c3aed", linestyle="--", linewidth=1.6, label="Train Recall@1")
    ax2b.set_ylabel("Retrieval Recall@1", color="#16a34a")
    ax2b.set_ylim(0, 1.08)
    ax2b.tick_params(axis="y", labelcolor="#16a34a")
    ax2.set_title("(b) Pure-NumPy InfoNCE Training Dynamics")
    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8.2, facecolor="white")

    # Panel C: Held-out Similarity Matrix Heatmap
    ax3 = fig.add_subplot(gs[0, 2])
    sim_mat = z_clip @ u_clip.T
    im = ax3.imshow(sim_mat, cmap="viridis", aspect="auto")
    ax3.set_xlabel("Held-Out Images (0–29)")
    ax3.set_ylabel("Held-Out Captions (0–29)")
    ax3.set_title("(c) Held-Out Cosine Alignment Matrix")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity", fontsize=8.5)

    fig.subplots_adjust(left=0.05, right=0.96, top=0.90, bottom=0.14, wspace=0.32)
    fig.savefig(FIG_DIR / "retrieval_benchmark.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Visual Grounding Showcase + Quantitative Bar Ablation ---
    fig = plt.figure(figsize=(16.2, 6.4), dpi=220)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.45], hspace=0.28, wspace=0.26)

    for col_i, (scene, obj, g_res) in enumerate(showcase_samples):
        # Row 0: Original image with dashed GT box
        ax_top = fig.add_subplot(gs[0, col_i])
        ax_top.imshow(scene.image_rgb)
        h, w_img = scene.image_rgb.shape[:2]
        gx1, gy1, gx2, gy2 = obj.bbox_norm
        rect = mpatches.Rectangle(
            (gx1 * w_img, gy1 * h),
            (gx2 - gx1) * w_img,
            (gy2 - gy1) * h,
            fill=False,
            edgecolor="#4ade80",
            linewidth=2.0,
            linestyle="--",
        )
        ax_top.add_patch(rect)
        ax_top.set_title(f'GT: "{obj.color}\n{obj.shape} ({obj.quadrant})"', fontsize=8.5)
        ax_top.axis("off")

        # Row 1: Grounded Turbo Heatmap Overlay + Predicted Box
        ax_bot = fig.add_subplot(gs[1, col_i])
        ax_bot.imshow(g_res.overlay_rgb)
        ax_bot.set_title(f"Sim={g_res.global_similarity:.2f} | Peak=({g_res.peak_xy_norm[0]:.2f},{g_res.peak_xy_norm[1]:.2f})", fontsize=8.2)
        ax_bot.axis("off")

    # Right column: Quantitative Grounding Ablation (Pointing Game & IoU@0.25)
    ax_bar = fig.add_subplot(gs[:, 4])
    g_names = ["Random\nPatch", "CLIP Zero-\nSpatial Hint", "CLIP +\nSpatial Prior"]
    pt_vals = [gm_rand.pointing_acc, gm_zero.pointing_acc, gm_full.pointing_acc]
    iou_vals = [gm_rand.iou_at_25, gm_zero.iou_at_25, gm_full.iou_at_25]
    xp = np.arange(len(g_names))
    bw = 0.34
    b1 = ax_bar.bar(xp - bw / 2, pt_vals, width=bw, color="#2563eb", edgecolor="#1e293b", label="Pointing Acc")
    b2 = ax_bar.bar(xp + bw / 2, iou_vals, width=bw, color="#0d9488", edgecolor="#1e293b", label="IoU@0.25")
    for b in list(b1) + list(b2):
        hv = b.get_height()
        ax_bar.text(b.get_x() + b.get_width() / 2, hv + 0.02, f"{hv:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_bar.set_xticks(xp)
    ax_bar.set_xticklabels(g_names, fontsize=8.8)
    ax_bar.set_ylim(0, 1.15)
    ax_bar.set_ylabel("Localization Accuracy (60 Held-Out Objects)")
    ax_bar.set_title("Visual Grounding\nAblation (N=60)")
    ax_bar.grid(axis="y")
    ax_bar.legend(loc="upper left", fontsize=8.3, facecolor="white")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.08)
    fig.savefig(FIG_DIR / "grounding_showcase.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Shared Hypersphere Embedding Space PCA Projection ---
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=220)
    joint = np.vstack([u_clip, z_clip])
    pca = PCA(n_components=2, random_state=42).fit_transform(joint)
    u_2d, z_2d = pca[: len(u_clip)], pca[len(u_clip) :]

    bg_list = sorted({s.background for s in test_scenes})
    palette = plt.cm.tab10(np.linspace(0, 0.85, len(bg_list)))
    bg_color = {bg: palette[i] for i, bg in enumerate(bg_list)}

    for i, s in enumerate(test_scenes):
        ax.plot([u_2d[i, 0], z_2d[i, 0]], [u_2d[i, 1], z_2d[i, 1]], color="#cbd5e1", linewidth=0.9, zorder=1)
        ax.scatter(u_2d[i, 0], u_2d[i, 1], color=bg_color[s.background], marker="o", s=65, edgecolor="#0f172a", linewidth=0.7, zorder=3)
        ax.scatter(z_2d[i, 0], z_2d[i, 1], color=bg_color[s.background], marker="^", s=65, edgecolor="#0f172a", linewidth=0.7, zorder=3)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markersize=8, label="Image Embedding (Vision Tower)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#475569", markersize=8, label="Text Embedding (NLP Tower)"),
    ] + [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=bg_color[bg], markersize=8, label=bg.title())
        for bg in bg_list
    ]
    ax.set_xlabel("Shared Hypersphere Principal Component 1")
    ax.set_ylabel("Shared Hypersphere Principal Component 2")
    ax.set_title("CLIP InfoNCE Shared Vision-Language Embedding Space (Held-Out Pairs Linked)")
    ax.grid(True)
    ax.legend(handles=handles, loc="best", ncol=2, fontsize=8.3, facecolor="white")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "embedding_space.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "dataset": {"total_scenes": 120, "train_scenes": 90, "test_scenes": 30, "test_grounding_objects": len(gt_boxes)},
        "feature_dims": {"vision_dim": int(v_all.shape[1]), "text_dim": int(t_all.shape[1]), "bpe_merges": len(txt_emb.tokenizer.merges)},
        "runtimes_s": {
            "vision_extract_120": round(t_vis, 3),
            "reg_cca_fit": round(t_cca, 3),
            "infonce_180_epochs": round(t_clip, 3),
        },
        "retrieval_held_out": {
            "random_baseline": m_rand.to_dict(),
            "reg_cca": m_cca.to_dict(),
            "clip_infonce": m_clip.to_dict(),
        },
        "grounding_held_out": {
            "random_patch": gm_rand.to_dict(),
            "clip_zero_spatial_hint": gm_zero.to_dict(),
            "clip_with_spatial_prior": gm_full.to_dict(),
        },
        "learned_temperature": round(float(np.exp(-clip.params_["logit_scale"][0])), 4),
    }

    out_path = RES_DIR / "benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
