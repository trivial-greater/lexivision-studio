"""Thread-safe StudioEngine orchestrating CV extraction, NLP embedding, InfoNCE/CCA training & Grounding."""

from __future__ import annotations

import base64
import io
import pathlib
import threading
import time
import uuid
from typing import Any

import numpy as np
from PIL import Image

from lexivision.app.storage import GalleryItem, GalleryStore
from lexivision.multimodal import (
    CLIPContrastiveAligner,
    RegularizedCCA,
    VisualGrounder,
    evaluate_retrieval,
)
from lexivision.nlp import SemanticTextEmbedder
from lexivision.vision import (
    PatchGridExtractor,
    VisualFeatureExtractor,
    generate_multimodal_scenes,
    load_rgb_image,
)


def _rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


class StudioEngine:
    """Core application engine backing LexiVision Studio REST endpoints and desktop UI."""

    def __init__(
        self,
        db_path: str | pathlib.Path = "data/studio_gallery.db",
        bootstrap_scenes: int = 48,
        seed: int = 42,
    ) -> None:
        self.store = GalleryStore(db_path)
        self.bootstrap_scenes = int(bootstrap_scenes)
        self.seed = int(seed)
        self._lock = threading.RLock()

        self.vis_ext = VisualFeatureExtractor(image_size=128)
        self.patch_ext = PatchGridExtractor(extractor=self.vis_ext, grid_rows=5, grid_cols=5, overlap=0.35)
        self.txt_emb = SemanticTextEmbedder(latent_dim=40)
        self.aligner = CLIPContrastiveAligner(embed_dim=48, hidden_dim=96, epochs=150, lr=6e-3, weight_decay=0.02, seed=seed)
        self.cca = RegularizedCCA(embed_dim=32, reg_v=0.25, reg_t=0.25)
        self.grounder: VisualGrounder | None = None

        self._items: list[GalleryItem] = []
        self._item_index: dict[str, int] = {}
        self._v_raw: np.ndarray = np.empty((0, 0))
        self._t_raw: np.ndarray = np.empty((0, 0))
        self._u_clip: np.ndarray = np.empty((0, 0))
        self._z_clip: np.ndarray = np.empty((0, 0))
        self._u_cca: np.ndarray = np.empty((0, 0))
        self._z_cca: np.ndarray = np.empty((0, 0))
        self._last_metrics: dict[str, Any] = {}
        self._last_train_duration: float = 0.0

        self._initialize()

    def _initialize(self) -> None:
        with self._lock:
            if self.store.count() == 0 and self.bootstrap_scenes > 0:
                scenes = generate_multimodal_scenes(n_scenes=self.bootstrap_scenes, image_size=256, seed=self.seed)
                for s in scenes:
                    feat = self.vis_ext.extract(s.image_rgb)
                    png = _rgb_to_png_bytes(s.image_rgb)
                    self.store.upsert(
                        item_id=s.scene_id,
                        title=f"Scene #{s.scene_id.split('_')[-1]} · {s.background.title()}",
                        caption=s.caption,
                        tags=s.tags,
                        source="synthetic_benchmark",
                        image_png=png,
                        vision_feat=feat,
                    )
            self.retrain(epochs=140, lr=0.006, temperature=0.07, embed_dim=48, weight_decay=0.02)

    def _reload_cache(self) -> None:
        self._items = self.store.list_all()
        self._item_index = {it.item_id: i for i, it in enumerate(self._items)}
        if not self._items:
            return
        self._v_raw = np.vstack([it.vision_feat for it in self._items])
        captions = [it.caption for it in self._items]
        self._t_raw = self.txt_emb.encode(captions)
        self._u_clip = self.aligner.encode_image(self._v_raw)
        self._z_clip = self.aligner.encode_text(self._t_raw)
        self._u_cca = self.cca.encode_image(self._v_raw)
        self._z_cca = self.cca.encode_text(self._t_raw)

    def retrain(
        self,
        epochs: int = 140,
        lr: float = 0.006,
        temperature: float = 0.07,
        embed_dim: int = 48,
        weight_decay: float = 0.02,
    ) -> dict[str, Any]:
        """Fit NLP embedder + CLIP InfoNCE dual-encoder + Reg-CCA on current gallery."""
        with self._lock:
            t0 = time.perf_counter()
            items = self.store.list_all()
            if len(items) < 2:
                raise ValueError("Need at least 2 gallery items to train cross-modal alignment.")

            v_all = np.vstack([it.vision_feat for it in items])
            captions = [it.caption for it in items]

            self.txt_emb = SemanticTextEmbedder(latent_dim=min(40, max(8, len(items) // 2))).fit(captions)
            t_all = self.txt_emb.encode(captions)

            # Hold out 20% slice to report honest generalization metrics alongside full fit
            n = len(items)
            split = max(2, int(n * 0.8))
            val_aligner = CLIPContrastiveAligner(
                embed_dim=int(embed_dim),
                hidden_dim=max(48, int(embed_dim) * 2),
                init_temperature=float(temperature),
                lr=float(lr),
                weight_decay=float(weight_decay),
                epochs=int(epochs),
                seed=self.seed,
            ).fit(v_all[:split], t_all[:split], v_val=v_all[split:] if n - split >= 2 else None, t_val=t_all[split:] if n - split >= 2 else None)

            val_metrics_clip = (
                evaluate_retrieval(val_aligner.encode_image(v_all[split:]), val_aligner.encode_text(t_all[split:])).to_dict()
                if n - split >= 2
                else evaluate_retrieval(val_aligner.encode_image(v_all), val_aligner.encode_text(t_all)).to_dict()
            )

            # Fit production aligners on full gallery for best search & grounding quality
            self.aligner = CLIPContrastiveAligner(
                embed_dim=int(embed_dim),
                hidden_dim=max(48, int(embed_dim) * 2),
                init_temperature=float(temperature),
                lr=float(lr),
                weight_decay=float(weight_decay),
                epochs=int(epochs),
                seed=self.seed,
            ).fit(v_all, t_all)

            self.cca = RegularizedCCA(embed_dim=min(32, int(embed_dim), n - 1), reg_v=0.25, reg_t=0.25).fit(v_all, t_all)
            self.grounder = VisualGrounder(aligner=self.aligner, text_embedder=self.txt_emb, patch_extractor=self.patch_ext)
            self._reload_cache()

            full_clip = evaluate_retrieval(self._u_clip, self._z_clip).to_dict()
            full_cca = evaluate_retrieval(self._u_cca, self._z_cca).to_dict()
            self._last_train_duration = round(time.perf_counter() - t0, 3)

            # Preserve validation curve from split run while displaying full-gallery alignment stats
            self._last_metrics = {
                "gallery_size": n,
                "train_duration_s": self._last_train_duration,
                "vision_dim": int(v_all.shape[1]),
                "text_dim": int(t_all.shape[1]),
                "embed_dim": int(embed_dim),
                "learned_temperature": round(float(np.exp(-self.aligner.params_["logit_scale"][0])), 4),
                "infonce_full": full_clip,
                "infonce_val": val_metrics_clip,
                "cca_full": full_cca,
                "history": {
                    "epochs": val_aligner.history_.epochs,
                    "loss": [round(x, 4) for x in val_aligner.history_.loss],
                    "train_r1": [round(x, 4) for x in val_aligner.history_.train_r1],
                    "val_r1": [round(x, 4) for x in val_aligner.history_.val_r1],
                    "temperature": [round(x, 4) for x in val_aligner.history_.temperature],
                },
            }
            return self._last_metrics

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "name": "LexiVision Studio",
                "version": "0.1.0",
                "gallery_size": len(self._items),
                "bpe_merges": len(self.txt_emb.tokenizer.merges),
                "vocab_size": len(self.txt_emb.vocab_),
                "metrics": self._last_metrics,
            }

    def list_items(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "item_id": it.item_id,
                    "title": it.title,
                    "caption": it.caption,
                    "tags": list(it.tags),
                    "source": it.source,
                    "image_url": f"/api/image/{it.item_id}",
                }
                for it in self._items
            ]

    def search_text(
        self,
        query: str,
        top_k: int = 12,
        model: str = "infonce",
        ref_item_id: str | None = None,
        modifier_weight: float = 0.55,
    ) -> dict[str, Any]:
        """Cross-modal Text->Image or Composed (Image + Text Modifier) retrieval."""
        with self._lock:
            if not self._items:
                return {"results": [], "parsed": {}, "token_contributions": []}

            q_raw, parsed = self.txt_emb.encode_query(query)
            if model == "cca":
                q_vec = self.cca.encode_text(q_raw)
                img_mat = self._u_cca
            else:
                q_vec = self.aligner.encode_text(q_raw)
                img_mat = self._u_clip

            mode = "text_to_image"
            if ref_item_id and ref_item_id in self._item_index:
                ref_idx = self._item_index[ref_item_id]
                ref_vec = img_mat[ref_idx]
                w = float(np.clip(modifier_weight, 0.0, 1.0))
                fused = (1.0 - w) * ref_vec + w * q_vec
                q_vec = fused / max(float(np.linalg.norm(fused)), 1e-8)
                mode = "composed_image_text"

            sims = img_mat @ q_vec
            order = np.argsort(-sims)[: max(1, min(int(top_k), len(self._items)))]

            results = []
            for rank, idx in enumerate(order, start=1):
                it = self._items[int(idx)]
                results.append(
                    {
                        "rank": rank,
                        "item_id": it.item_id,
                        "title": it.title,
                        "caption": it.caption,
                        "tags": list(it.tags),
                        "source": it.source,
                        "score": round(float(sims[int(idx)]), 4),
                        "image_url": f"/api/image/{it.item_id}",
                    }
                )

            top_contribs: list[dict[str, Any]] = []
            if results and self.grounder is not None and model == "infonce":
                top_idx = int(order[0])
                pairs = self.grounder.token_attributions(self._u_clip[top_idx], query)
                top_contribs = [{"token": tok, "weight": val} for tok, val in pairs]

            return {
                "mode": mode,
                "model": model,
                "query": query,
                "parsed": {
                    "normalized": parsed.normalized_query,
                    "positive_terms": list(parsed.positive_terms),
                    "negative_terms": list(parsed.negative_terms),
                    "spatial_terms": list(parsed.spatial_terms),
                    "concepts": list(parsed.detected_concepts),
                },
                "token_contributions": top_contribs,
                "results": results,
            }

    def query_by_image(self, image_bytes: bytes, top_k: int = 8) -> dict[str, Any]:
        """Image->Text auto-tagging & visually similar image retrieval for any uploaded photo."""
        with self._lock:
            rgb = load_rgb_image(image_bytes)
            v_feat = self.vis_ext.extract(rgb)
            u_q = self.aligner.encode_image(v_feat)

            # Match against caption text embeddings (Image -> Text)
            text_sims = self._z_clip @ u_q
            img_sims = self._u_clip @ u_q
            fused_sims = 0.55 * text_sims + 0.45 * img_sims
            order = np.argsort(-fused_sims)[: max(1, min(int(top_k), len(self._items)))]

            # Aggregate top predicted semantic tags from nearest text neighbors
            tag_scores: dict[str, float] = {}
            for idx in order[:5]:
                w = max(0.0, float(text_sims[int(idx)]))
                for tg in self._items[int(idx)].tags:
                    tag_scores[tg] = tag_scores.get(tg, 0.0) + w
            top_tags = [
                {"tag": k, "confidence": round(v / max(sum(tag_scores.values()), 1e-8), 3)}
                for k, v in sorted(tag_scores.items(), key=lambda kv: kv[1], reverse=True)[:6]
            ]

            matches = [
                {
                    "rank": rank,
                    "item_id": self._items[int(idx)].item_id,
                    "title": self._items[int(idx)].title,
                    "caption": self._items[int(idx)].caption,
                    "score": round(float(fused_sims[int(idx)]), 4),
                    "text_sim": round(float(text_sims[int(idx)]), 4),
                    "image_url": f"/api/image/{self._items[int(idx)].item_id}",
                }
                for rank, idx in enumerate(order, start=1)
            ]
            return {
                "predicted_tags": top_tags,
                "suggested_caption": matches[0]["caption"] if matches else "",
                "results": matches,
            }

    def add_image(self, title: str, caption: str, image_bytes: bytes, tags: list[str] | None = None) -> dict[str, Any]:
        """Index a newly uploaded user image into SQLite and live cross-modal matrices."""
        with self._lock:
            rgb = load_rgb_image(image_bytes)
            # Resize overly large photos cleanly for fast interactive rendering while keeping crisp detail
            max_side = 512
            h, w = rgb.shape[:2]
            if max(h, w) > max_side:
                scale = max_side / max(h, w)
                pil = Image.fromarray(rgb).resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.LANCZOS)
                rgb = np.array(pil, dtype=np.uint8)

            feat = self.vis_ext.extract(rgb)
            png = _rgb_to_png_bytes(rgb)
            item_id = f"upload_{uuid.uuid4().hex[:8]}"
            clean_caption = caption.strip() or title.strip() or "uploaded custom image"
            clean_tags = tuple(t.strip() for t in (tags or []) if t.strip()) or ("custom upload",)

            self.store.upsert(
                item_id=item_id,
                title=title.strip() or item_id,
                caption=clean_caption,
                tags=clean_tags,
                source="user_upload",
                image_png=png,
                vision_feat=feat,
            )
            self._reload_cache()
            return {
                "item_id": item_id,
                "title": title.strip() or item_id,
                "caption": clean_caption,
                "tags": list(clean_tags),
                "image_url": f"/api/image/{item_id}",
                "gallery_size": len(self._items),
            }

    def delete_item(self, item_id: str) -> bool:
        with self._lock:
            removed = self.store.delete(item_id)
            if removed:
                self._reload_cache()
            return removed

    def ground_item(self, item_id: str, query: str) -> dict[str, Any]:
        """Run patch-level Cross-Modal Visual Grounding on an indexed image and return overlay + attribution."""
        with self._lock:
            if self.grounder is None:
                raise RuntimeError("Grounder not initialized.")
            item = self.store.get_item(item_id)
            if item is None:
                raise KeyError(f"Unknown item_id '{item_id}'.")

            rgb = load_rgb_image(item.image_png)
            res = self.grounder.ground(rgb, query, render_overlay=True)
            overlay_b64 = base64.b64encode(_rgb_to_png_bytes(res.overlay_rgb)).decode("ascii")

            return {
                "item_id": item_id,
                "title": item.title,
                "caption": item.caption,
                "query": query,
                "global_similarity": round(res.global_similarity, 4),
                "peak_xy_norm": [round(res.peak_xy_norm[0], 4), round(res.peak_xy_norm[1], 4)],
                "pred_bbox_norm": [round(v, 4) for v in res.pred_bbox_norm],
                "score_grid": [[round(float(c), 4) for c in row] for row in res.score_grid],
                "token_contributions": [{"token": t, "weight": w} for t, w in res.token_contributions],
                "parsed": {
                    "normalized": res.parsed.normalized_query,
                    "positive_terms": list(res.parsed.positive_terms),
                    "negative_terms": list(res.parsed.negative_terms),
                    "spatial_terms": list(res.parsed.spatial_terms),
                    "concepts": list(res.parsed.detected_concepts),
                },
                "overlay_data_url": f"data:image/png;base64,{overlay_b64}",
                "original_url": f"/api/image/{item_id}",
            }
