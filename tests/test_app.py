"""End-to-end integration tests for SQLite GalleryStore, StudioEngine, and threaded REST API."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import unittest
import urllib.request

import numpy as np
from PIL import Image

from lexivision.app import create_server


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _get_json(url: str) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=20) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestLexiVisionStudioApp(unittest.TestCase):
    def test_full_rest_api_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test_gallery.db"
            server = create_server(host="127.0.0.1", port=0, db_path=db_path, bootstrap_scenes=18)
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                # 1. Static UI & Status
                with urllib.request.urlopen(f"{base}/", timeout=10) as r:
                    html = r.read().decode("utf-8")
                    self.assertIn("LexiVision", html)

                code, status = _get_json(f"{base}/api/status")
                self.assertEqual(code, 200)
                self.assertEqual(status["gallery_size"], 18)

                # 2. Text-to-Image Search (Bilingual + Negation)
                code, s_res = _post_json(f"{base}/api/search", {"query": "红色圆形 左上角", "top_k": 5, "model": "infonce"})
                self.assertEqual(code, 200)
                self.assertEqual(len(s_res["results"]), 5)
                self.assertIn("top-left", s_res["parsed"]["spatial_terms"])
                first_id = s_res["results"][0]["item_id"]

                # 3. Composed Image + Text Search
                code, comp_res = _post_json(
                    f"{base}/api/search",
                    {"query": "warm sunset", "ref_item_id": first_id, "modifier_weight": 0.6, "top_k": 4},
                )
                self.assertEqual(code, 200)
                self.assertEqual(comp_res["mode"], "composed_image_text")

                # 4. Patch-Level Visual Grounding
                code, g_res = _post_json(f"{base}/api/ground", {"item_id": first_id, "query": "crimson red circle"})
                self.assertEqual(code, 200)
                self.assertTrue(g_res["overlay_data_url"].startswith("data:image/png;base64,"))
                self.assertEqual(len(g_res["score_grid"]), 5)

                # 5. Upload Custom Photo + Image-to-Text + Live Retrain
                arr = np.zeros((64, 64, 3), dtype=np.uint8)
                arr[:, :, 0] = 220
                arr[:, :, 1] = 180
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="PNG")
                b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

                code, i2t = _post_json(f"{base}/api/query-by-image", {"image_data": b64, "top_k": 4})
                self.assertEqual(code, 200)
                self.assertGreater(len(i2t["predicted_tags"]), 0)

                code, up = _post_json(
                    f"{base}/api/upload",
                    {"title": "Golden Sunset Test", "caption": "golden yellow warm sunset studio", "tags": "golden,sunset", "image_data": b64},
                )
                self.assertEqual(code, 201)
                self.assertEqual(up["gallery_size"], 19)

                code, tr = _post_json(f"{base}/api/train", {"epochs": 40, "temperature": 0.08, "embed_dim": 24})
                self.assertEqual(code, 200)
                self.assertEqual(tr["status"], "trained")
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
