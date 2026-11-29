"""Zero-dependency threaded HTTP REST API & static Web UI server for LexiVision Studio."""

from __future__ import annotations

import base64
import json
import mimetypes
import pathlib
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from lexivision.app.engine import StudioEngine

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"


def _decode_data_url(data: str) -> bytes:
    if "," in data and data.startswith("data:"):
        data = data.split(",", 1)[1]
    return base64.b64decode(data)


class StudioServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], engine: StudioEngine) -> None:
        self.engine = engine
        super().__init__(server_address, _StudioHandler)


class _StudioHandler(BaseHTTPRequestHandler):
    server: StudioServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep terminal output clean

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, content_type: str, cache: str = "no-store") -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 20 * 1024 * 1024:
            raise ValueError("Payload exceeds 20 MB limit.")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            if path == "/api/status":
                self._send_json(self.server.engine.status())
                return

            if path == "/api/items":
                self._send_json({"items": self.server.engine.list_items()})
                return

            if path.startswith("/api/image/"):
                item_id = urllib.parse.unquote(path[len("/api/image/") :])
                png = self.server.engine.store.get_image_png(item_id)
                if png is None:
                    self._send_json({"error": "Image not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(png, "image/png", cache="public, max-age=300")
                return

            # Static UI serving
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            candidate = (STATIC_DIR / rel).resolve()
            if not str(candidate).startswith(str(STATIC_DIR.resolve())) or not candidate.is_file():
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(candidate))
            self._send_bytes(candidate.read_bytes(), ctype or "application/octet-stream")
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        try:
            body = self._read_json()

            if path == "/api/search":
                query = str(body.get("query", "")).strip()
                if not query:
                    self._send_json({"error": "Query cannot be empty"}, HTTPStatus.BAD_REQUEST)
                    return
                res = self.server.engine.search_text(
                    query=query,
                    top_k=int(body.get("top_k", 12)),
                    model=str(body.get("model", "infonce")),
                    ref_item_id=body.get("ref_item_id") or None,
                    modifier_weight=float(body.get("modifier_weight", 0.55)),
                )
                self._send_json(res)
                return

            if path == "/api/ground":
                item_id = str(body.get("item_id", "")).strip()
                query = str(body.get("query", "")).strip()
                if not item_id or not query:
                    self._send_json({"error": "Both item_id and query are required"}, HTTPStatus.BAD_REQUEST)
                    return
                res = self.server.engine.ground_item(item_id=item_id, query=query)
                self._send_json(res)
                return

            if path == "/api/upload":
                img_b64 = str(body.get("image_data", ""))
                if not img_b64:
                    self._send_json({"error": "Missing image_data"}, HTTPStatus.BAD_REQUEST)
                    return
                img_bytes = _decode_data_url(img_b64)
                tags_raw = body.get("tags", [])
                tags = [t.strip() for t in tags_raw.split(",")] if isinstance(tags_raw, str) else list(tags_raw)
                res = self.server.engine.add_image(
                    title=str(body.get("title", "Custom Image")),
                    caption=str(body.get("caption", "")),
                    image_bytes=img_bytes,
                    tags=tags,
                )
                self._send_json(res, HTTPStatus.CREATED)
                return

            if path == "/api/query-by-image":
                img_b64 = str(body.get("image_data", ""))
                if not img_b64:
                    self._send_json({"error": "Missing image_data"}, HTTPStatus.BAD_REQUEST)
                    return
                res = self.server.engine.query_by_image(
                    image_bytes=_decode_data_url(img_b64),
                    top_k=int(body.get("top_k", 8)),
                )
                self._send_json(res)
                return

            if path == "/api/train":
                res = self.server.engine.retrain(
                    epochs=int(body.get("epochs", 140)),
                    lr=float(body.get("lr", 0.006)),
                    temperature=float(body.get("temperature", 0.07)),
                    embed_dim=int(body.get("embed_dim", 48)),
                    weight_decay=float(body.get("weight_decay", 0.02)),
                )
                self._send_json({"status": "trained", "metrics": res})
                return

            self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self) -> None:  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/items/"):
            item_id = urllib.parse.unquote(path[len("/api/items/") :])
            ok = self.server.engine.delete_item(item_id)
            if not ok:
                self._send_json({"error": "Item not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json({"deleted": item_id})
            return
        self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: str | pathlib.Path = "data/studio_gallery.db",
    bootstrap_scenes: int = 48,
) -> StudioServer:
    engine = StudioEngine(db_path=db_path, bootstrap_scenes=bootstrap_scenes)
    return StudioServer((host, int(port)), engine)


def run_studio(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: str | pathlib.Path = "data/studio_gallery.db",
    open_browser: bool = True,
) -> None:
    server = create_server(host=host, port=port, db_path=db_path)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"LexiVision Studio running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down LexiVision Studio...")
    finally:
        server.server_close()
