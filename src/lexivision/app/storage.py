"""SQLite-backed multimodal image-text gallery persistence store."""

from __future__ import annotations

import json
import pathlib
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GalleryItem:
    item_id: str
    title: str
    caption: str
    tags: tuple[str, ...]
    source: str
    created_at: float
    image_png: bytes
    vision_feat: np.ndarray


class GalleryStore:
    """Persistent SQLite storage for gallery images, captions, tags, and cached CV features."""

    def __init__(self, db_path: str | pathlib.Path) -> None:
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS items (
                    item_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    image_png BLOB NOT NULL,
                    vision_feat BLOB NOT NULL
                )
                """
            )
            conn.commit()

    def count(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM items").fetchone()
            return int(row["c"]) if row else 0

    def upsert(
        self,
        item_id: str,
        title: str,
        caption: str,
        tags: tuple[str, ...] | list[str],
        source: str,
        image_png: bytes,
        vision_feat: np.ndarray,
    ) -> None:
        feat_bytes = np.asarray(vision_feat, dtype=np.float64).tobytes()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO items (item_id, title, caption, tags_json, source, created_at, image_png, vision_feat)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    title = excluded.title,
                    caption = excluded.caption,
                    tags_json = excluded.tags_json,
                    source = excluded.source,
                    image_png = excluded.image_png,
                    vision_feat = excluded.vision_feat
                """,
                (
                    item_id,
                    title,
                    caption,
                    json.dumps(list(tags)),
                    source,
                    time.time(),
                    sqlite3.Binary(image_png),
                    sqlite3.Binary(feat_bytes),
                ),
            )
            conn.commit()

    def list_all(self) -> list[GalleryItem]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM items ORDER BY created_at DESC, item_id ASC").fetchall()
        items: list[GalleryItem] = []
        for r in rows:
            items.append(
                GalleryItem(
                    item_id=str(r["item_id"]),
                    title=str(r["title"]),
                    caption=str(r["caption"]),
                    tags=tuple(json.loads(r["tags_json"])),
                    source=str(r["source"]),
                    created_at=float(r["created_at"]),
                    image_png=bytes(r["image_png"]),
                    vision_feat=np.frombuffer(r["vision_feat"], dtype=np.float64).copy(),
                )
            )
        return items

    def get_image_png(self, item_id: str) -> bytes | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT image_png FROM items WHERE item_id = ?", (item_id,)).fetchone()
            return bytes(row["image_png"]) if row else None

    def get_item(self, item_id: str) -> GalleryItem | None:
        with closing(self._connect()) as conn:
            r = conn.execute("SELECT * FROM items WHERE item_id = ?", (item_id,)).fetchone()
        if r is None:
            return None
        return GalleryItem(
            item_id=str(r["item_id"]),
            title=str(r["title"]),
            caption=str(r["caption"]),
            tags=tuple(json.loads(r["tags_json"])),
            source=str(r["source"]),
            created_at=float(r["created_at"]),
            image_png=bytes(r["image_png"]),
            vision_feat=np.frombuffer(r["vision_feat"], dtype=np.float64).copy(),
        )

    def delete(self, item_id: str) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM items WHERE item_id = ?", (item_id,))
            conn.commit()
            return cur.rowcount > 0
