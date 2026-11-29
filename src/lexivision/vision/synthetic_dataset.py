"""Procedural high-contrast multimodal vision-language scene generator with exact GT bounding boxes.

Produces visually rich synthetic gallery scenes combining distinct atmospheric backgrounds,
colored geometric objects, surface textures, and explicit spatial quadrants so both
cross-modal retrieval (Recall@K) and visual grounding (Pointing Game & IoU) can be
evaluated rigorously and reproducibly without downloading multi-GB external datasets.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

COLOR_PALETTE: dict[str, tuple[int, int, int]] = {
    "crimson red": (225, 48, 62),
    "cobalt blue": (42, 118, 240),
    "emerald green": (34, 195, 112),
    "golden yellow": (245, 198, 42),
    "violet purple": (158, 72, 238),
    "bright orange": (246, 126, 36),
    "cyan teal": (28, 206, 214),
}

BACKGROUNDS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], str]] = {
    "dark night": ((14, 20, 44), (32, 46, 86), "dark moody night sky"),
    "warm sunset": ((140, 58, 42), (236, 152, 82), "warm glowing sunset"),
    "cool ocean": ((18, 64, 96), (74, 154, 188), "cool misty ocean"),
    "deep forest": ((16, 48, 36), (48, 104, 72), "deep emerald forest"),
    "light studio": ((214, 220, 232), (242, 245, 250), "bright minimalist studio"),
    "desert sand": ((176, 146, 108), (226, 204, 168), "warm desert sand"),
}

SHAPES = ("circle", "square", "triangle", "diamond", "ring", "star")
TEXTURES = ("smooth solid", "horizontal stripes", "vertical stripes", "checkerboard")
QUADRANTS: dict[str, tuple[float, float]] = {
    "top-left": (0.27, 0.27),
    "top-right": (0.73, 0.27),
    "bottom-left": (0.27, 0.73),
    "bottom-right": (0.73, 0.73),
}


@dataclass(frozen=True)
class SceneObject:
    color: str
    shape: str
    texture: str
    quadrant: str
    bbox_norm: tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0, 1]

    @property
    def phrase(self) -> str:
        return f"{self.color} {self.shape} with {self.texture} texture in the {self.quadrant}"


@dataclass(frozen=True)
class SyntheticScene:
    scene_id: str
    image_rgb: np.ndarray
    caption: str
    tags: tuple[str, ...]
    background: str
    objects: tuple[SceneObject, ...]


def _make_gradient_bg(size: int, top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int], rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    top = np.array(top_rgb, dtype=np.float32)[None, None, :]
    bot = np.array(bot_rgb, dtype=np.float32)[None, None, :]
    img = (1.0 - t) * top + t * bot
    # Subtle film grain for realistic spectral profile
    noise = rng.normal(0.0, 2.5, size=(size, size, 3)).astype(np.float32)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def _shape_mask(size: int, shape: str, cx: int, cy: int, rad: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    if shape == "circle":
        cv2.circle(mask, (cx, cy), rad, 255, thickness=-1, lineType=cv2.LINE_AA)
    elif shape == "square":
        cv2.rectangle(mask, (cx - rad, cy - rad), (cx + rad, cy + rad), 255, thickness=-1)
    elif shape == "triangle":
        pts = np.array(
            [[cx, cy - rad], [cx - int(rad * 1.05), cy + rad], [cx + int(rad * 1.05), cy + rad]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_AA)
    elif shape == "diamond":
        pts = np.array(
            [[cx, cy - rad], [cx + rad, cy], [cx, cy + rad], [cx - rad, cy]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_AA)
    elif shape == "ring":
        cv2.circle(mask, (cx, cy), rad, 255, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(mask, (cx, cy), max(6, int(rad * 0.52)), 0, thickness=-1, lineType=cv2.LINE_AA)
    elif shape == "star":
        pts_list: list[list[int]] = []
        for k in range(10):
            angle = -np.pi / 2.0 + k * np.pi / 5.0
            r_k = rad if k % 2 == 0 else int(rad * 0.46)
            pts_list.append([int(cx + r_k * np.cos(angle)), int(cy + r_k * np.sin(angle))])
        cv2.fillPoly(mask, [np.array(pts_list, dtype=np.int32)], 255, lineType=cv2.LINE_AA)
    return mask


def _apply_texture_layer(size: int, base_rgb: tuple[int, int, int], texture: str) -> np.ndarray:
    layer = np.zeros((size, size, 3), dtype=np.float32)
    layer[:, :, 0], layer[:, :, 1], layer[:, :, 2] = base_rgb
    yy, xx = np.mgrid[:size, :size]

    if texture == "horizontal stripes":
        stripe = ((yy // 8) % 2 == 0).astype(np.float32)[:, :, None]
        layer = layer * (0.62 + 0.38 * stripe) + 28.0 * (1.0 - stripe)
    elif texture == "vertical stripes":
        stripe = ((xx // 8) % 2 == 0).astype(np.float32)[:, :, None]
        layer = layer * (0.62 + 0.38 * stripe) + 28.0 * (1.0 - stripe)
    elif texture == "checkerboard":
        chk = (((xx // 10) + (yy // 10)) % 2 == 0).astype(np.float32)[:, :, None]
        layer = layer * (0.58 + 0.42 * chk) + 35.0 * (1.0 - chk)
    else:
        # Smooth radial lighting sheen
        sheen = 1.0 - 0.18 * ((yy / size) - 0.5)
        layer = layer * sheen[:, :, None]

    return np.clip(layer, 0, 255).astype(np.uint8)


def generate_multimodal_scenes(
    n_scenes: int = 48,
    image_size: int = 256,
    seed: int = 42,
) -> list[SyntheticScene]:
    """Generate a reproducible multimodal benchmark gallery with captions and GT object boxes."""
    rng = np.random.default_rng(seed)
    bg_names = list(BACKGROUNDS.keys())
    color_names = list(COLOR_PALETTE.keys())
    quad_names = list(QUADRANTS.keys())

    scenes: list[SyntheticScene] = []
    for idx in range(n_scenes):
        bg_key = bg_names[idx % len(bg_names)]
        top_rgb, bot_rgb, bg_desc = BACKGROUNDS[bg_key]
        canvas = _make_gradient_bg(image_size, top_rgb, bot_rgb, rng)

        # Place 2 distinct non-overlapping objects in separate quadrants for challenging grounding
        chosen_quads = rng.choice(quad_names, size=2, replace=False)
        # Filter colors that contrast cleanly with background
        bg_lum = 0.5 * (sum(top_rgb) + sum(bot_rgb)) / 3.0
        chosen_colors = rng.choice(color_names, size=2, replace=False)
        chosen_shapes = rng.choice(SHAPES, size=2, replace=False)
        chosen_textures = rng.choice(TEXTURES, size=2, replace=True)

        objs: list[SceneObject] = []
        for q_name, c_name, s_name, t_name in zip(chosen_quads, chosen_colors, chosen_shapes, chosen_textures):
            qcx, qcy = QUADRANTS[str(q_name)]
            cx = int((qcx + rng.uniform(-0.04, 0.04)) * image_size)
            cy = int((qcy + rng.uniform(-0.04, 0.04)) * image_size)
            rad = int(rng.uniform(0.14, 0.18) * image_size)

            mask = _shape_mask(image_size, str(s_name), cx, cy, rad)
            # Soft drop shadow
            shadow_mask = np.roll(np.roll(mask, 5, axis=0), 5, axis=1)
            shadow_alpha = (cv2.GaussianBlur(shadow_mask, (11, 11), 0).astype(np.float32) / 255.0) * 0.35
            canvas = np.clip(canvas.astype(np.float32) * (1.0 - shadow_alpha[:, :, None]), 0, 255).astype(np.uint8)

            tex_layer = _apply_texture_layer(image_size, COLOR_PALETTE[str(c_name)], str(t_name))
            alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
            canvas = np.clip((1.0 - alpha) * canvas.astype(np.float32) + alpha * tex_layer.astype(np.float32), 0, 255).astype(np.uint8)

            # Crisp rim highlight
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rim_col = (245, 248, 255) if bg_lum < 150 else (40, 48, 64)
            cv2.drawContours(canvas, contours, -1, rim_col, thickness=2, lineType=cv2.LINE_AA)

            ys, xs = np.nonzero(mask > 20)
            x1, y1 = float(np.min(xs) / image_size), float(np.min(ys) / image_size)
            x2, y2 = float(np.max(xs) / image_size), float(np.max(ys) / image_size)
            objs.append(
                SceneObject(
                    color=str(c_name),
                    shape=str(s_name),
                    texture=str(t_name),
                    quadrant=str(q_name),
                    bbox_norm=(x1, y1, x2, y2),
                )
            )

        caption = f"A {objs[0].phrase} and a {objs[1].phrase} over a {bg_desc} background."
        tags = (
            bg_key,
            objs[0].color,
            objs[0].shape,
            objs[0].texture,
            objs[0].quadrant,
            objs[1].color,
            objs[1].shape,
            objs[1].texture,
            objs[1].quadrant,
        )
        scenes.append(
            SyntheticScene(
                scene_id=f"scene_{idx:03d}",
                image_rgb=canvas,
                caption=caption,
                tags=tags,
                background=bg_key,
                objects=tuple(objs),
            )
        )
    return scenes
