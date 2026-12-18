"""Image decode and letterbox resize."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


class ImageDecodeError(ValueError):
    pass


def decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes into a BGR uint8 image."""
    if not data:
        raise ImageDecodeError("empty image payload")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ImageDecodeError("payload is not a decodable image")
    return img


@dataclass(frozen=True)
class Letterbox:
    image: np.ndarray   # (H, W, 3) canvas, original content at the top-left
    scale: float        # canvas_px = original_px * scale


def letterbox(img: np.ndarray, width: int, height: int, fill: tuple[int, int, int] = (0, 0, 0)) -> Letterbox:
    """Resize so the image fits inside (width, height) keeping aspect ratio; pad right/bottom.

    Top-left placement means mapping back to the original image is just a division by ``scale``.
    """
    h, w = img.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    canvas = np.empty((height, width, 3), np.uint8)
    canvas[:] = fill
    canvas[:nh, :nw] = resized
    return Letterbox(canvas, scale)
