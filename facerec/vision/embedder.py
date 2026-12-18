"""MagFace (iResNet) embedder on OpenVINO. Returns raw norms (quality) and unit embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from facerec.cache import l2_normalize


def preprocess_crops(crops: np.ndarray, input_bgr: bool = True, scale: float = 1 / 255,
                     mean: float = 0.0, std: float = 1.0) -> np.ndarray:
    """(k, 112, 112, 3) uint8 BGR -> (k, 3, 112, 112) float32."""
    x = crops if input_bgr else crops[..., ::-1]
    x = (x.astype(np.float32) * scale - mean) / std
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


class MagFaceEmbedder:
    def __init__(self, model_path: str | Path | None = None, *, device: str = "CPU",
                 num_threads: int | None = None, input_bgr: bool = True, scale: float = 1 / 255,
                 mean: float = 0.0, std: float = 1.0, compiled=None):
        if compiled is None:
            from facerec.vision.ov import CompiledModel
            compiled = CompiledModel(model_path, device, num_threads)
        self._model = compiled
        batch = compiled.input_partial_shape[0]
        self.dynamic_batch = batch.is_dynamic
        if not self.dynamic_batch and batch.get_length() != 1:
            raise ValueError("MagFace model must have a dynamic batch or batch=1")
        self.input_bgr, self.scale, self.mean, self.std = input_bgr, scale, mean, std

    def preprocess(self, crops: np.ndarray) -> np.ndarray:
        return preprocess_crops(crops, self.input_bgr, self.scale, self.mean, self.std)

    def embed(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (unit_embeddings (k, 512), quality_norms (k,))."""
        crops = np.asarray(crops)
        if crops.ndim == 3:
            crops = crops[None]
        if len(crops) == 0:
            return np.zeros((0, 512), np.float32), np.zeros((0,), np.float32)
        x = self.preprocess(crops)
        if self.dynamic_batch:
            raw = self._model.infer(x)[0]
        else:
            raw = np.vstack([self._model.infer(x[i:i + 1])[0] for i in range(len(x))])
        raw = raw.reshape(len(x), -1).astype(np.float32)
        return l2_normalize(raw), np.linalg.norm(raw, axis=1)
