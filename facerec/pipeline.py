"""decode -> letterbox -> RetinaFace -> NMS -> 5-point align -> batched MagFace -> quality gate -> L2 norm."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from facerec.vision.align import align_face
from facerec.vision.detector import Detection
from facerec.vision.preprocess import decode_image


class Detector(Protocol):
    def detect(self, img: np.ndarray) -> list[Detection]: ...


class Embedder(Protocol):
    def embed(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass
class Face:
    detection: Detection
    embedding: np.ndarray      # (512,) unit vector
    quality: float             # raw MagFace norm ||e||_2
    passes_quality: bool


@dataclass
class PipelineResult:
    faces: list[Face]
    image_shape: tuple[int, int]
    timings_ms: dict[str, float] = field(default_factory=dict)


class _Timer:
    def __init__(self) -> None:
        self.t = time.perf_counter()
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.marks[name] = round((now - self.t) * 1000, 2)
        self.t = now


class FacePipeline:
    def __init__(self, detector: Detector, embedder: Embedder, quality_threshold: float):
        self.detector = detector
        self.embedder = embedder
        self.quality_threshold = quality_threshold

    def run(self, image_bytes: bytes) -> PipelineResult:
        timer = _Timer()
        img = decode_image(image_bytes)
        timer.mark("decode_ms")
        return self.run_image(img, timer)

    def run_image(self, img: np.ndarray, timer: _Timer | None = None) -> PipelineResult:
        timer = timer or _Timer()
        detections = self.detector.detect(img)
        timer.mark("detect_ms")
        if not detections:
            timer.marks.setdefault("align_ms", 0.0)
            timer.marks.setdefault("embed_ms", 0.0)
            return PipelineResult([], img.shape[:2], timer.marks)
        if any(d.landmarks is None for d in detections):
            raise RuntimeError("detector returned faces without landmarks; alignment is impossible")
        crops = np.stack([align_face(img, d.landmarks) for d in detections])
        timer.mark("align_ms")
        embeddings, norms = self.embedder.embed(crops)   # one batched call for all faces
        timer.mark("embed_ms")
        faces = [
            Face(d, embeddings[i], float(norms[i]), bool(norms[i] >= self.quality_threshold))
            for i, d in enumerate(detections)
        ]
        return PipelineResult(faces, img.shape[:2], timer.marks)
