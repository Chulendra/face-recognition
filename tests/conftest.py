from __future__ import annotations

import cv2
import numpy as np
import pytest

from facerec.cache import EmbeddingCache, l2_normalize
from facerec.crypto import EmbeddingCrypto, generate_key_b64
from facerec.pipeline import FacePipeline
from facerec.repository import InMemoryRepository
from facerec.service import FaceService
from facerec.sync import CacheSync
from facerec.vision.align import ARCFACE_TEMPLATE
from facerec.vision.detector import Detection

MODEL_VERSION = "test-model-v1"


def make_jpeg(color: tuple[int, int, int], size: int = 200, blur: bool = False) -> bytes:
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = color
    # a textured "face" so different colours give different crops
    cv2.circle(img, (size // 2, size // 2), size // 3, tuple(int(c) // 2 for c in color), -1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class FakeDetector:
    """One face filling the middle of the image; none if the image is pure black."""

    def detect(self, img):
        if img.max() == 0:
            return []
        h, w = img.shape[:2]
        s = min(h, w) / 112.0
        lm = ARCFACE_TEMPLATE * s
        return [Detection(np.array([0, 0, w, h], np.float32), lm.astype(np.float32), 0.99)]


class FakeEmbedder:
    """Deterministic embedding from crop colour; norm encodes 'quality' (blue channel)."""

    def embed(self, crops):
        out, norms = [], []
        for c in crops:
            seed = int(c.reshape(-1, 3).mean(axis=0).sum() * 10)
            v = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
            norms.append(float(c[..., 0].max()) / 4)   # blue 200 -> quality 50
            out.append(v)
        return l2_normalize(np.stack(out)), np.asarray(norms, np.float32)


@pytest.fixture
def crypto():
    return EmbeddingCrypto.from_spec(f"1:{generate_key_b64()},2:{generate_key_b64()}", active_version=2)


@pytest.fixture
def service(crypto):
    cache, repo = EmbeddingCache(), InMemoryRepository()
    sync = CacheSync(cache, crypto, repo, MODEL_VERSION)
    sync.start()
    pipeline = FacePipeline(FakeDetector(), FakeEmbedder(), quality_threshold=20)
    return FaceService(pipeline, cache, repo, crypto, sync, MODEL_VERSION,
                       match_threshold=0.4, enroll_quality_threshold=25)
