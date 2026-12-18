"""Business operations: recognize, enroll, delete. Framework-agnostic and fully synchronous."""

from __future__ import annotations

import json
import logging
import re
import time

import numpy as np

from facerec.cache import EmbeddingCache, l2_normalize
from facerec.crypto import EmbeddingCrypto
from facerec.pipeline import Face, FacePipeline
from facerec.repository import FaceRecord, FaceRepository
from facerec.sync import CacheSync

log = logging.getLogger("facerec.requests")
PERSON_ID_RE = re.compile(r"^[A-Za-z0-9_.@:\-]{1,128}$")
AMBIGUOUS_FACE_AREA_RATIO = 0.5   # reject enrollment if 2nd-largest face >= 50% of the largest's area


class EnrollmentError(ValueError):
    pass


def _face_json(face: Face, match) -> dict:
    d = face.detection
    return {
        "box": [round(float(v), 1) for v in d.box],
        "det_score": round(d.score, 4),
        "quality": round(face.quality, 2),
        "passes_quality": face.passes_quality,
        "match": None if match is None else {"person_id": match.person_id, "similarity": round(match.similarity, 4)},
    }


class FaceService:
    def __init__(self, pipeline: FacePipeline, cache: EmbeddingCache, repo: FaceRepository,
                 crypto: EmbeddingCrypto, sync: CacheSync, model_version: str,
                 match_threshold: float, enroll_quality_threshold: float):
        self.pipeline, self.cache, self.repo, self.crypto, self.sync = pipeline, cache, repo, crypto, sync
        self.model_version = model_version
        self.match_threshold = match_threshold
        self.enroll_quality_threshold = enroll_quality_threshold

    # ---- recognize ----------------------------------------------------------------------
    def recognize(self, image_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        result = self.pipeline.run(image_bytes)
        t_search = time.perf_counter()
        good = [i for i, f in enumerate(result.faces) if f.passes_quality]
        matches: list = [None] * len(result.faces)
        if good:
            found = self.cache.search(np.stack([result.faces[i].embedding for i in good]), self.match_threshold)
            for i, m in zip(good, found):
                matches[i] = m
        timings = dict(result.timings_ms)
        timings["search_ms"] = round((time.perf_counter() - t_search) * 1000, 3)
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        faces = [_face_json(f, m) for f, m in zip(result.faces, matches)]
        # Structured per-stage log line. Never log embeddings or image data.
        log.info(json.dumps({"event": "recognize", "faces": len(faces),
                             "matched": sum(m is not None for m in matches),
                             "low_quality": len(faces) - len(good), **timings}))
        return {"faces": faces, "image_size": list(result.image_shape[::-1]), "timings_ms": timings}

    # ---- enroll -------------------------------------------------------------------------
    def enroll(self, person_id: str, images: list[bytes]) -> dict:
        if not PERSON_ID_RE.match(person_id):
            raise EnrollmentError("person_id must be 1-128 chars of letters, digits, _ . @ : -")
        if not images:
            raise EnrollmentError("at least one image is required")
        vecs, qualities = [], []
        for idx, data in enumerate(images):
            faces = self.pipeline.run(data).faces
            if not faces:
                raise EnrollmentError(f"image {idx}: no face detected")
            faces = sorted(faces, key=lambda f: f.detection.area, reverse=True)
            # The subject must be unambiguous: a second face of comparable size could be the one
            # enrolled by mistake, poisoning this identity's template.
            if len(faces) > 1 and faces[1].detection.area > AMBIGUOUS_FACE_AREA_RATIO * faces[0].detection.area:
                raise EnrollmentError(f"image {idx}: {len(faces)} faces of similar size; "
                                      "use an image with only the person being enrolled")
            face = faces[0]
            if face.quality < self.enroll_quality_threshold:
                raise EnrollmentError(
                    f"image {idx}: face quality {face.quality:.1f} below enrollment threshold "
                    f"{self.enroll_quality_threshold:.1f} (blurry, occluded or too small)")
            vecs.append(face.embedding)
            qualities.append(face.quality)
        template = l2_normalize(np.mean(vecs, axis=0))
        quality = float(np.mean(qualities))
        enc = self.crypto.encrypt(template, person_id, self.model_version)
        record = FaceRecord(person_id, enc, quality, self.model_version)
        self.repo.upsert(record)                 # durable first ...
        self.sync.publish("upsert", person_id, record)   # ... then local RAM + other workers
        log.info(json.dumps({"event": "enroll", "images": len(images), "quality": round(quality, 2)}))
        return {"person_id": person_id, "images_used": len(images), "quality": round(quality, 2),
                "model_version": self.model_version}

    # ---- delete -------------------------------------------------------------------------
    def delete(self, person_id: str) -> bool:
        existed = self.repo.delete(person_id)
        self.sync.publish("delete", person_id)
        return existed

    def health(self) -> dict:
        return {"status": "ok", "faces_loaded": len(self.cache), "db_version": self.sync.local_version,
                "model_version": self.model_version}
