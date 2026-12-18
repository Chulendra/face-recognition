import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from facerec.api import create_app
from facerec.cache import EmbeddingCache, l2_normalize
from facerec.config import Settings
from facerec.repository import FaceRecord, InMemoryRepository
from facerec.service import EnrollmentError
from facerec.sync import CacheSync, SyncEvent

from .conftest import MODEL_VERSION, make_jpeg

ALICE, BOB, LOWQ = (200, 120, 60), (220, 60, 160), (40, 200, 90)   # blue channel drives fake quality


def test_enroll_then_recognize(service):
    service.enroll("alice", [make_jpeg(ALICE)])
    service.enroll("bob", [make_jpeg(BOB), make_jpeg(BOB)])
    res = service.recognize(make_jpeg(ALICE))
    assert res["faces"][0]["match"]["person_id"] == "alice"
    assert res["faces"][0]["match"]["similarity"] > 0.99
    assert set(res["timings_ms"]) >= {"decode_ms", "detect_ms", "align_ms", "embed_ms", "search_ms", "total_ms"}
    # persisted encrypted, never plaintext
    rec = service.repo.get("alice")
    assert rec.model_version == MODEL_VERSION and len(rec.enc.ciphertext) == 2064


def test_enroll_rejects_no_face_low_quality_and_bad_id(service):
    with pytest.raises(EnrollmentError, match="no face"):
        service.enroll("x", [make_jpeg((0, 0, 0))])
    with pytest.raises(EnrollmentError, match="quality"):
        service.enroll("x", [make_jpeg(LOWQ)])
    with pytest.raises(EnrollmentError, match="person_id"):
        service.enroll("bad id!", [make_jpeg(ALICE)])


def test_low_quality_query_is_not_matched(service):
    service.enroll("alice", [make_jpeg(ALICE)])
    face = service.recognize(make_jpeg((10, 0, 0)))["faces"][0]
    assert face["passes_quality"] is False and face["match"] is None


def test_delete(service):
    service.enroll("alice", [make_jpeg(ALICE)])
    assert service.delete("alice") and not service.delete("alice")
    assert service.recognize(make_jpeg(ALICE))["faces"][0]["match"] is None


class FakeRedis:
    def __init__(self):
        self.store, self.published = {}, []

    def get(self, k):
        return self.store.get(k)

    def incr(self, k):
        self.store[k] = int(self.store.get(k, 0)) + 1
        return self.store[k]

    def publish(self, ch, msg):
        self.published.append(msg)


def test_sync_applies_in_order_and_reloads_on_gap(crypto):
    repo, redis = InMemoryRepository(), FakeRedis()
    writer = CacheSync(EmbeddingCache(), crypto, repo, MODEL_VERSION, redis)
    reader_cache = EmbeddingCache()
    reader = CacheSync(reader_cache, crypto, repo, MODEL_VERSION, redis)
    reader.full_reload()
    assert reader.local_version == 0

    def enroll(pid, seed):
        v = l2_normalize(np.random.default_rng(seed).standard_normal(512))
        rec = FaceRecord(pid, crypto.encrypt(v, pid, MODEL_VERSION), 30.0, MODEL_VERSION)
        repo.upsert(rec)
        writer.publish("upsert", pid, rec)
        return v

    va = enroll("a", 1)
    enroll("b", 2)
    events = [SyncEvent.from_json(m) for m in redis.published]
    reader.handle_event(events[0])
    assert reader.local_version == 1 and reader_cache.search(va[None], 0.9)[0].person_id == "a"
    reader.handle_event(events[0])               # duplicate ignored
    assert reader.reloads == 1

    enroll("c", 3)
    events = [SyncEvent.from_json(m) for m in redis.published]
    reader.handle_event(events[2])               # skipped v2 -> gap -> full reload from DB
    assert reader.reloads == 2 and reader.local_version == 3 and len(reader_cache) == 3

    repo.delete("a")
    writer.publish("delete", "a")
    reader.handle_event(SyncEvent.from_json(redis.published[-1]))
    assert len(reader_cache) == 2 and reader.local_version == 4


def test_sync_skips_rows_from_other_models(crypto):
    repo = InMemoryRepository()
    for pid, mv in (("a", MODEL_VERSION), ("b", "old-model")):
        repo.upsert(FaceRecord(pid, crypto.encrypt(np.ones(512, np.float32), pid, mv), 30.0, mv))
    cache = EmbeddingCache()
    CacheSync(cache, crypto, repo, MODEL_VERSION).full_reload()
    assert len(cache) == 1 and "a" in cache


@pytest.fixture
def client(service):
    settings = Settings(admin_api_key=SecretStr("s3cret"), max_upload_bytes=1_000_000, _env_file=None)
    with TestClient(create_app(service=service, settings=settings)) as c:
        yield c


def test_api_end_to_end(client):
    hdr = {"X-API-Key": "s3cret"}
    r = client.post("/enroll", data={"person_id": "alice"}, files=[("images", ("a.png", make_jpeg(ALICE)))])
    assert r.status_code == 401
    r = client.post("/enroll", data={"person_id": "alice"}, files=[("images", ("a.png", make_jpeg(ALICE)))], headers=hdr)
    assert r.status_code == 200, r.text
    r = client.post("/enroll", data={"person_id": "z"}, files=[("images", ("a.png", make_jpeg(LOWQ)))], headers=hdr)
    assert r.status_code == 422

    r = client.post("/recognize", files={"image": ("q.png", make_jpeg(ALICE))})
    assert r.status_code == 200 and r.json()["faces"][0]["match"]["person_id"] == "alice"
    assert client.post("/recognize", files={"image": ("q.png", b"not an image")}).status_code == 400
    assert client.post("/recognize", files={"image": ("q.png", b"x" * 1_000_001)}).status_code == 413
    assert client.get("/health").json()["faces_loaded"] == 1

    with client.websocket_connect("/stream") as ws:
        ws.send_bytes(make_jpeg(ALICE))
        msg = ws.receive_json()
        assert msg["faces"][0]["match"]["person_id"] == "alice" and "dropped_frames" in msg

    assert client.delete("/persons/alice", headers=hdr).status_code == 200
    assert client.delete("/persons/alice", headers=hdr).status_code == 404


def test_two_workers_converge_over_real_pubsub(crypto):
    """Threaded listener + poll loop against fakeredis (real Pub/Sub semantics)."""
    import time

    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    repo = InMemoryRepository()
    workers = [CacheSync(EmbeddingCache(), crypto, repo, MODEL_VERSION,
                         fakeredis.FakeRedis(server=server), poll_seconds=0.2) for _ in range(2)]
    for w in workers:
        w.start()
    try:
        v = l2_normalize(np.random.default_rng(7).standard_normal(512))
        rec = FaceRecord("eve", crypto.encrypt(v, "eve", MODEL_VERSION), 40.0, MODEL_VERSION)
        repo.upsert(rec)
        workers[0].publish("upsert", "eve", rec)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and "eve" not in workers[1].cache:
            time.sleep(0.02)
        assert workers[1].cache.search(v[None], 0.9)[0].person_id == "eve"   # well under the 1 s target
        assert workers[1].local_version == 1

        repo.delete("eve")
        workers[1].publish("delete", "eve")
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and "eve" in workers[0].cache:
            time.sleep(0.02)
        assert "eve" not in workers[0].cache and workers[0].local_version == 2
    finally:
        for w in workers:
            w.stop()


def test_logs_never_contain_embeddings_or_keys(service, caplog):
    """Phase 4 audit: request logs carry timings/counts only."""
    import base64
    import logging

    caplog.set_level(logging.DEBUG)
    service.enroll("alice", [make_jpeg(ALICE)])
    service.recognize(make_jpeg(ALICE))
    rec = service.repo.get("alice")
    text = caplog.text
    assert "alice" not in text                                    # no identities in request logs
    assert base64.b64encode(rec.enc.ciphertext).decode()[:24] not in text
    emb = service.crypto.decrypt(rec.enc, "alice", MODEL_VERSION)
    assert f"{emb[0]:.4f}" not in text and "[" not in text        # no vectors/arrays

    s = Settings(master_keys=SecretStr("1:" + "A" * 44), database_url=SecretStr("postgresql://u:pw@h/db"),
                 _env_file=None)
    assert "AAAA" not in repr(s) and "pw@" not in repr(s)


def test_enroll_rejects_ambiguous_multi_face_image(service):
    from facerec.vision.detector import Detection

    class TwoFaces:
        def detect(self, img):
            (face,) = FakeDetector().detect(img)
            other = Detection(face.box * 0.9, face.landmarks * 0.9, 0.9)   # 81% of the area
            return [face, other]

    from .conftest import FakeDetector
    service.pipeline.detector = TwoFaces()
    with pytest.raises(EnrollmentError, match="similar size"):
        service.enroll("alice", [make_jpeg(ALICE)])
