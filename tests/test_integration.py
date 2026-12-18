"""Integration tests against the real PostgreSQL + Redis from .env (docker compose up -d).

    FACEREC_IT=1 pytest tests/test_integration.py -q

Uses person_ids prefixed 'it-' and its own Redis key/channel, and cleans up after itself.
"""

import os
import time
import uuid

import numpy as np
import pytest

from facerec.cache import EmbeddingCache, l2_normalize
from facerec.config import Settings
from facerec.repository import FaceRecord, PostgresRepository
from facerec.sync import CacheSync

pytestmark = pytest.mark.skipif(os.environ.get("FACEREC_IT") != "1", reason="set FACEREC_IT=1 to run")
MV = "it-model"


@pytest.fixture(scope="module")
def settings():
    s = Settings()
    if s.database_url is None or s.redis_url is None:
        pytest.skip("FACEREC_DATABASE_URL / FACEREC_REDIS_URL not configured")
    return s


@pytest.fixture
def repo(settings):
    r = PostgresRepository(settings.database_url.get_secret_value())
    r.init_schema()
    yield r
    with r._pool.connection() as conn:
        conn.execute("DELETE FROM face_encodings WHERE person_id LIKE 'it-%'")
    r.close()


def _rec(crypto, pid, seed):
    v = l2_normalize(np.random.default_rng(seed).standard_normal(512))
    return FaceRecord(pid, crypto.encrypt(v, pid, MV), 33.0, MV), v


def test_postgres_roundtrip_is_encrypted(repo, crypto):
    rec, v = _rec(crypto, "it-alice", 1)
    repo.upsert(rec)
    got = repo.get("it-alice")
    assert got.enc == rec.enc and got.quality_score == pytest.approx(33.0)
    np.testing.assert_array_equal(crypto.decrypt(got.enc, "it-alice", MV), v.astype(np.float32))
    with repo._pool.connection() as conn:   # what's at rest is ciphertext, not the float32 bytes
        raw = conn.execute("SELECT embedding_enc FROM face_encodings WHERE person_id='it-alice'").fetchone()[0]
    assert bytes(raw) != v.astype("<f4").tobytes() and len(raw) == 2048 + 16

    rec2, _ = _rec(crypto, "it-alice", 2)
    repo.upsert(rec2)                         # upsert replaces, keeps one row per person
    assert repo.get("it-alice").enc.nonce == rec2.enc.nonce
    assert repo.delete("it-alice") and not repo.delete("it-alice") and repo.get("it-alice") is None


def test_two_workers_sync_over_real_redis(repo, crypto, settings):
    import redis

    tag = uuid.uuid4().hex[:8]
    clients = [redis.Redis.from_url(settings.redis_url.get_secret_value()) for _ in range(2)]
    workers = [CacheSync(EmbeddingCache(), crypto, repo, MV, c, version_key=f"it:{tag}:v",
                         channel=f"it:{tag}:ch", poll_seconds=0.5) for c in clients]
    for w in workers:
        w.start()
    try:
        rec, v = _rec(crypto, "it-bob", 3)
        t0 = time.perf_counter()
        repo.upsert(rec)
        workers[0].publish("upsert", "it-bob", rec)
        while "it-bob" not in workers[1].cache and time.perf_counter() - t0 < 3:
            time.sleep(0.005)
        lag = time.perf_counter() - t0
        assert workers[1].cache.search(v[None], 0.9)[0].person_id == "it-bob"
        assert lag < 1.0, f"propagation took {lag:.3f}s"   # plan target: < 1 s
        print(f"\nenroll -> peer visible in {lag * 1000:.1f} ms")

        repo.delete("it-bob")
        workers[1].publish("delete", "it-bob")
        t0 = time.perf_counter()
        while "it-bob" in workers[0].cache and time.perf_counter() - t0 < 3:
            time.sleep(0.005)
        assert "it-bob" not in workers[0].cache and workers[0].local_version == 2
    finally:
        for w in workers:
            w.stop()
        clients[0].delete(f"it:{tag}:v")
        for c in clients:
            c.close()
