"""Keeps every worker's in-RAM matrix in step with PostgreSQL via a Redis version counter + Pub/Sub.

Protocol
--------
Writer (after the DB commit):  ``v = INCR face_db_version``; ``PUBLISH face_db_events {v, op, person_id, enc...}``.
Readers apply event ``v`` only if it is exactly ``local + 1``; any gap (missed or reordered
message) triggers a full reload from PostgreSQL. A poll of the counter every few seconds catches
messages lost while disconnected, and a periodic full resync covers a writer that crashed between
its commit and its INCR. Event payloads carry the *encrypted* blob only.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from dataclasses import dataclass

from facerec.cache import EmbeddingCache
from facerec.crypto import EmbeddingCrypto, EncryptedEmbedding
from facerec.repository import FaceRecord, FaceRepository

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyncEvent:
    version: int
    op: str                       # "upsert" | "delete"
    person_id: str
    record: FaceRecord | None = None

    def to_json(self) -> str:
        body: dict = {"v": self.version, "op": self.op, "pid": self.person_id}
        if self.record is not None:
            r = self.record
            body.update(ct=base64.b64encode(r.enc.ciphertext).decode(), n=base64.b64encode(r.enc.nonce).decode(),
                        kv=r.enc.key_version, q=r.quality_score, mv=r.model_version)
        return json.dumps(body, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str | bytes) -> "SyncEvent":
        b = json.loads(raw)
        record = None
        if b["op"] == "upsert":
            enc = EncryptedEmbedding(base64.b64decode(b["ct"]), base64.b64decode(b["n"]), int(b["kv"]))
            record = FaceRecord(b["pid"], enc, b.get("q"), b["mv"])
        return cls(int(b["v"]), b["op"], b["pid"], record)


class CacheSync:
    def __init__(self, cache: EmbeddingCache, crypto: EmbeddingCrypto, repo: FaceRepository,
                 model_version: str, redis_client=None, version_key: str = "face_db_version",
                 channel: str = "face_db_events", poll_seconds: float = 5.0,
                 full_resync_seconds: float = 300.0):
        self.cache, self.crypto, self.repo = cache, crypto, repo
        self.model_version = model_version
        self.redis = redis_client
        self.version_key, self.channel = version_key, channel
        self.poll_seconds, self.full_resync_seconds = poll_seconds, full_resync_seconds
        self.local_version = 0
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._pubsub = None
        self.reloads = 0

    # ---- loading ------------------------------------------------------------------------
    def _decrypt(self, rec: FaceRecord):
        return self.crypto.decrypt(rec.enc, rec.person_id, rec.model_version)

    def full_reload(self) -> None:
        with self._lock:
            target = self._remote_version()
            ids, vecs, skipped = [], [], 0
            for rec in self.repo.iter_all():
                if rec.model_version != self.model_version:
                    skipped += 1
                    continue
                ids.append(rec.person_id)
                vecs.append(self._decrypt(rec))
            self.cache.replace_all(ids, vecs)
            self.local_version = target
            self.reloads += 1
            log.info("embedding cache loaded: %d faces, version=%d, skipped_other_model=%d",
                     len(ids), target, skipped)

    def _remote_version(self) -> int:
        if self.redis is None:
            return self.local_version
        return int(self.redis.get(self.version_key) or 0)

    # ---- local apply + publish (called by the writer after commit) ---------------------
    def apply_local(self, op: str, person_id: str, record: FaceRecord | None) -> None:
        """Make this worker's own write visible immediately (idempotent; versions are left to events)."""
        if op == "upsert" and record is not None and record.model_version == self.model_version:
            self.cache.upsert(person_id, self._decrypt(record))
        else:
            self.cache.delete(person_id)

    def publish(self, op: str, person_id: str, record: FaceRecord | None = None) -> None:
        self.apply_local(op, person_id, record)
        if self.redis is None:
            return
        try:
            version = int(self.redis.incr(self.version_key))
            self.redis.publish(self.channel, SyncEvent(version, op, person_id, record).to_json())
        except Exception:  # the DB write is already durable; peers converge on the next poll/resync
            log.exception("failed to publish sync event for a %s", op)

    # ---- event handling ---------------------------------------------------------------------
    def handle_event(self, event: SyncEvent) -> None:
        with self._lock:
            if event.version <= self.local_version:
                return
            if event.version != self.local_version + 1:
                log.warning("sync gap: local=%d event=%d -> full reload", self.local_version, event.version)
                self.full_reload()
                return
            self.apply_local(event.op, event.person_id, event.record)
            self.local_version = event.version

    # ---- lifecycle --------------------------------------------------------------------------
    def start(self) -> None:
        if self.redis is not None:
            self._pubsub = self.redis.pubsub(ignore_subscribe_messages=True)
            self._pubsub.subscribe(self.channel)   # subscribe *before* reading the version
        self.full_reload()
        if self.redis is not None:
            self._spawn(self._listen_loop, "facerec-sync-listen")
            self._spawn(self._poll_loop, "facerec-sync-poll")

    def _spawn(self, fn, name: str) -> None:
        t = threading.Thread(target=fn, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def _listen_loop(self) -> None:
        while not self._stop.is_set():
            try:
                msg = self._pubsub.get_message(timeout=1.0)
                if msg and msg.get("type") == "message":
                    self.handle_event(SyncEvent.from_json(msg["data"]))
            except Exception:
                log.exception("sync listener error; resubscribing")
                time.sleep(1.0)
                try:
                    self._pubsub = self.redis.pubsub(ignore_subscribe_messages=True)
                    self._pubsub.subscribe(self.channel)
                    self.full_reload()
                except Exception:
                    log.exception("resubscribe failed")

    def _poll_loop(self) -> None:
        last_full = time.monotonic()
        while not self._stop.wait(self.poll_seconds):
            try:
                remote = self._remote_version()
                due = time.monotonic() - last_full >= self.full_resync_seconds
                with self._lock:
                    behind = remote > self.local_version
                if behind or due:
                    if behind:
                        log.warning("sync poll: local=%d remote=%d -> full reload", self.local_version, remote)
                    self.full_reload()
                    last_full = time.monotonic()
            except Exception:
                log.exception("sync poll error")

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3)
        if self._pubsub is not None:
            try:
                self._pubsub.close()
            except Exception:
                pass
