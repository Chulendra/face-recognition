"""AES-256-GCM encryption of face embeddings at rest.

Each record gets a fresh 12-byte nonce. ``person_id`` and ``model_version`` are bound as
associated data, so a ciphertext copied onto another row (or relabelled with another model)
fails authentication instead of silently matching the wrong person.
"""

from __future__ import annotations

import base64
import binascii
import os
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

EMBEDDING_DIM = 512
NONCE_BYTES = 12


class KeyMaterialError(Exception):
    """Raised for missing or malformed key material (never includes the key itself)."""


@dataclass(frozen=True)
class EncryptedEmbedding:
    ciphertext: bytes
    nonce: bytes
    key_version: int


def parse_master_keys(spec: str) -> dict[int, bytes]:
    """Parse ``"1:<b64>,2:<b64>"`` into ``{1: key, 2: key}``; every key must be 32 bytes."""
    keys: dict[int, bytes] = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        version_str, sep, b64 = part.partition(":")
        if not sep:
            raise KeyMaterialError("master key entries must look like '<version>:<base64 key>'")
        try:
            version = int(version_str)
            key = base64.b64decode(b64, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise KeyMaterialError(f"master key version {version_str!r} is malformed") from exc
        if len(key) != 32:
            raise KeyMaterialError(f"master key version {version} must be 32 bytes (AES-256), got {len(key)}")
        keys[version] = key
    if not keys:
        raise KeyMaterialError("no master keys configured")
    return keys


def generate_key_b64() -> str:
    return base64.b64encode(AESGCM.generate_key(bit_length=256)).decode()


def _aad(person_id: str, model_version: str) -> bytes:
    return f"{person_id}\x1f{model_version}".encode()


class EmbeddingCrypto:
    """Encrypts/decrypts float32[512] embeddings. Supports several key versions for rotation."""

    def __init__(self, keys: dict[int, bytes], active_version: int):
        if active_version not in keys:
            raise KeyMaterialError(f"active key version {active_version} is not among the configured keys")
        self._ciphers = {v: AESGCM(k) for v, k in keys.items()}
        self.active_version = active_version

    @classmethod
    def from_spec(cls, spec: str, active_version: int) -> "EmbeddingCrypto":
        return cls(parse_master_keys(spec), active_version)

    def __repr__(self) -> str:  # never leak key material through logs/tracebacks
        return f"EmbeddingCrypto(versions={sorted(self._ciphers)}, active={self.active_version})"

    def encrypt(self, embedding: np.ndarray, person_id: str, model_version: str) -> EncryptedEmbedding:
        vec = np.ascontiguousarray(embedding, dtype="<f4").reshape(-1)
        if vec.shape[0] != EMBEDDING_DIM:
            raise ValueError(f"expected {EMBEDDING_DIM}-D embedding, got {vec.shape[0]}")
        nonce = os.urandom(NONCE_BYTES)
        ct = self._ciphers[self.active_version].encrypt(nonce, vec.tobytes(), _aad(person_id, model_version))
        return EncryptedEmbedding(ciphertext=ct, nonce=nonce, key_version=self.active_version)

    def decrypt(self, enc: EncryptedEmbedding, person_id: str, model_version: str) -> np.ndarray:
        cipher = self._ciphers.get(enc.key_version)
        if cipher is None:
            raise KeyMaterialError(f"no key loaded for key_version {enc.key_version}")
        raw = cipher.decrypt(enc.nonce, enc.ciphertext, _aad(person_id, model_version))
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
