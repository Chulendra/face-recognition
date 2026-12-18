import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from facerec.cache import EmbeddingCache, l2_normalize
from facerec.crypto import EmbeddingCrypto, EncryptedEmbedding, KeyMaterialError, generate_key_b64, parse_master_keys


def test_roundtrip_and_nonce_uniqueness(crypto):
    v = np.random.default_rng(0).standard_normal(512).astype(np.float32)
    a = crypto.encrypt(v, "alice", "m1")
    b = crypto.encrypt(v, "alice", "m1")
    assert a.nonce != b.nonce and a.ciphertext != b.ciphertext
    assert len(a.ciphertext) == 2048 + 16 and a.key_version == 2
    np.testing.assert_array_equal(crypto.decrypt(a, "alice", "m1"), v)


def test_ciphertext_bound_to_person_and_model(crypto):
    enc = crypto.encrypt(np.ones(512, np.float32), "alice", "m1")
    with pytest.raises(InvalidTag):
        crypto.decrypt(enc, "mallory", "m1")
    with pytest.raises(InvalidTag):
        crypto.decrypt(enc, "alice", "m2")
    tampered = EncryptedEmbedding(bytes([enc.ciphertext[0] ^ 1]) + enc.ciphertext[1:], enc.nonce, enc.key_version)
    with pytest.raises(InvalidTag):
        crypto.decrypt(tampered, "alice", "m1")


def test_key_rotation_old_rows_still_readable():
    k1, k2 = generate_key_b64(), generate_key_b64()
    old = EmbeddingCrypto.from_spec(f"1:{k1}", 1)
    enc = old.encrypt(np.ones(512, np.float32), "p", "m")
    new = EmbeddingCrypto.from_spec(f"1:{k1},2:{k2}", 2)
    assert new.decrypt(enc, "p", "m")[0] == 1.0
    assert new.encrypt(np.ones(512, np.float32), "p", "m").key_version == 2
    with pytest.raises(KeyMaterialError):
        EmbeddingCrypto.from_spec(f"2:{k2}", 2).decrypt(enc, "p", "m")


def test_key_parsing_rejects_bad_material():
    with pytest.raises(KeyMaterialError):
        parse_master_keys("1:c2hvcnQ=")            # 5 bytes
    with pytest.raises(KeyMaterialError):
        parse_master_keys("nonsense")
    assert "EmbeddingCrypto(versions=[1]" in repr(EmbeddingCrypto.from_spec(f"1:{generate_key_b64()}", 1))


def test_cache_search_upsert_delete():
    rng = np.random.default_rng(1)
    vecs = l2_normalize(rng.standard_normal((100, 512)))
    cache = EmbeddingCache()
    cache.replace_all([f"p{i}" for i in range(100)], vecs)
    noisy = l2_normalize(vecs[[3, 42]] + 0.01 * rng.standard_normal((2, 512)))
    m = cache.search(noisy, threshold=0.5)
    assert [x.person_id for x in m] == ["p3", "p42"] and all(x.similarity > 0.9 for x in m)

    assert cache.search(l2_normalize(rng.standard_normal((1, 512))), threshold=0.5) == [None]

    cache.upsert("p3", vecs[7])              # overwrite in place
    assert len(cache) == 100
    cache.upsert("new", vecs[3])
    assert cache.search(vecs[3:4], 0.5)[0].person_id == "new"
    assert cache.delete("p42") and not cache.delete("p42")
    assert len(cache) == 100 and "p42" not in cache
    assert cache.search(vecs[42:43], 0.5) == [None]
    assert cache.search(vecs[99:100], 0.5)[0].person_id == "p99"   # index rebuilt correctly after delete


def test_empty_cache():
    assert EmbeddingCache().search(np.ones((2, 512), np.float32) / 512 ** 0.5, 0.1) == [None, None]
