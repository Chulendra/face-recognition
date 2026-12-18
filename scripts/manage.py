"""Operational commands.

    python scripts/manage.py gen-key                  # print a new base64 AES-256 key
    python scripts/manage.py init-db                  # create the face_encodings table
    python scripts/manage.py stats                    # rows per model_version / key_version
    python scripts/manage.py rotate-keys              # re-encrypt rows not on FACEREC_ACTIVE_KEY_VERSION
    python scripts/manage.py enroll-dir data/people   # bulk enroll <root>/<person_id>/*.jpg

Key rotation: add the new key to FACEREC_MASTER_KEYS ("1:old,2:new"), set FACEREC_ACTIVE_KEY_VERSION=2,
run rotate-keys, then (once stats shows no rows on v1) remove the old key.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from _common import IMAGE_EXTS


def _settings():
    from facerec.config import get_settings
    return get_settings()


def _repo(s):
    from facerec.repository import PostgresRepository

    if s.database_url is None:
        raise SystemExit("FACEREC_DATABASE_URL is not set")
    return PostgresRepository(s.database_url.get_secret_value())


def _crypto(s):
    from facerec.crypto import EmbeddingCrypto

    if s.master_keys is None:
        raise SystemExit("FACEREC_MASTER_KEYS is not set")
    return EmbeddingCrypto.from_spec(s.master_keys.get_secret_value(), s.active_key_version)


def cmd_gen_key(_args) -> None:
    from facerec.crypto import generate_key_b64
    print(generate_key_b64())


def cmd_init_db(_args) -> None:
    repo = _repo(_settings())
    repo.init_schema()
    repo.close()
    print("schema ready")


def cmd_stats(_args) -> None:
    repo = _repo(_settings())
    rows = list(repo.iter_all())
    print(f"rows={len(rows)}")
    print("by model_version:", dict(Counter(r.model_version for r in rows)))
    print("by key_version:  ", dict(Counter(r.enc.key_version for r in rows)))
    repo.close()


def cmd_rotate_keys(_args) -> None:
    from facerec.repository import FaceRecord

    s = _settings()
    repo, crypto = _repo(s), _crypto(s)
    n = 0
    for rec in repo.iter_all():
        if rec.enc.key_version == crypto.active_version:
            continue
        vec = crypto.decrypt(rec.enc, rec.person_id, rec.model_version)
        repo.upsert(FaceRecord(rec.person_id, crypto.encrypt(vec, rec.person_id, rec.model_version),
                               rec.quality_score, rec.model_version))
        n += 1
    repo.close()
    # plaintext vectors are unchanged, so running workers need no reload
    print(f"re-encrypted {n} rows with key_version {crypto.active_version}")


def cmd_enroll_dir(args) -> None:
    from facerec.api import build_service
    from facerec.service import EnrollmentError

    service, shutdown = build_service(_settings())
    ok = failed = 0
    try:
        for person_dir in sorted(p for p in args.root.iterdir() if p.is_dir()):
            images = [p.read_bytes() for p in sorted(person_dir.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
            try:
                r = service.enroll(person_dir.name, images)
                ok += 1
                print(f"enrolled {r['person_id']} ({r['images_used']} images, quality {r['quality']})")
            except (EnrollmentError, ValueError) as exc:
                failed += 1
                print(f"FAILED {person_dir.name}: {exc}")
    finally:
        shutdown()
    print(f"done: {ok} enrolled, {failed} failed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen-key", "init-db", "stats", "rotate-keys"):
        sub.add_parser(name)
    p = sub.add_parser("enroll-dir")
    p.add_argument("root", type=Path)
    args = ap.parse_args()
    {"gen-key": cmd_gen_key, "init-db": cmd_init_db, "stats": cmd_stats,
     "rotate-keys": cmd_rotate_keys, "enroll-dir": cmd_enroll_dir}[args.cmd](args)


if __name__ == "__main__":
    main()
