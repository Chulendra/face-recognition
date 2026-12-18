"""Service configuration, loaded from environment variables (prefix ``FACEREC_``) or a ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FACEREC_", env_file=".env", extra="ignore")

    # --- Models -----------------------------------------------------------------
    detector_model: Path = Path("models/ir/retinaface_mnet025_640_int8.xml")
    # "auto" reads the family from the model outputs; or force "retinaface" / "scrfd".
    detector_type: str = "auto"
    embedder_model: Path = Path("models/ir/magface_iresnet100_int8.xml")
    # Stored with every record; embeddings from a different model are never mixed into the matrix.
    model_version: str = "magface-iresnet100-int8-v1"
    device: str = "CPU"
    # Optional cap on OpenVINO threads (useful when running 2 Uvicorn workers on one box).
    ov_num_threads: int | None = None

    # --- Detection ----------------------------------------------------------------
    # None = the family default (RetinaFace 0.6, SCRFD 0.5: SCRFD's quality-focal scores run lower).
    det_score_threshold: float | None = None
    det_nms_threshold: float = 0.4
    det_pre_nms_topk: int = 750
    det_max_faces: int = 20
    det_min_face_px: int = 20

    # --- Embedding / quality ------------------------------------------------------
    # MagFace was trained on BGR crops scaled to [0, 1]; keep these unless you retrain.
    embed_input_bgr: bool = True
    embed_input_scale: float = 1.0 / 255.0
    embed_input_mean: float = 0.0
    embed_input_std: float = 1.0
    quality_threshold: float = 20.0          # reject query faces with ||e||_2 below this
    enroll_quality_threshold: float = 23.0   # stricter gate for enrollment images (iResNet100 scale)
    match_threshold: float = 0.45            # cosine; LFW-calibrated for 1:N up to ~10k (see README)

    # --- Storage / sync -------------------------------------------------------------
    database_url: SecretStr | None = None    # e.g. postgresql://facerec:pw@localhost:5432/facerec
    db_pool_min: int = 1
    db_pool_max: int = 5
    redis_url: SecretStr | None = None       # e.g. redis://:pw@localhost:6379/0  (None = single-process mode)
    redis_version_key: str = "face_db_version"
    redis_channel: str = "face_db_events"
    sync_poll_seconds: float = 5.0           # safety-net poll in case a Pub/Sub message is missed

    # --- Encryption -------------------------------------------------------------------
    # Comma-separated "version:base64(32-byte key)" pairs, e.g. "1:abc...=,2:def...=".
    master_keys: SecretStr | None = None
    active_key_version: int = 1

    # --- API --------------------------------------------------------------------------
    # Required on /enroll and DELETE /persons when set (header X-API-Key).
    admin_api_key: SecretStr | None = None
    max_upload_bytes: int = Field(default=8 * 1024 * 1024)

    # --- Enrollment from image URLs ------------------------------------------------------
    url_fetch_enabled: bool = True
    url_fetch_timeout: float = 5.0
    url_fetch_max_urls: int = 10
    # Optional allowlist, e.g. ["cdn.example.com", "hr.example.com"] (subdomains included). Empty = any public host.
    url_fetch_allowed_hosts: list[str] = Field(default_factory=list)
    # Only for trusted internal image servers: permits private/loopback IPs (weakens SSRF protection).
    url_fetch_allow_private: bool = False
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
