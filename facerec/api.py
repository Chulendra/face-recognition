"""FastAPI app: POST /recognize, POST /enroll, DELETE /persons/{id}, WS /stream, GET /health.

Run:  uvicorn facerec.api:app --host 0.0.0.0 --port 8000 --workers 1
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from facerec.config import Settings, get_settings
from facerec.fetch import ImageFetcher, ImageFetchError
from facerec.service import EnrollmentError, FaceService
from facerec.vision.preprocess import ImageDecodeError

log = logging.getLogger(__name__)


def build_service(settings: Settings) -> tuple[FaceService, Callable[[], None]]:
    """Wire models, crypto, storage and sync from settings. Returns (service, shutdown)."""
    from facerec.cache import EmbeddingCache
    from facerec.crypto import EmbeddingCrypto
    from facerec.pipeline import FacePipeline
    from facerec.repository import InMemoryRepository, PostgresRepository
    from facerec.sync import CacheSync
    from facerec.vision.detector import create_detector
    from facerec.vision.embedder import MagFaceEmbedder

    if settings.master_keys is None:
        raise RuntimeError("FACEREC_MASTER_KEYS is not set (generate one with scripts/manage.py gen-key)")
    crypto = EmbeddingCrypto.from_spec(settings.master_keys.get_secret_value(), settings.active_key_version)

    detector = create_detector(
        settings.detector_model, settings.detector_type, device=settings.device, num_threads=settings.ov_num_threads,
        score_threshold=settings.det_score_threshold, nms_threshold=settings.det_nms_threshold,
        pre_nms_topk=settings.det_pre_nms_topk, max_faces=settings.det_max_faces,
        min_face_px=settings.det_min_face_px)
    if not detector.has_landmarks:
        raise RuntimeError(
            f"detector {settings.detector_model} ({detector.family}) has no 5-point landmarks, so faces cannot "
            "be aligned for recognition. Use a keypoint model (RetinaFace, or SCRFD *_KPS).")
    log.info("detector: %s %dx%d (%s)", detector.family, detector.width, detector.height, settings.detector_model)
    embedder = MagFaceEmbedder(
        settings.embedder_model, device=settings.device, num_threads=settings.ov_num_threads,
        input_bgr=settings.embed_input_bgr, scale=settings.embed_input_scale,
        mean=settings.embed_input_mean, std=settings.embed_input_std)
    pipeline = FacePipeline(detector, embedder, settings.quality_threshold)

    if settings.database_url is not None:
        repo = PostgresRepository(settings.database_url.get_secret_value(), settings.db_pool_min, settings.db_pool_max)
    else:
        log.warning("FACEREC_DATABASE_URL not set: using a NON-PERSISTENT in-memory repository")
        repo = InMemoryRepository()

    redis_client = None
    if settings.redis_url is not None:
        import redis
        redis_client = redis.Redis.from_url(settings.redis_url.get_secret_value())

    cache = EmbeddingCache()
    sync = CacheSync(cache, crypto, repo, settings.model_version, redis_client,
                     settings.redis_version_key, settings.redis_channel, settings.sync_poll_seconds)
    sync.start()
    service = FaceService(pipeline, cache, repo, crypto, sync, settings.model_version,
                          settings.match_threshold, settings.enroll_quality_threshold)

    def shutdown() -> None:
        sync.stop()
        repo.close()
        if redis_client is not None:
            redis_client.close()

    return service, shutdown


def create_app(service: FaceService | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        shutdown = None
        if service is None:
            app.state.service, shutdown = await run_in_threadpool(build_service, settings)
        else:
            app.state.service = service
        yield
        fetcher.close()
        if shutdown:
            shutdown()

    app = FastAPI(title="Face Recognition (OpenVINO CPU)", lifespan=lifespan)

    def svc() -> FaceService:
        return app.state.service

    def require_admin(x_api_key: str | None = Header(default=None)) -> None:
        if settings.admin_api_key is None:
            return
        if x_api_key is None or not secrets.compare_digest(x_api_key, settings.admin_api_key.get_secret_value()):
            raise HTTPException(401, "invalid or missing X-API-Key")

    async def read_upload(f: UploadFile) -> bytes:
        data = await f.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, f"image exceeds {settings.max_upload_bytes} bytes")
        return data

    @app.get("/health")
    def health(service: FaceService = Depends(svc)) -> dict:
        return service.health()

    @app.post("/recognize")
    async def recognize(image: UploadFile = File(...), service: FaceService = Depends(svc)) -> dict:
        data = await read_upload(image)
        try:
            return await run_in_threadpool(service.recognize, data)
        except ImageDecodeError as exc:
            raise HTTPException(400, str(exc)) from exc

    fetcher = ImageFetcher(settings.max_upload_bytes, settings.url_fetch_timeout,
                           settings.url_fetch_allowed_hosts, settings.url_fetch_allow_private)

    def fetch_all(urls: list[str]) -> list[bytes]:
        out = []
        for i, url in enumerate(urls):
            try:
                out.append(fetcher.fetch(url))
            except ImageFetchError as exc:
                raise HTTPException(422, f"image_urls[{i}]: {exc}") from exc
        return out

    @app.post("/enroll", dependencies=[Depends(require_admin)])
    async def enroll(person_id: str = Form(...), images: list[UploadFile] = File(default=[]),
                     image_urls: list[str] = Form(default=[]),
                     service: FaceService = Depends(svc)) -> dict:
        """Enroll from uploaded files (`images`), image URLs (`image_urls`), or both."""
        image_urls = [u.strip() for u in image_urls if u.strip()]
        if image_urls and not settings.url_fetch_enabled:
            raise HTTPException(422, "enrollment from image URLs is disabled")
        if len(image_urls) > settings.url_fetch_max_urls:
            raise HTTPException(422, f"at most {settings.url_fetch_max_urls} image URLs per request")
        if not images and not image_urls:
            raise HTTPException(422, "provide at least one file in 'images' or URL in 'image_urls'")
        payloads = [await read_upload(f) for f in images]
        if image_urls:
            payloads += await run_in_threadpool(fetch_all, image_urls)
        try:
            return await run_in_threadpool(service.enroll, person_id, payloads)
        except ImageDecodeError as exc:
            raise HTTPException(400, str(exc)) from exc
        except EnrollmentError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.delete("/persons/{person_id}", dependencies=[Depends(require_admin)])
    async def delete_person(person_id: str, service: FaceService = Depends(svc)) -> dict:
        existed = await run_in_threadpool(service.delete, person_id)
        if not existed:
            raise HTTPException(404, "person not found")
        return {"deleted": person_id}

    @app.websocket("/stream")
    async def stream(ws: WebSocket) -> None:
        """Binary JPEG frames in, JSON results out. A 1-slot buffer keeps only the newest frame,
        so a slow consumer sees fresh frames instead of an ever-growing backlog."""
        await ws.accept()
        service: FaceService = app.state.service
        slot: list[bytes | None] = [None]
        new_frame = asyncio.Event()
        dropped = 0

        async def reader() -> None:
            nonlocal dropped
            while True:
                frame = await ws.receive_bytes()
                if len(frame) > settings.max_upload_bytes:
                    continue
                if slot[0] is not None:
                    dropped += 1
                slot[0] = frame
                new_frame.set()

        reader_task = asyncio.create_task(reader())
        try:
            while True:
                waiter = asyncio.create_task(new_frame.wait())
                done, _ = await asyncio.wait({waiter, reader_task}, return_when=asyncio.FIRST_COMPLETED)
                if reader_task in done:
                    waiter.cancel()
                    reader_task.result()          # re-raises WebSocketDisconnect
                new_frame.clear()
                frame, slot[0] = slot[0], None
                if frame is None:
                    continue
                try:
                    result = await run_in_threadpool(service.recognize, frame)
                    result["dropped_frames"] = dropped
                except ImageDecodeError as exc:
                    result = {"error": str(exc)}
                await ws.send_json(result)
        except WebSocketDisconnect:
            pass
        finally:
            reader_task.cancel()

    return app


def __getattr__(name: str):
    # Lazily build the production app so importing this module (e.g. in tests) has no side effects.
    if name == "app":
        return create_app()
    raise AttributeError(name)
