# Real-Time Face Recognition (OpenVINO CPU)

RetinaFace-MobileNet0.25 + MagFace-iResNet50 on OpenVINO CPU, behind FastAPI. Encrypted embeddings live in
PostgreSQL, Redis keeps workers in sync, and matching is an exact NumPy dot product in RAM.
Design and rationale: [`real_time_face_recognition_work_plan_openvino_cpu.md`](real_time_face_recognition_work_plan_openvino_cpu.md).

```
facerec/
  config.py         FACEREC_* settings (.env)
  crypto.py         AES-256-GCM EmbeddingCrypto, multi-key rotation
  cache.py          EmbeddingCache: (N,512) float32 matrix, copy-on-write swaps, exact top-1 search
  repository.py     PostgresRepository (+ InMemoryRepository for dev/tests)
  sync.py           CacheSync: Redis INCR face_db_version + Pub/Sub, gap detection, poll, periodic resync
  pipeline.py       decode -> letterbox -> RetinaFace -> NMS -> align -> batched MagFace -> quality gate
  service.py        recognize / enroll / delete + structured per-stage latency logs
  api.py            FastAPI: POST /recognize, POST /enroll, DELETE /persons/{id}, WS /stream, GET /health
  vision/           OpenVINO wrapper, detectors (RetinaFace, SCRFD), 5-point alignment, embedder
scripts/            export_* (RetinaFace, SCRFD, MagFace), convert_models (FP16/INT8), evaluate_embedder,
                    bench_pipeline, manage; scrfd_net.py = SCRFD in plain PyTorch (no mmdet)
sql/schema.sql      face_encodings table
loadtest/           locustfile
```

## 1. Models (Phase 1)

```bash
pip install -r requirements-dev.txt     # torch CPU: add --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/biubug6/Pytorch_Retinaface third_party/Pytorch_Retinaface
git clone https://github.com/IrvingMeng/MagFace        third_party/MagFace
# download mobilenet0.25_Final.pth and the MagFace iResNet50 MS1MV2 checkpoint (links in each repo's README) into weights/

python scripts/export_retinaface.py --repo third_party/Pytorch_Retinaface --weights weights/mobilenet0.25_Final.pth
python scripts/export_magface.py    --repo third_party/MagFace --weights weights/magface_epoch_00025.pth --arch iresnet100
python scripts/convert_models.py fp16 models/onnx/retinaface_mnet025_640.onnx
python scripts/convert_models.py fp16 models/onnx/magface_iresnet100.onnx
python scripts/convert_models.py int8-detector models/onnx/retinaface_mnet025_640.onnx --calib data/calib
python scripts/convert_models.py int8-embedder models/onnx/magface_iresnet100.onnx --calib data/calib \
    --detector models/ir/retinaface_mnet025_640_fp16.xml

# INT8 vs FP16 for MagFace (keeps FP16 if TAR@FAR=1e-4 drops > 0.3 pp); data/val = <identity>/<images>
python scripts/evaluate_embedder.py data/val --detector models/ir/retinaface_mnet025_640_int8.xml \
    --models models/ir/magface_iresnet100_fp16.xml models/ir/magface_iresnet100_int8.xml

benchmark_app -m models/ir/retinaface_mnet025_640_int8.xml -d CPU -hint latency
benchmark_app -m models/ir/magface_iresnet50_fp16.xml -d CPU -hint latency -shape "input[1,3,112,112]"
python scripts/bench_pipeline.py data/samples            # per-stage p50/p95/p99 of the full pipeline
```

### Alternative detector: SCRFD

`FACEREC_DETECTOR_MODEL` accepts either detector family. `FACEREC_DETECTOR_TYPE=auto` (the default) identifies the
family from the model's output heads. The official InsightFace `.pth` files export without mmdetection: the
network is rebuilt from the config embedded in each checkpoint (`scripts/scrfd_net.py`) and loaded strictly.

```bash
python scripts/export_scrfd.py --weights models/SCRFD_2.5G_KPS.pth          # -> models/onnx/scrfd_2.5g_kps_640.onnx
python scripts/convert_models.py fp16 models/onnx/scrfd_2.5g_kps_640.onnx
python scripts/convert_models.py int8-detector models/onnx/scrfd_2.5g_kps_640.onnx --calib data/calib
# .env: FACEREC_DETECTOR_MODEL=models/ir/scrfd_2.5g_kps_640_int8.xml
```

**Recognition needs the `*_KPS` checkpoints**, because the 5-point landmarks drive alignment. The plain
`SCRFD_500M` / `SCRFD_2.5G` files have no landmark head. They export and benchmark, but the service refuses to
start with them. SCRFD's scores are lower than RetinaFace's by design, so its default score threshold is 0.5
(RetinaFace's is 0.6).

| Detector (640x640, benchmark_app median) | FP16 | INT8 | LFW subject found | INT8 vs FP16 box IoU |
| :--- | ---: | ---: | ---: | ---: |
| RetinaFace MobileNet0.25 | 5.1 ms | 3.9 ms | 2396/2396 | n/a |
| SCRFD-500M (box-only) | 5.4 ms | 4.0 ms | 2396/2396 | 0.986 |
| SCRFD-2.5G (box-only) | 12.0 ms | 6.0 ms | 2396/2396 | 0.987 |

LFW is too easy to separate the detectors. Compare them on your own camera frames, where SCRFD's advantage on
small and angled faces would show.

Checkpoints are loaded with `torch.load(weights_only=True)`. Legacy pre-1.6 files (`mobilenet0.25_Final.pth`,
`magface_epoch_00025.pth`) are first scanned without being executed, and are loaded only if they import nothing
beyond tensor rebuilders. `--trust-checkpoint` bypasses all checks; use it only for files from the official repos.

## 2. Storage (Phase 2)

```bash
cp .env.example .env                       # fill in passwords; FACEREC_MASTER_KEYS from:
python scripts/manage.py gen-key
docker compose up -d                       # PostgreSQL 17 + Redis 7 (schema applied on first start)
python scripts/manage.py init-db           # or apply sql/schema.sql to an existing server
```

## 3. Run the service (Phase 3)

```bash
uvicorn --factory facerec.api:create_app --host 0.0.0.0 --port 8000 --workers 1
```

| Endpoint | Body | Notes |
| :--- | :--- | :--- |
| `POST /recognize` | multipart `image` (raw JPEG) | Returns faces with box, quality, match, and `timings_ms` |
| `POST /enroll` | form `person_id` + uploaded `images` and/or `image_urls` | `X-API-Key` header. Uses the largest face in each image and averages the templates. |
| `DELETE /persons/{id}` | none | `X-API-Key` |
| `WS /stream` | binary JPEG frames | 1-slot latest-frame buffer; results include `dropped_frames` |
| `GET /health` | none | faces loaded, sync version, model version |

Bulk enrollment: `python scripts/manage.py enroll-dir data/people` (`<person_id>/<images>`).

Enrollment by URL (repeat `image_urls` for several; it can be mixed with uploaded files):

```bash
curl -H "X-API-Key: $KEY" -F person_id=john_doe      -F image_urls=https://cdn.example.com/john1.jpg -F image_urls=https://cdn.example.com/john2.jpg      http://127.0.0.1:8000/enroll
```

URL fetching is guarded against SSRF:

* Only `http`/`https`, and no credentials in the URL.
* Every resolved IP is checked when the connection opens, including after each redirect. Loopback, private,
  link-local/metadata (`169.254.169.254`) and reserved ranges are refused, which also defeats DNS rebinding.
* TLS certificates are verified. Limits: 8 MB, 5 s, 3 redirects, 10 URLs per request.
* Lock it down further with `FACEREC_URL_FETCH_ALLOWED_HOSTS`, or turn it off with `FACEREC_URL_FETCH_ENABLED=false`.

## 4. Calibrate, audit, load test (Phase 4)

* Thresholds: run `scripts/evaluate_embedder.py` on **real camera samples** with one model. It prints the cosine
  threshold for each FAR and how many faces each quality cutoff keeps. Then set `FACEREC_MATCH_THRESHOLD` and `FACEREC_QUALITY_THRESHOLD`.
* Load: `locust -f loadtest/locustfile.py --host http://localhost:8000 -u 20 -r 5 --run-time 5m --headless`.
* Log hygiene is enforced by `tests/test_service_api.py::test_logs_never_contain_embeddings_or_keys`.
  Secrets are `SecretStr` and stay out of reprs and logs. `.env`, `models/`, `weights/` and `data/` are git-ignored.
* Key rotation: add key 2 to `FACEREC_MASTER_KEYS`, set `FACEREC_ACTIVE_KEY_VERSION=2`, run `python scripts/manage.py rotate-keys`,
  then `stats` to confirm no rows remain on key 1.

## Measured results (Intel Core Ultra 9 185H laptop, 2026-12-19)

**Chosen production pair: RetinaFace-MobileNet0.25 INT8 + MagFace iResNet100 INT8, match threshold 0.45.**
iResNet100 INT8 is both faster than iResNet50 FP16 and the most accurate variant tested.

Raw model latency (`benchmark_app -hint latency`, median ms):

| Model | FP16 | INT8 |
| :--- | ---: | ---: |
| RetinaFace MobileNet0.25 640x640 | 5.8 | **4.0** |
| MagFace iResNet50, batch 1 / 4 | 20.9 / 70.6 | 9.1 / 25.3 |
| MagFace iResNet100, batch 1 / 4 | 40.3 / 140.6 | **16.1** / 46.3 |

Accuracy on LFW (400 identities, 2,396 images, 2.86M impostor pairs, full detect+align pipeline):

| Model | TAR@FAR=1e-4 | FP16→INT8 change | Plan rule (≤ 0.3 pp drop) |
| :--- | ---: | ---: | :--- |
| iResNet50 | 99.44% (INT8) | −0.02 pp | INT8 OK |
| iResNet100 | 99.57% (INT8) | +0.02 pp | INT8 OK |

Open-set calibration (an unknown face is compared with every enrolled face). The false-match estimates below are
upper bounds, because a few LFW label-noise pairs remain in the data:

| iResNet100 INT8 threshold | TAR | P(unknown matched), 2k gallery | 10k gallery |
| :--- | ---: | ---: | ---: |
| 0.40 | 99.37% | 1.8% | 8.7% |
| **0.45** | **99.02%** | **0.8%** | **3.8%** |
| 0.50 | 98.23% | 0.6% | 2.8% |

End to end over HTTP with PostgreSQL + Redis and 2 Uvicorn workers:

* 169 identities were enrolled from 3 photos each.
* All 370 probes of known people were identified correctly, and none of the 400 unknown people were falsely matched.
* Sequential latency: p50 37 ms, p99 74 ms.
* An enrollment became visible on the other worker in about 15 ms.

Load (locust, running on the same laptop):

| Simulated cameras @ ~2 FPS | Throughput | p50 | p95 | p99 | Failures |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 33 req/s | 95 ms | 210 ms | **290 ms** | 0 |
| 50 (saturated) | 38 req/s | 760 ms | 1100 ms | 1300 ms | 0 |

This laptop holds the 500 ms SLA up to about 33 req/s. Size production hosts from these numbers, or put a
queue-depth limit (503) in front so the service sheds load instead of letting latency grow without bound.

Caveats:

* LFW is clean, high-quality imagery. **Re-run `evaluate_embedder.py` on real camera captures** before go-live,
  especially to set `FACEREC_QUALITY_THRESHOLD`. LFW faces all score far above it, so LFW cannot calibrate it.
* Crowd frames cost about 13 ms per face for embedding (20 faces ≈ 260 ms). Lower `FACEREC_DET_MAX_FACES` if
  frames can be very crowded.
* Enrollment rejects images that contain a second face at least 50% as large as the subject. On LFW this caught
  the multi-person photos that would otherwise have enrolled the wrong person.

## Tests

```bash
pytest -q                      # no external services needed; OpenVINO paths are tested with tiny generated graphs
FACEREC_IT=1 pytest -q         # also run tests/test_integration.py against PostgreSQL + Redis from .env
```

## Implementation decisions beyond the plan

* **Ciphertexts are bound to their row.** `person_id` and `model_version` are AES-GCM associated data, so a blob copied
  onto another person's row fails authentication.
* **Redis stores no persistent embeddings.** The encrypted blob travels inside the Pub/Sub event, and Redis keeps only
  the version counter. Workers apply event `v` only when it equals `local+1`. Any gap triggers a full reload from
  PostgreSQL. A 5 s counter poll catches messages lost during disconnects, and a 5 min full resync catches a writer
  that crashed between its commit and its `INCR`.
* **Model versioning.** Rows whose `model_version` differs from the running model are skipped at load, never mixed in.
  Re-enroll, or re-embed from source images, after swapping models.
* **Verify MagFace preprocessing for your checkpoint.** The defaults are BGR input scaled to [0,1] with no mean/std,
  which matches MagFace's cv2-based inference loader. Override with `FACEREC_EMBED_INPUT_*` if your checkpoint differs.
  A quick check: same-person similarity on `evaluate_embedder.py` should be high (typically > 0.5).
