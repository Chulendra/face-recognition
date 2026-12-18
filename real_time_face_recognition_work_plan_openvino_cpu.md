# Real-Time Face Recognition System — Architecture & Implementation Work Plan

**Target SLA:** $\le 500\text{ ms}$ end-to-end latency per request (Typical Expected: $45\text{--}120\text{ ms}$)

**Database Scale:** $2{,}000\text{--}10{,}000$ faces ($512$-D embeddings, $\approx 20.5\text{ MB}$ in RAM)

**Core Stack:** FastAPI + OpenVINO Runtime (CPU) + RetinaFace + MagFace + PostgreSQL (Persistent DB) + Redis (Cache/Sync)

## 1. Model Selection & Official URLs (Fastest High-Accuracy Pair)

To achieve sub-$150\text{ ms}$ CPU inference **without** sacrificing recognition accuracy, pair a lightweight anchor-based detector with a high-quality angular-margin recognizer, then convert and quantize both to OpenVINO IR (`FP16`/`INT8`).

| Stage | Recommended Model | Backbone | Accuracy / Speed Profile | Official Repository / Model URL |
| :--- | :--- | :--- | :--- | :--- |
| **Face Detection & 5-Point Landmarks** | **RetinaFace** | `MobileNet0.25` (fixed `640x640` or `480x480`) | $\approx 20\text{--}35\text{ ms}$ on CPU; robust on small/angled faces | [biubug6/Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface) |
| **Alternative Detector** | **SCRFD** (Optional drop-in) | `SCRFD_2.5G` or `SCRFD_500M` | Slightly faster than RetinaFace-MobileNet0.25 on CPU | [deepinsight/insightface (SCRFD)](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) |
| **Face Alignment** | 5-Point Similarity Transform | OpenCV `estimateAffinePartial2D` | $< 2\text{ ms}$ on CPU (`112x112` aligned crop) | Built into OpenCV / InsightFace `face_align` |
| **Feature Extraction (Recognition)** | **MagFace** | `iResNet50` (pretrained on MS1MV2) | $\approx 20\text{--}45\text{ ms}$ on CPU; quality-aware $512$-D embedding | [IrvingMeng/MagFace](https://github.com/IrvingMeng/MagFace) |
| **High-Accuracy Alternative** | **MagFace** | `iResNet100` (MS1MV2) | Highest accuracy; $\approx 60\text{--}110\text{ ms}$ on CPU (use INT8) | [IrvingMeng/MagFace (Models)](https://github.com/IrvingMeng/MagFace#models) |
| **Inference & Quantization** | **OpenVINO + NNCF** | `FP16` / `INT8` PTQ | $30\text{--}50\%$ speedup on AVX2/AVX-512/VNNI CPUs | [OpenVINO Model Optimization (NNCF)](https://docs.openvino.ai/latest/openvino_docs_model_optimization_guide.html) |

> **Why `RetinaFace-MobileNet0.25` + `MagFace-iResNet50`?**
>
> ResNet50 RetinaFace wastes $300\text{--}600\text{ ms}$ on CPU with minimal gain over MobileNet0.25 at `640x640`. Meanwhile, MagFace's **magnitude-aware loss** naturally penalizes blurry/occluded faces via embedding norm $\Vert{}f(x)\Vert{}_2$, allowing you to filter out bad frames **before** matching.

## 2. Fastest High-Accuracy Inference Strategy

### A. Convert & Quantize to OpenVINO IR (`INT8` / `FP16`)

1. **Export PyTorch $\rightarrow$ ONNX** with static input shapes:
   * RetinaFace: `[1, 3, 640, 640]` (fixed shape prevents dynamic graph recompilation).
   * MagFace: `[batch, 3, 112, 112]` (dynamic batch dimension `N` so multiple faces in one frame run in a single inference call).

2. **Convert & Compress with OpenVINO (`ovc`) + NNCF:**
   * Apply **Post-Training Quantization (PTQ)** with NNCF using $200\text{--}300$ representative face crops.
   * Start with `INT8` weights + activations for **RetinaFace** (huge speedup, negligible mAP loss).
   * For **MagFace**, test `INT8` vs `FP16` on your validation set. Keep `FP16` if `INT8` drops $\text{TAR@FAR}=10^{-4}$ by more than $0.3\%$; otherwise use `INT8` for $1.4\times\text{--}2\times$ faster CPU execution.

### B. OpenVINO Runtime Tuning (Low-Latency Config)

* **Latency Hint:** Compile both models with:

```python
config = {
    "PERFORMANCE_HINT": "LATENCY",
    "NUM_STREAMS": "1",
    "ENABLE_CPU_PINNING": "YES",
}
```

* **Quality Gate (MagFace Norm):** Compute $q = \Vert{}\mathbf{e}\Vert{}_2$ on the raw MagFace output vector before L2-normalizing it. Reject frames where $q$ falls below your threshold (e.g., $q < 20$) to prevent false matches on motion-blurred faces.
* **Batching Multi-Face Frames:** If RetinaFace detects $k > 1$ faces in a single frame, stack all $k$ aligned `112x112` crops into a `(k, 3, 112, 112)` tensor and call MagFace **once**.
* **Resize Before Detection:** Never pass raw 4K/1080p images directly to RetinaFace. Downscale so the longest side fits `640px` using `cv2.INTER_LINEAR` (keeps aspect ratio via letterboxing).

## 3. Persistent Database, Encryption & Caching Architecture

Redis is **in-memory** and should not be your sole permanent storage. Use a **3-tier architecture**: **PostgreSQL** (encrypted source of truth) $\rightarrow$ **Redis** (sync / cache layer) $\rightarrow$ **Local RAM NumPy Matrix** ($< 0.5\text{ ms}$ search).

### A. Should You Encrypt Face Encodings Before Inserting into the DB?

**YES — strongly recommended (and legally required under GDPR, BIPA, and most biometric privacy laws).**
Face embeddings are **sensitive biometric data**. Unlike a raw image, they are numeric vectors, *but* modern **inversion attacks** can reconstruct recognizable faces from leaked embeddings.

* **What NOT to do:** Do **not** one-way hash embeddings (e.g., SHA-256) — you cannot compute cosine similarity on hashes.
* **Recommended Approach (Application-Level Encryption + In-Memory Decryption):**
  1. **Before DB Insert (Encryption):** Serialize the `512`-D `float32` vector to raw bytes ($2{,}048\text{ bytes}$), then encrypt it in Python using **AES-256-GCM** (authenticated encryption) via the `cryptography` library or envelope encryption (AWS KMS / HashiCorp Vault). Store the resulting `BYTEA` blob + nonce/IV + `key_version` in PostgreSQL.
  2. **At Startup / Cache Refresh (Decryption):** Fetch the encrypted blobs from PostgreSQL, decrypt them in Python **only into FastAPI's volatile RAM**, and populate the contiguous `(N, 512)` `float32` NumPy matrix.
  3. **Per-Request Search (Zero Encryption Overhead):** Because decryption happens *only* at startup or when `face_db_version` increments (on enrollment/deletion), **every recognition request still runs in $< 0.5\text{ ms}$** with full protection of embeddings at rest and in DB backups.
  4. **Database-Level Security (Defense in Depth):** Enable **TLS** for PostgreSQL/Redis connections, enable **Transparent Data Encryption (TDE) / disk encryption**, and restrict DB roles so read/write access is isolated to the API service.

### B. Recommended Persistent Database Schema (PostgreSQL)

Use **PostgreSQL** as the durable source of truth (even without `pgvector`, since NumPy handles $10{,}000$ faces faster in RAM; you can add `pgvector` later only if scaling past $100{,}000+$ faces).

```sql
CREATE TABLE face_encodings (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id       TEXT NOT NULL UNIQUE,
    embedding_enc   BYTEA NOT NULL,      -- AES-256-GCM encrypted float32[512]
    nonce           BYTEA NOT NULL,      -- 12-byte unique nonce per record
    key_version     SMALLINT NOT NULL DEFAULT 1, -- Supports key rotation
    quality_score   REAL,                -- MagFace norm ||e||_2 at enrollment
    model_version   TEXT NOT NULL,       -- e.g., 'magface-iresnet50-v1'
    created_at      TIMESTAMPTZ DEFAULT now(),
    updated_at      TIMESTAMPTZ DEFAULT now()
);
```

### C. Caching & Sync Flow (PostgreSQL + Redis + Local RAM)

For $10{,}000$ faces ($512$-D `float32`), total RAM footprint is:

$$
10{,}000 \times 512 \times 4\text{ bytes} = 20.48\text{ MB}
$$

* **Startup:** FastAPI pulls encrypted records from PostgreSQL (or Redis if pre-warmed with encrypted blobs), decrypts into RAM, and builds a contiguous `float32` NumPy matrix `(N, 512)` plus a parallel `person_ids` list.
* **Recognition Query ($< 0.5\text{ ms}$):**

$$
\mathbf{s} = \mathbf{M} \cdot \hat{\mathbf{q}}
$$

  Single matrix-vector dot product (`scores = db_matrix @ query_norm`) executes in $0.2\text{--}0.5\text{ ms}$ on CPU with $100\%$ exact recall.
* **Live Updates (Enrollment / Deletion):**
  1. Encrypt the new embedding with **AES-256-GCM** and insert/update in **PostgreSQL**.
  2. Store the encrypted blob in **Redis** and execute `INCR face_db_version`.
  3. FastAPI workers detect the version bump (via Redis Pub/Sub or lightweight polling), decrypt only the updated record(s) into memory, and atomically swap the NumPy matrix.
* **Alternative (Multi-Node Without Local RAM):** Use **Redis Stack** with a `FLAT` vector index (`FT.SEARCH`) if your organization prefers keeping Redis as the centralized search engine ($\approx 2\text{--}8\text{ ms}$ per query over local VPC). Note: native vector search indexes store unencrypted vectors in Redis RAM, so enforce strict VPC isolation, TLS, and Redis ACLs.

## 4. Client-Server Transport Strategy

| Scenario | Recommended Protocol | Payload Format | Key Optimization |
| :--- | :--- | :--- | :--- |
| **Snapshots, Attendance, Turnstiles ($\le 2\text{ FPS}$)** | **REST (`POST /recognize`)** | `multipart/form-data` raw JPEG bytes | Enable HTTP/1.1 Keep-Alive or HTTP/2; avoid Base64 JSON (+33% overhead) |
| **Live CCTV / Webcam Streams ($5\text{--}30\text{ FPS}$)** | **WebSocket (`ws://.../stream`)** | Raw binary JPEG frames (`send_bytes`) | Use a 1-slot "latest-frame-only" queue to drop stale frames and eliminate lag |

### FastAPI Concurrency Rules

1. **Never block the event loop:** Declare inference routes with standard `def` (runs in FastAPI's threadpool) or wrap OpenVINO calls in `asyncio.to_thread()`.
2. **Avoid worker thrashing:** Run **1–2 Uvicorn workers** and let OpenVINO's internal C++ thread pool saturate CPU cores. Running too many Python workers causes cache contention and increases latency.

## 5. End-to-End Latency Budget

| Stage | Target Latency | Optimization Lever |
| :--- | :--- | :--- |
| Network Transfer (LAN / HTTP Keep-Alive) | $2\text{--}10\text{ ms}$ | Raw binary JPEG (quality 80–85), Keep-Alive / WebSocket |
| Image Decode & Letterbox Resize | $5\text{--}15\text{ ms}$ | `cv2.imdecode` + resize longest edge to `640px` |
| RetinaFace-MobileNet0.25 (OpenVINO CPU) | $20\text{--}45\text{ ms}$ | Static `[1,3,640,640]`, `INT8`/`FP16`, `LATENCY` hint |
| 5-Point Alignment | $< 2\text{ ms}$ | OpenCV affine transform to `112x112` |
| MagFace-iResNet50 (OpenVINO CPU) | $20\text{--}50\text{ ms}$ | Batched crops, `FP16`/`INT8`, `LATENCY` hint |
| Vector Matching ($10\text{k}$ faces) | $< 1\text{ ms}$ | Local RAM NumPy dot product (decrypted once at load/sync) |
| **Total End-to-End** | **$48\text{--}123\text{ ms}$** | **$4\times$ faster than the $500\text{ ms}$ target** |

## 6. Phased Implementation Work Plan

### Phase 1: Model Conversion & Benchmarking
* [x] Export RetinaFace (`MobileNet0.25`) and MagFace (`iResNet50`) checkpoints to ONNX. — *done, plus iResNet100; PyTorch↔OpenVINO parity verified (cosine 1.0000)*
* [x] Convert both ONNX models to OpenVINO IR (`FP16`).
* [x] Run NNCF `INT8` quantization on RetinaFace and benchmark `INT8` vs `FP16` accuracy/latency for MagFace. — *LFW: INT8 changes TAR@FAR=1e-4 by ±0.02 pp → **INT8 adopted**; production pair = RetinaFace INT8 + MagFace iResNet100 INT8 (see README results)*
* [x] Run OpenVINO `benchmark_app -m model.xml -d CPU -hint latency` to verify raw inference times on your target server CPU. — *dev laptop: RetinaFace INT8 4.0 ms, iResNet100 INT8 16.1 ms; **repeat on the production server CPU***

### Phase 2: Persistent Database, Encryption & Redis Sync Layer
* [x] *(local: `docker compose`; production server still to provision)* Provision **PostgreSQL** and create the `face_encodings` table with `embedding_enc`, `nonce`, `key_version`, and `model_version`.
* [x] Implement an `EmbeddingCrypto` helper using **AES-256-GCM** with master key loaded from environment/secret manager (Vault / KMS).
* [x] Implement an in-memory `EmbeddingCache` class that loads & decrypts all vectors from PostgreSQL into a contiguous `(N, 512)` NumPy array on startup.
* [x] Wire up **Redis** version counter (`face_db_version`) and Pub/Sub so enrollments/deletions reflect in memory within $< 1\text{ s}$ with zero per-request DB or decryption overhead.

### Phase 3: FastAPI Inference Service
* [x] Build the preprocessing pipeline: `imdecode` $\rightarrow$ letterbox resize $\rightarrow$ RetinaFace $\rightarrow$ NMS $\rightarrow$ 5-point affine align $\rightarrow$ batched MagFace $\rightarrow$ norm quality check $\rightarrow$ L2-normalize.
* [x] Expose `POST /enroll` (encrypts and writes to PostgreSQL + bumps Redis version) and `POST /recognize` (binary `UploadFile`, non-blocking thread execution).
* [x] *(Optional for live video)* Add `WS /stream` with a 1-slot overwrite queue that drops intermediate frames under load.
* [x] Configure Uvicorn with `1--2` workers and OpenVINO `PERFORMANCE_HINT="LATENCY"`.

### Phase 4: Security Audit, Load Testing & Threshold Calibration
* [x] Verify no raw face embeddings or master keys are written to logs, disk, or Git repositories. — *enforced by a test + `.gitignore`; re-check in your deployment's log pipeline*
* [ ] *(cosine threshold calibrated on LFW → 0.45; quality threshold needs real camera samples)* Calibrate MagFace **quality norm threshold** and **cosine similarity threshold** (typically `0.35–0.50` depending on deployment strictness) on real camera samples.
* [x] *(laptop: 20 cameras/33 req/s → p95 210 ms, p99 290 ms; saturates ~38 req/s; repeat on production hardware)* Load test with `locust` or `k6` at target concurrency to confirm p95 and p99 latency stay comfortably under $500\text{ ms}$.
* [x] Add structured latency logging per stage (`decode_ms`, `detect_ms`, `embed_ms`, `search_ms`) to catch regressions early.