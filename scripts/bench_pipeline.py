"""Per-stage latency of the full in-process pipeline on real images (p50/p95/p99).

    python scripts/bench_pipeline.py data/samples --iters 200

Uses the model paths and thresholds from FACEREC_* settings / .env. For raw per-model numbers use
OpenVINO's benchmark_app (installed with the openvino package):

    benchmark_app -m models/ir/retinaface_mnet025_640_int8.xml -d CPU -hint latency
    benchmark_app -m models/ir/magface_iresnet50_fp16.xml -d CPU -hint latency -shape "input[1,3,112,112]"
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

from _common import list_images


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    from facerec.config import get_settings
    from facerec.pipeline import FacePipeline
    from facerec.vision.detector import create_detector
    from facerec.vision.embedder import MagFaceEmbedder

    s = get_settings()
    pipe = FacePipeline(
        create_detector(s.detector_model, s.detector_type, device=s.device, num_threads=s.ov_num_threads,
                           score_threshold=s.det_score_threshold),
        MagFaceEmbedder(s.embedder_model, device=s.device, num_threads=s.ov_num_threads),
        s.quality_threshold)
    payloads = [p.read_bytes() for p in list_images(args.images)]
    if not payloads:
        raise SystemExit(f"no images under {args.images}")

    rows, faces = [], []
    for i, data in zip(range(args.warmup + args.iters), itertools.cycle(payloads)):
        r = pipe.run(data)
        if i >= args.warmup:
            r.timings_ms["total_ms"] = sum(r.timings_ms.values())
            rows.append(r.timings_ms)
            faces.append(len(r.faces))

    print(f"{args.iters} runs over {len(payloads)} images, mean faces/frame={np.mean(faces):.2f}")
    print(f"{'stage':<12}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}  (ms)")
    for key in rows[0]:
        v = np.array([r.get(key, 0.0) for r in rows])
        print(f"{key:<12}" + "".join(f"{np.percentile(v, q):9.2f}" for q in (50, 95, 99)) + f"{v.max():9.2f}")


if __name__ == "__main__":
    main()
