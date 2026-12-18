"""Verification accuracy, INT8-vs-FP16 decision, and threshold calibration for MagFace.

Dataset layout: <root>/<identity>/<image>.jpg  (raw photos from your cameras, or --aligned crops).
All within-identity pairs are genuine, all cross-identity pairs are impostors.

    # compare precisions (plan rule: keep FP16 if INT8 loses > 0.3 pp TAR@FAR=1e-4)
    python scripts/evaluate_embedder.py data/val --detector models/ir/retinaface_mnet025_640_int8.xml \
        --models models/ir/magface_iresnet50_fp16.xml models/ir/magface_iresnet50_int8.xml

    # calibrate thresholds for one model on real camera samples
    python scripts/evaluate_embedder.py data/camera_val --detector ... --models ..._fp16.xml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from _common import IMAGE_EXTS

FARS = (1e-2, 1e-3, 1e-4, 1e-5)
MAX_TAR_DROP_PP = 0.3


def pick_face(faces, img_shape, how: str):
    if how == "largest" or len(faces) == 1:
        return max(faces, key=lambda f: f.area)
    cy, cx = img_shape[0] / 2, img_shape[1] / 2   # 'center': the face nearest the image centre (LFW convention)
    return min(faces, key=lambda f: (f.box[0] + f.box[2] - 2 * cx) ** 2 + (f.box[1] + f.box[3] - 2 * cy) ** 2)


def load_crops(root: Path, detector_path: Path | None, aligned: bool, pick: str = "center"):
    from facerec.vision.align import align_face

    det = None
    if not aligned:
        from facerec.vision.detector import create_detector
        det = create_detector(detector_path)
        if not det.has_landmarks:
            raise SystemExit(f"{detector_path} has no landmarks; use a keypoint detector to align faces")
    crops, labels, no_face = [], [], 0
    for ident_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for p in sorted(ident_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS or (img := cv2.imread(str(p))) is None:
                continue
            if aligned:
                crops.append(cv2.resize(img, (112, 112)))
            else:
                faces = det.detect(img)
                if not faces:
                    no_face += 1
                    continue
                crops.append(align_face(img, pick_face(faces, img.shape, pick).landmarks))
            labels.append(ident_dir.name)
    if no_face:
        print(f"skipped {no_face} images with no detected face")
    return np.stack(crops), np.asarray(labels)


def embed_all(model_path: Path, crops: np.ndarray, batch: int = 32):
    from facerec.vision.embedder import MagFaceEmbedder

    emb = MagFaceEmbedder(model_path)
    vecs, norms = zip(*(emb.embed(crops[i:i + batch]) for i in range(0, len(crops), batch)))
    return np.vstack(vecs), np.concatenate(norms)


def pair_scores(vecs: np.ndarray, labels: np.ndarray, keep: np.ndarray | None = None):
    if keep is not None:
        vecs, labels = vecs[keep], labels[keep]
    sims = vecs @ vecs.T
    iu = np.triu_indices(len(vecs), k=1)
    same = (labels[:, None] == labels[None, :])[iu]
    s = sims[iu]
    return s[same], s[~same]


def tar_at_far(genuine: np.ndarray, impostor: np.ndarray, far: float):
    if len(impostor) < 1 / far or len(genuine) == 0:
        return None, None
    thr = float(np.quantile(impostor, 1 - far, method="higher"))
    return float((genuine > thr).mean()), thr


def report(name: str, vecs, norms, labels, quality_thresholds, gallery_sizes=(), match_thresholds=()) -> dict:
    gen, imp = pair_scores(vecs, labels)
    print(f"\n=== {name} ===  images={len(vecs)} identities={len(set(labels))} "
          f"genuine_pairs={len(gen)} impostor_pairs={len(imp)}")
    print("quality ||e||: " + "  ".join(f"p{q}={np.percentile(norms, q):.1f}" for q in (1, 5, 25, 50, 75)))
    res = {}
    for far in FARS:
        tar, thr = tar_at_far(gen, imp, far)
        res[far] = tar
        if tar is None:
            print(f"  FAR={far:.0e}: need >= {round(1 / far)} impostor pairs (have {len(imp)})")
        else:
            print(f"  FAR={far:.0e}: TAR={tar * 100:6.2f}%  cosine threshold={thr:.3f}")
    if gallery_sizes:
        # Open-set 1:N: an unknown face is compared with every enrolled template, so the chance it
        # falsely matches someone is ~ 1 - (1 - pairFAR)^N. Pick the threshold from this table.
        print("  open-set (1:N) false-match probability for an unenrolled face:")
        for t in match_thresholds:
            far = float((imp > t).mean())
            cols = "  ".join(f"N={n}: {(1 - (1 - far) ** n) * 100:5.2f}%" for n in gallery_sizes)
            print(f"    thr {t:.2f}: TAR {float((gen > t).mean()) * 100:6.2f}%  pairFAR {far:.1e}  {cols}")
    for qt in quality_thresholds:
        keep = norms >= qt
        g, i = pair_scores(vecs, labels, keep)
        tar, thr = tar_at_far(g, i, 1e-3)
        tar_s = "n/a" if tar is None else f"{tar * 100:.2f}% @thr {thr:.3f}"
        print(f"  quality>={qt:>4}: keeps {keep.mean() * 100:5.1f}% of faces, TAR@FAR=1e-3 {tar_s}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--models", type=Path, nargs="+", required=True, help="1 model, or FP16 then INT8")
    ap.add_argument("--detector", type=Path)
    ap.add_argument("--aligned", action="store_true", help="images are already aligned 112x112 crops")
    ap.add_argument("--pick", choices=["center", "largest"], default="center",
                    help="which face to use when an image has several (LFW: center)")
    ap.add_argument("--gallery-sizes", type=int, nargs="*", default=[2000, 10000])
    ap.add_argument("--match-thresholds", type=float, nargs="*", default=[0.35, 0.40, 0.45, 0.50, 0.55])
    ap.add_argument("--quality-thresholds", type=float, nargs="*", default=[0, 15, 20, 25, 30])
    args = ap.parse_args()
    if not args.aligned and not args.detector:
        raise SystemExit("--detector is required unless --aligned")

    crops, labels = load_crops(args.root, args.detector, args.aligned, args.pick)
    results, embeddings = [], []
    for m in args.models:
        vecs, norms = embed_all(m, crops)
        embeddings.append(vecs)
        results.append(report(m.name, vecs, norms, labels, args.quality_thresholds,
                              args.gallery_sizes, args.match_thresholds))

    if len(args.models) == 2:
        agree = float(np.mean(np.sum(embeddings[0] * embeddings[1], axis=1)))
        print(f"\nmean cosine between {args.models[0].name} and {args.models[1].name} embeddings: {agree:.4f}")
        base, cand = results[0][1e-4], results[1][1e-4]
        if base is None or cand is None:
            print("Not enough impostor pairs for TAR@FAR=1e-4 (need >= 10,000): add identities/images to decide.")
        else:
            drop = (base - cand) * 100
            verdict = "KEEP FP16" if drop > MAX_TAR_DROP_PP else "USE INT8"
            print(f"TAR@FAR=1e-4 drop: {drop:+.2f} pp (limit {MAX_TAR_DROP_PP}) -> {verdict}")


if __name__ == "__main__":
    main()
