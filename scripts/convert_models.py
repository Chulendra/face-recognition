"""Convert ONNX -> OpenVINO IR (FP16) and optionally INT8 post-training quantization with NNCF.

FP16:
    python scripts/convert_models.py fp16 models/onnx/retinaface_mnet025_640.onnx
    python scripts/convert_models.py fp16 models/onnx/magface_iresnet50.onnx

INT8 (NNCF PTQ, 200-300 representative images):
    python scripts/convert_models.py int8-detector models/onnx/retinaface_mnet025_640.onnx --calib data/calib
    python scripts/convert_models.py int8-detector models/onnx/scrfd_2.5g_kps_640.onnx --calib data/calib
    # MagFace calibrates on *aligned* crops; they're produced with the FP16 detector:
    python scripts/convert_models.py int8-embedder models/onnx/magface_iresnet50.onnx --calib data/calib \
        --detector models/ir/retinaface_mnet025_640_fp16.xml

Then compare MagFace INT8 vs FP16 with scripts/evaluate_embedder.py before switching.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from _common import ROOT, list_images

IR_DIR = ROOT / "models" / "ir"


def _out_path(src: Path, suffix: str, out: Path | None) -> Path:
    path = out or IR_DIR / f"{src.stem.removesuffix('_fp16')}_{suffix}.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _read_model(src: Path):
    import openvino as ov

    return ov.Core().read_model(src) if src.suffix == ".xml" else ov.convert_model(src)


def cmd_fp16(args) -> None:
    import openvino as ov

    model = _read_model(args.model)
    out = _out_path(args.model, "fp16", args.out)
    ov.save_model(model, out, compress_to_fp16=True)
    print(f"wrote {out}  inputs={[str(i.get_partial_shape()) for i in model.inputs]}")


def _calib_images(calib: Path, n: int) -> list[np.ndarray]:
    paths = list_images(calib)
    if not paths:
        raise SystemExit(f"no images under {calib}")
    random.Random(0).shuffle(paths)
    imgs = [img for p in paths[: n * 2] if (img := cv2.imread(str(p))) is not None]
    if len(imgs) < 100:
        print(f"warning: only {len(imgs)} calibration images; 200-300 representative ones are recommended")
    return imgs[:n]


def _quantize_and_save(model, samples: list[np.ndarray], out: Path, preset_name: str) -> None:
    import nncf
    import openvino as ov

    preset = getattr(nncf.QuantizationPreset, preset_name)
    q = nncf.quantize(model, nncf.Dataset(samples), preset=preset, subset_size=len(samples))
    ov.save_model(q, out)
    print(f"wrote {out}  ({len(samples)} calibration samples, preset={preset_name})")


def cmd_int8_detector(args) -> None:
    from facerec.vision.detector import detect_family, preprocess_for_detector, preprocess_for_scrfd

    model = _read_model(args.model)
    _, _, h, w = (d.get_length() for d in model.input(0).get_partial_shape())
    family = detect_family(model)
    prep = preprocess_for_scrfd if family == "scrfd" else preprocess_for_detector
    print(f"detector family: {family}")
    samples = [prep(img, w, h)[0] for img in _calib_images(args.calib, args.n)]
    _quantize_and_save(model, samples, _out_path(args.model, "int8", args.out), args.preset)


def cmd_int8_embedder(args) -> None:
    from facerec.vision.align import align_face
    from facerec.vision.detector import create_detector
    from facerec.vision.embedder import preprocess_crops

    if args.aligned:   # calib dir already holds 112x112 aligned crops
        crops = [cv2.resize(img, (112, 112)) for img in _calib_images(args.calib, args.n)]
    else:
        if not args.detector:
            raise SystemExit("--detector is required unless --aligned is given")
        det = create_detector(args.detector)
        if not det.has_landmarks:
            raise SystemExit("--detector has no landmarks; use a keypoint detector to make aligned crops")
        crops = []
        for img in _calib_images(args.calib, args.n * 2):
            faces = det.detect(img)
            if faces:
                crops.append(align_face(img, max(faces, key=lambda f: f.area).landmarks))
            if len(crops) >= args.n:
                break
    if not crops:
        raise SystemExit("no faces found in calibration images")
    samples = [preprocess_crops(c[None]) for c in crops]   # batch of 1 each
    _quantize_and_save(_read_model(args.model), samples, _out_path(args.model, "int8", args.out), args.preset)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fp16", "int8-detector", "int8-embedder"):
        p = sub.add_parser(name)
        p.add_argument("model", type=Path, help="ONNX file or OpenVINO .xml")
        p.add_argument("--out", type=Path)
        if name != "fp16":
            p.add_argument("--calib", type=Path, required=True, help="folder of representative images")
            p.add_argument("-n", type=int, default=300, help="calibration sample count")
            p.add_argument("--preset", default="MIXED" if name == "int8-detector" else "PERFORMANCE",
                           choices=["PERFORMANCE", "MIXED"])
        if name == "int8-embedder":
            p.add_argument("--detector", type=Path, help="FP16 detector IR used to produce aligned crops")
            p.add_argument("--aligned", action="store_true", help="calib images are already aligned crops")
    args = ap.parse_args()
    {"fp16": cmd_fp16, "int8-detector": cmd_int8_detector, "int8-embedder": cmd_int8_embedder}[args.cmd](args)


if __name__ == "__main__":
    main()
