"""Face detectors on OpenVINO with numpy post-processing.

* RetinaFace (biubug6/Pytorch_Retinaface, MobileNet0.25)
* SCRFD (InsightFace), exported by scripts/export_scrfd.py

Both share thresholding, top-k, NMS, clipping and the size filter; only preprocessing and output
decoding differ. ``create_detector`` picks the family from the model's output heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import ceil
from pathlib import Path
from typing import Callable

import numpy as np

from facerec.vision.preprocess import letterbox

# cfg_mnet from Pytorch_Retinaface/data/config.py
MIN_SIZES = ((16, 32), (64, 128), (256, 512))
STEPS = (8, 16, 32)
VARIANCE = (0.1, 0.2)
MEAN_BGR = (104, 117, 123)
SCRFD_STRIDES = (8, 16, 32)


@dataclass(frozen=True)
class Detection:
    box: np.ndarray                # (4,) x1, y1, x2, y2 in original-image pixels
    landmarks: np.ndarray | None   # (5, 2) l-eye, r-eye, nose, l-mouth, r-mouth; None for box-only models
    score: float

    @property
    def area(self) -> float:
        return float(max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1]))


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.maximum(0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        h = np.maximum(0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = w * h
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, np.int64)


# ---- RetinaFace helpers -------------------------------------------------------------------------
def prior_boxes(height: int, width: int) -> np.ndarray:
    """Anchor centres/sizes normalised to [0, 1], in the exact order the network emits them."""
    anchors = []
    for step, sizes in zip(STEPS, MIN_SIZES):
        fh, fw = ceil(height / step), ceil(width / step)
        for i, j in product(range(fh), range(fw)):
            cx, cy = (j + 0.5) * step / width, (i + 0.5) * step / height
            for s in sizes:
                anchors.append((cx, cy, s / width, s / height))
    return np.asarray(anchors, np.float32)


def decode_boxes(loc: np.ndarray, priors: np.ndarray) -> np.ndarray:
    centers = priors[:, :2] + loc[:, :2] * VARIANCE[0] * priors[:, 2:]
    sizes = priors[:, 2:] * np.exp(loc[:, 2:] * VARIANCE[1])
    x1y1 = centers - sizes / 2
    return np.concatenate([x1y1, x1y1 + sizes], axis=1)


def decode_landmarks(pre: np.ndarray, priors: np.ndarray) -> np.ndarray:
    pts = pre.reshape(-1, 5, 2)
    return priors[:, None, :2] + pts * VARIANCE[0] * priors[:, None, 2:]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def preprocess_for_detector(img: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """RetinaFace: BGR uint8 image -> ([1,3,H,W] float32 mean-subtracted, letterbox scale)."""
    lb = letterbox(img, width, height, fill=MEAN_BGR)
    x = lb.image.astype(np.float32) - np.asarray(MEAN_BGR, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), lb.scale


def split_outputs(outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify RetinaFace (loc, conf, landmarks) by last dimension so export output order doesn't matter."""
    by_dim = {o.shape[-1]: o.reshape(-1, o.shape[-1]) for o in outputs}
    try:
        loc, conf, ldm = by_dim[4], by_dim[2], by_dim[10]
    except KeyError as exc:
        raise ValueError(f"unexpected RetinaFace outputs {[o.shape for o in outputs]}") from exc
    if not np.allclose(conf.sum(axis=1)[:16], 1.0, atol=1e-3):   # exported without softmax
        conf = _softmax(conf)
    return loc, conf, ldm


# ---- SCRFD helpers ------------------------------------------------------------------------------
def preprocess_for_scrfd(img: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """SCRFD: BGR uint8 -> ([1,3,H,W] RGB float32 (x-127.5)/128, letterbox scale). Matches InsightFace's
    reference inference (zero-pixel padding, image at the top-left)."""
    lb = letterbox(img, width, height, fill=(0, 0, 0))
    x = (lb.image[..., ::-1].astype(np.float32) - 127.5) / 128.0
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), lb.scale


def scrfd_anchor_centers(height: int, width: int, num_anchors: int) -> np.ndarray:
    """Anchor centres in canvas pixels, ordered stride -> row -> col -> anchor (the export order)."""
    centers = []
    for s in SCRFD_STRIDES:
        fh, fw = height // s, width // s
        xy = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).reshape(-1, 2).astype(np.float32) * s
        centers.append(np.repeat(xy, num_anchors, axis=0))
    return np.concatenate(centers)


def split_scrfd_outputs(outputs: list[np.ndarray]):
    by_dim = {o.shape[-1]: o.reshape(-1, o.shape[-1]) for o in outputs}
    if 1 not in by_dim or 4 not in by_dim:
        raise ValueError(f"unexpected SCRFD outputs {[o.shape for o in outputs]}")
    return by_dim[1][:, 0], by_dim[4], by_dim.get(10)


# ---- detectors ----------------------------------------------------------------------------------
Decoder = Callable[[np.ndarray], tuple[np.ndarray, "np.ndarray | None"]]


class _OpenVINODetector:
    """Shared plumbing: static-shape model, thresholding, top-k, NMS, clipping, size filter."""

    family = "base"
    has_landmarks = True
    default_score_threshold = 0.5

    def __init__(self, model_path: str | Path | None = None, *, device: str = "CPU",
                 num_threads: int | None = None, score_threshold: float | None = None,
                 nms_threshold: float = 0.4, pre_nms_topk: int = 750, max_faces: int = 20,
                 min_face_px: int = 20, compiled=None):
        if compiled is None:
            from facerec.vision.ov import CompiledModel
            compiled = CompiledModel(model_path, device, num_threads)
        self._model = compiled
        shape = compiled.input_partial_shape
        if shape.is_dynamic:
            raise ValueError(f"{self.family} must be exported with a static input shape, e.g. [1,3,640,640]")
        _, _, self.height, self.width = (d.get_length() for d in shape)
        self.score_threshold = self.default_score_threshold if score_threshold is None else score_threshold
        self.nms_threshold = nms_threshold
        self.pre_nms_topk = pre_nms_topk
        self.max_faces = max_faces
        self.min_face_px = min_face_px

    def preprocess(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        raise NotImplementedError

    def decode(self, outputs: list[np.ndarray]) -> tuple[np.ndarray, Decoder]:
        """-> (scores (N,), fn(idx) -> (boxes (k,4), landmarks (k,5,2) | None) in canvas pixels)."""
        raise NotImplementedError

    def postprocess(self, outputs: list[np.ndarray], scale: float,
                    image_hw: tuple[int, int] | None = None) -> list[Detection]:
        scores, decode_at = self.decode(outputs)
        cand = np.flatnonzero(scores > self.score_threshold)
        if cand.size == 0:
            return []
        cand = cand[np.argsort(scores[cand])[::-1][: self.pre_nms_topk]]
        boxes, lmks = decode_at(cand)
        boxes = boxes / scale
        lmks = None if lmks is None else lmks / scale
        keep = nms(boxes, scores[cand], self.nms_threshold)
        if image_hw is not None:   # boxes may extend past the frame for faces cut by the edge
            h, w = image_hw
            boxes = np.clip(boxes, 0, [w, h, w, h])
        out = []
        for k in keep:
            b = boxes[k]
            if min(b[2] - b[0], b[3] - b[1]) < self.min_face_px:
                continue
            lm = None if lmks is None else lmks[k].astype(np.float32)
            out.append(Detection(b.astype(np.float32), lm, float(scores[cand][k])))
            if len(out) >= self.max_faces:
                break
        return out

    def detect(self, img: np.ndarray) -> list[Detection]:
        x, scale = self.preprocess(img)
        return self.postprocess(self._model.infer(x), scale, img.shape[:2])


class RetinaFaceDetector(_OpenVINODetector):
    """biubug6/Pytorch_Retinaface: BGR minus mean, prior-box decoding, 2-class conf."""

    family = "retinaface"
    default_score_threshold = 0.6

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._priors = prior_boxes(self.height, self.width)

    def preprocess(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        return preprocess_for_detector(img, self.width, self.height)

    def decode(self, outputs):
        loc, conf, ldm = split_outputs(outputs)
        canvas = np.asarray([self.width, self.height], np.float32)

        def at(idx):
            return (decode_boxes(loc[idx], self._priors[idx]) * np.tile(canvas, 2),
                    decode_landmarks(ldm[idx], self._priors[idx]) * canvas)
        return conf[:, 1], at


class SCRFDDetector(_OpenVINODetector):
    """InsightFace SCRFD from scripts/export_scrfd.py: sigmoid scores, ltrb distance boxes and
    optional 5-point keypoint offsets, both already multiplied by their stride."""

    family = "scrfd"
    default_score_threshold = 0.5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.height % 32 or self.width % 32:
            raise ValueError("SCRFD input size must be a multiple of 32")
        outputs = self._model.compiled.outputs
        self.has_landmarks = any(o.get_partial_shape()[-1].get_length() == 10 for o in outputs)
        cells = sum((self.height // s) * (self.width // s) for s in SCRFD_STRIDES)
        n = outputs[0].get_partial_shape()[1].get_length()
        if n % cells:
            raise ValueError(f"SCRFD output length {n} does not match input {self.width}x{self.height}")
        self.num_anchors = n // cells
        self._centers = scrfd_anchor_centers(self.height, self.width, self.num_anchors)

    def preprocess(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        return preprocess_for_scrfd(img, self.width, self.height)

    def decode(self, outputs):
        scores, dist, kps = split_scrfd_outputs(outputs)

        def at(idx):
            c, d = self._centers[idx], dist[idx]
            boxes = np.concatenate([c - d[:, :2], c + d[:, 2:]], axis=1)
            lmks = None if kps is None else c[:, None, :] + kps[idx].reshape(-1, 5, 2)
            return boxes, lmks
        return scores, at


DETECTORS = {"retinaface": RetinaFaceDetector, "scrfd": SCRFDDetector}


def detect_family(model) -> str:
    """Tell families apart by output heads: RetinaFace has a 2-class conf, SCRFD a 1-dim score."""
    dims = {o.get_partial_shape()[-1].get_length() for o in model.outputs}
    if 2 in dims:
        return "retinaface"
    if 1 in dims and 4 in dims:
        return "scrfd"
    raise ValueError(f"cannot tell detector family from output dims {sorted(dims)}; set FACEREC_DETECTOR_TYPE")


def create_detector(model_path: str | Path | None = None, detector_type: str = "auto", *, device: str = "CPU",
                    num_threads: int | None = None, compiled=None, **kwargs) -> _OpenVINODetector:
    if compiled is None:
        from facerec.vision.ov import CompiledModel
        compiled = CompiledModel(model_path, device, num_threads)
    family = detect_family(compiled.compiled) if detector_type == "auto" else detector_type
    if family not in DETECTORS:
        raise ValueError(f"unknown detector type {family!r}; choose from {sorted(DETECTORS)} or 'auto'")
    return DETECTORS[family](compiled=compiled, **kwargs)
