"""RetinaFace (biubug6/Pytorch_Retinaface, MobileNet0.25) on OpenVINO, with numpy post-processing."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np

from facerec.vision.preprocess import letterbox

# cfg_mnet from Pytorch_Retinaface/data/config.py
MIN_SIZES = ((16, 32), (64, 128), (256, 512))
STEPS = (8, 16, 32)
VARIANCE = (0.1, 0.2)
MEAN_BGR = (104, 117, 123)


@dataclass(frozen=True)
class Detection:
    box: np.ndarray        # (4,) x1, y1, x2, y2 in original-image pixels
    landmarks: np.ndarray  # (5, 2) left eye, right eye, nose, left mouth, right mouth
    score: float

    @property
    def area(self) -> float:
        return float(max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1]))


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


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def preprocess_for_detector(img: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """BGR uint8 image -> ([1,3,H,W] float32 mean-subtracted, letterbox scale)."""
    lb = letterbox(img, width, height, fill=MEAN_BGR)
    x = lb.image.astype(np.float32) - np.asarray(MEAN_BGR, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), lb.scale


def split_outputs(outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify (loc, conf, landmarks) by last dimension so export output order doesn't matter."""
    by_dim = {o.shape[-1]: o.reshape(-1, o.shape[-1]) for o in outputs}
    try:
        loc, conf, ldm = by_dim[4], by_dim[2], by_dim[10]
    except KeyError as exc:
        raise ValueError(f"unexpected RetinaFace outputs {[o.shape for o in outputs]}") from exc
    if not np.allclose(conf.sum(axis=1)[:16], 1.0, atol=1e-3):   # exported without softmax
        conf = _softmax(conf)
    return loc, conf, ldm


class RetinaFaceDetector:
    def __init__(self, model_path: str | Path | None = None, *, device: str = "CPU",
                 num_threads: int | None = None, score_threshold: float = 0.6,
                 nms_threshold: float = 0.4, pre_nms_topk: int = 750, max_faces: int = 20,
                 min_face_px: int = 20, compiled=None):
        if compiled is None:
            from facerec.vision.ov import CompiledModel
            compiled = CompiledModel(model_path, device, num_threads)
        self._model = compiled
        shape = compiled.input_partial_shape
        if shape.is_dynamic:
            raise ValueError("RetinaFace must be exported with a static input shape, e.g. [1,3,640,640]")
        _, _, self.height, self.width = (d.get_length() for d in shape)
        self._priors = prior_boxes(self.height, self.width)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.pre_nms_topk = pre_nms_topk
        self.max_faces = max_faces
        self.min_face_px = min_face_px

    def preprocess(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        return preprocess_for_detector(img, self.width, self.height)

    def postprocess(self, outputs: list[np.ndarray], scale: float,
                    image_hw: tuple[int, int] | None = None) -> list[Detection]:
        loc, conf, ldm = split_outputs(outputs)
        scores = conf[:, 1]
        cand = np.flatnonzero(scores > self.score_threshold)
        if cand.size == 0:
            return []
        cand = cand[np.argsort(scores[cand])[::-1][: self.pre_nms_topk]]
        canvas = np.asarray([self.width, self.height], np.float32)
        boxes = decode_boxes(loc[cand], self._priors[cand]) * np.tile(canvas, 2) / scale
        lmks = decode_landmarks(ldm[cand], self._priors[cand]) * canvas / scale
        keep = nms(boxes, scores[cand], self.nms_threshold)
        if image_hw is not None:   # boxes may extend past the frame for faces cut by the edge
            h, w = image_hw
            boxes = np.clip(boxes, 0, [w, h, w, h])
        out = []
        for k in keep:
            b = boxes[k]
            if min(b[2] - b[0], b[3] - b[1]) < self.min_face_px:
                continue
            out.append(Detection(b.astype(np.float32), lmks[k].astype(np.float32), float(scores[cand][k])))
            if len(out) >= self.max_faces:
                break
        return out

    def detect(self, img: np.ndarray) -> list[Detection]:
        x, scale = self.preprocess(img)
        return self.postprocess(self._model.infer(x), scale, img.shape[:2])
