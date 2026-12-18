"""5-point similarity alignment to the standard ArcFace/MagFace 112x112 template."""

from __future__ import annotations

import cv2
import numpy as np

ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
CROP_SIZE = 112


def similarity_matrix(landmarks: np.ndarray) -> np.ndarray:
    m, _ = cv2.estimateAffinePartial2D(np.asarray(landmarks, np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS)
    if m is None:  # degenerate landmarks; fall back to least squares
        m, _ = cv2.estimateAffinePartial2D(np.asarray(landmarks, np.float32), ARCFACE_TEMPLATE, method=0)
    if m is None:
        raise ValueError("could not estimate alignment transform")
    return m


def align_face(img: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(img, similarity_matrix(landmarks), (CROP_SIZE, CROP_SIZE), borderValue=0.0)
