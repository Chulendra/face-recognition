import numpy as np
import openvino as ov
import openvino.opset13 as ops

from facerec.vision.align import ARCFACE_TEMPLATE, align_face, similarity_matrix
from facerec.vision.detector import RetinaFaceDetector, nms, prior_boxes
from facerec.vision.embedder import MagFaceEmbedder
from facerec.vision.ov import CompiledModel
from facerec.vision.preprocess import letterbox


def test_prior_count_matches_retinaface_640():
    # 80*80*2 + 40*40*2 + 20*20*2
    assert prior_boxes(640, 640).shape == (16800, 4)


def test_letterbox_keeps_aspect_and_top_left():
    img = np.full((360, 1280, 3), 255, np.uint8)
    lb = letterbox(img, 640, 640)
    assert lb.scale == 0.5 and lb.image.shape == (640, 640, 3)
    assert lb.image[179, 639].tolist() == [255, 255, 255] and lb.image[181, 0].tolist() == [0, 0, 0]


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], np.float32)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.4)
    assert keep.tolist() == [0, 2]


def test_alignment_identity_on_template():
    m = similarity_matrix(ARCFACE_TEMPLATE * 2)
    np.testing.assert_allclose(m, [[0.5, 0, 0], [0, 0.5, 0]], atol=1e-3)
    assert align_face(np.zeros((224, 224, 3), np.uint8), ARCFACE_TEMPLATE * 2).shape == (112, 112, 3)


def _fake_retinaface(size: int, planted: int) -> ov.Model:
    """Static [1,3,S,S] model emitting constant loc/conf/landmark heads with one confident anchor."""
    n = len(prior_boxes(size, size))
    loc = np.zeros((1, n, 4), np.float32)
    conf = np.tile(np.array([1.0, 0.0], np.float32), (1, n, 1))
    conf[0, planted] = [0.05, 0.95]
    ldm = np.zeros((1, n, 10), np.float32)
    x = ops.parameter([1, 3, size, size], np.float32, name="input")
    zero = ops.multiply(ops.reduce_sum(x, [0, 1, 2, 3], keep_dims=False), ops.constant(np.float32(0)))
    outs = [ops.add(ops.constant(a), zero) for a in (loc, conf, ldm)]
    return ov.Model(outs, [x], "fake_retinaface")


def test_detector_decodes_planted_anchor_through_openvino():
    size = 128
    priors = prior_boxes(size, size)
    # a 16px anchor centred at canvas (36, 36): fully inside the 512x256 image after scaling by 4
    planted = int(np.flatnonzero((priors[:, 2] * size == 16) & np.isclose(priors[:, 0] * size, 36)
                                 & np.isclose(priors[:, 1] * size, 36))[0])
    det = RetinaFaceDetector(compiled=CompiledModel(_fake_retinaface(size, planted)), min_face_px=10)
    img = np.zeros((256, 512, 3), np.uint8)   # letterbox scale = 0.25
    faces = det.detect(img)
    assert len(faces) == 1
    cx, cy, w, _ = priors[planted] * size / 0.25
    np.testing.assert_allclose(faces[0].box, [cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2], atol=1e-2)
    np.testing.assert_allclose(faces[0].landmarks, np.tile([cx, cy], (5, 1)), atol=1e-2)
    assert abs(faces[0].score - 0.95) < 1e-5

    # a 128px anchor near the corner extends past the frame and must be clipped to it
    corner = int(np.flatnonzero((priors[:, 2] * size == 128) & np.isclose(priors[:, 0] * size, 8)
                                & np.isclose(priors[:, 1] * size, 8))[0])
    det = RetinaFaceDetector(compiled=CompiledModel(_fake_retinaface(size, corner)), min_face_px=10)
    box = det.detect(img)[0].box
    assert box.min() >= 0 and box[2] <= 512 and box[3] <= 256


def _fake_magface() -> ov.Model:
    x = ops.parameter(ov.PartialShape([-1, 3, 112, 112]), np.float32, name="input")
    pooled = ops.reduce_mean(x, [2, 3], keep_dims=False)                     # (N, 3)
    w = np.random.default_rng(0).standard_normal((3, 512)).astype(np.float32) * 40
    return ov.Model([ops.matmul(pooled, ops.constant(w), False, False)], [x], "fake_magface")


def test_embedder_dynamic_batch_norms_and_unit_vectors():
    emb = MagFaceEmbedder(compiled=CompiledModel(_fake_magface()))
    assert emb.dynamic_batch
    crops = np.stack([np.full((112, 112, 3), v, np.uint8) for v in (50, 200, 255)])
    vecs, norms = emb.embed(crops)
    assert vecs.shape == (3, 512)
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert norms[0] < norms[1] < norms[2]       # brighter -> larger magnitude in this toy model
    single, _ = emb.embed(crops[1])
    np.testing.assert_allclose(single[0], vecs[1], atol=1e-5)
