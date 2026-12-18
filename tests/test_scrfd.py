import sys
from pathlib import Path

import numpy as np
import openvino as ov
import openvino.opset13 as ops
import pytest

from facerec.vision.detector import (RetinaFaceDetector, SCRFDDetector, create_detector, detect_family,
                                     scrfd_anchor_centers)
from facerec.vision.ov import CompiledModel

ROOT = Path(__file__).resolve().parent.parent
SIZE = 128                  # 16x16 + 8x8 + 4x4 cells, 2 anchors each
N = (16 * 16 + 8 * 8 + 4 * 4) * 2


def _fake_scrfd(planted: int, dist, kps=None, with_kps=True) -> ov.Model:
    """Static [1,3,S,S] model emitting constant SCRFD heads with one confident anchor."""
    scores = np.full((1, N, 1), 0.01, np.float32)
    scores[0, planted] = 0.9
    boxes = np.zeros((1, N, 4), np.float32)
    boxes[0, planted] = dist
    heads = [scores, boxes]
    if with_kps:
        k = np.zeros((1, N, 10), np.float32)
        k[0, planted] = kps
        heads.append(k)
    x = ops.parameter([1, 3, SIZE, SIZE], np.float32, name="input")
    zero = ops.multiply(ops.reduce_sum(x, [0, 1, 2, 3], keep_dims=False), ops.constant(np.float32(0)))
    return ov.Model([ops.add(ops.constant(h), zero) for h in heads], [x], "fake_scrfd")


def test_anchor_centers_order():
    c = scrfd_anchor_centers(SIZE, SIZE, 2)
    assert c.shape == (N, 2)
    np.testing.assert_array_equal(c[:4], [[0, 0], [0, 0], [8, 0], [8, 0]])   # (row0,col0)x2, (row0,col1)x2
    np.testing.assert_array_equal(c[32], [0, 8])                              # row 1 starts after 16 cols x 2
    np.testing.assert_array_equal(c[2 * 256], [0, 0])                         # stride-16 level starts at origin


def test_scrfd_decodes_boxes_and_landmarks_through_openvino():
    centers = scrfd_anchor_centers(SIZE, SIZE, 2)
    planted = 2 * (5 * 16 + 6) + 1          # stride 8, row 5, col 6, anchor 1 -> centre (48, 40)
    cx, cy = centers[planted]
    assert (cx, cy) == (48, 40)
    kps = np.array([-6, -4, 6, -4, 0, 0, -5, 6, 5, 6], np.float32)
    det = SCRFDDetector(compiled=CompiledModel(_fake_scrfd(planted, [10, 12, 14, 16], kps)), min_face_px=5)
    assert det.has_landmarks and det.num_anchors == 2 and det.score_threshold == 0.5
    img = np.zeros((256, 512, 3), np.uint8)         # letterbox scale 0.25
    (face,) = det.detect(img)
    np.testing.assert_allclose(face.box, np.array([cx - 10, cy - 12, cx + 14, cy + 16]) / 0.25, atol=1e-3)
    np.testing.assert_allclose(face.landmarks, (np.array([cx, cy]) + kps.reshape(5, 2)) / 0.25, atol=1e-3)
    assert abs(face.score - 0.9) < 1e-6


def test_box_only_scrfd_has_no_landmarks():
    det = SCRFDDetector(compiled=CompiledModel(_fake_scrfd(10, [8, 8, 8, 8], with_kps=False)), min_face_px=1)
    assert not det.has_landmarks
    (face,) = det.detect(np.zeros((128, 128, 3), np.uint8))
    assert face.landmarks is None


def test_family_detection_and_factory():
    from .test_vision import _fake_retinaface

    rf = CompiledModel(_fake_retinaface(128, 0))
    sc = CompiledModel(_fake_scrfd(0, [1, 1, 1, 1]))
    assert detect_family(rf.compiled) == "retinaface" and detect_family(sc.compiled) == "scrfd"
    assert isinstance(create_detector(compiled=rf), RetinaFaceDetector)
    assert isinstance(create_detector(compiled=sc), SCRFDDetector)
    assert create_detector(compiled=rf, score_threshold=0.3).score_threshold == 0.3
    with pytest.raises(ValueError, match="unknown detector type"):
        create_detector(compiled=sc, detector_type="yolo")


def test_service_refuses_detector_without_landmarks(tmp_path, monkeypatch):
    from pydantic import SecretStr

    from facerec.api import build_service
    from facerec.config import Settings
    from facerec.crypto import generate_key_b64

    xml = tmp_path / "scrfd_nokps.xml"
    ov.save_model(_fake_scrfd(0, [1, 1, 1, 1], with_kps=False), xml)
    s = Settings(_env_file=None, detector_model=xml, master_keys=SecretStr(f"1:{generate_key_b64()}"))
    with pytest.raises(RuntimeError, match="no 5-point landmarks"):
        build_service(s)


# ---- PyTorch re-implementation vs the official checkpoints (skipped without torch/weights) ---------
def _scrfd_net():
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "scripts"))
    import scrfd_net
    return scrfd_net


def test_config_parser_is_literal_only():
    net = _scrfd_net()
    cfg = net.parse_model_config("x = 1\nmodel = dict(backbone=dict(type='A', planes=[1, 2]), t=(1, -2), r=1.0 / 9)\n")
    assert cfg == {"backbone": {"type": "A", "planes": [1, 2]}, "t": (1, -2), "r": 1 / 9}
    with pytest.raises(ValueError):
        net.parse_model_config("model = dict(a=__import__('os').system('echo hi'))")


@pytest.mark.parametrize("name", ["SCRFD_500M", "SCRFD_2.5G", "SCRFD_500M_KPS", "SCRFD_2.5G_KPS"])
def test_reimplementation_strict_loads_official_weights(name):
    net_mod = _scrfd_net()
    import torch

    path = ROOT / "models" / f"{name}.pth"
    if not path.exists():
        pytest.skip(f"{path.name} not present")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = net_mod.SCRFD(net_mod.parse_model_config(ck["meta"]["config"])).eval()
    sd = {k: v for k, v in ck["state_dict"].items() if k != "bbox_head.integral.project"}
    net.load_state_dict(sd, strict=True)
    outs = net(torch.zeros(1, 3, 640, 640))
    n = (80 * 80 + 40 * 40 + 20 * 20) * 2
    assert [tuple(o.shape) for o in outs] == [(1, n, 1), (1, n, 4)] + ([(1, n, 10)] if net.has_landmarks else [])
    assert net.has_landmarks == name.endswith("KPS")
