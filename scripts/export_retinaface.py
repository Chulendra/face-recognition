"""Export RetinaFace-MobileNet0.25 (biubug6/Pytorch_Retinaface) to ONNX with a static input shape.

    git clone https://github.com/biubug6/Pytorch_Retinaface third_party/Pytorch_Retinaface
    # download mobilenet0.25_Final.pth from that repo's README (Google Drive / Baidu link)
    python scripts/export_retinaface.py --repo third_party/Pytorch_Retinaface \
        --weights weights/mobilenet0.25_Final.pth --size 640

Output heads are (loc [1,N,4], conf [1,N,2] softmaxed, landmarks [1,N,10]); see facerec/vision/detector.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _common import ROOT, export_onnx, load_state_dict, load_strict, strip_prefixes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True, help="clone of biubug6/Pytorch_Retinaface")
    ap.add_argument("--weights", type=Path, required=True, help="mobilenet0.25_Final.pth")
    ap.add_argument("--size", type=int, default=640, choices=[480, 640], help="square input size")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--trust-checkpoint", action="store_true", help="allow full (unsafe) unpickling")
    args = ap.parse_args()

    import torch

    sys.path.insert(0, str(args.repo.resolve()))
    from data.config import cfg_mnet          # noqa: E402  (from the cloned repo)
    from models.retinaface import RetinaFace  # noqa: E402

    cfg = dict(cfg_mnet, pretrain=False)       # don't try to load the ImageNet backbone file
    net = RetinaFace(cfg=cfg, phase="test")    # phase="test" applies softmax to the conf head
    state = strip_prefixes(load_state_dict(args.weights, args.trust_checkpoint), ("module.",))
    load_strict(net, state, "RetinaFace")

    out = args.out or ROOT / "models" / "onnx" / f"retinaface_mnet025_{args.size}.onnx"
    dummy = torch.zeros(1, 3, args.size, args.size)
    export_onnx(net, dummy, out, ["input"], ["loc", "conf", "landmarks"], dynamic_batch=False)


if __name__ == "__main__":
    main()
