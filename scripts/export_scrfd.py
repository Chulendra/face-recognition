"""Export an official SCRFD checkpoint (InsightFace, mmdet-trained .pth) to ONNX - no mmdet needed.

    python scripts/export_scrfd.py --weights models/SCRFD_2.5G_KPS.pth --size 640

The architecture is rebuilt from the config embedded in the checkpoint (scripts/scrfd_net.py).
Face *recognition* needs the 5-point landmarks, i.e. the ``*_KPS`` checkpoints
(SCRFD_500M_KPS.pth, SCRFD_2.5G_KPS.pth, ...). Box-only checkpoints still export (detection-only,
for benchmarking) but the service refuses to start with them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT, export_onnx, load_state_dict, load_strict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True, help="official SCRFD .pth (mmdet checkpoint)")
    ap.add_argument("--size", type=int, default=640, help="square input size (multiple of 32)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--trust-checkpoint", action="store_true", help="allow full (unsafe) unpickling")
    args = ap.parse_args()
    if args.size % 32:
        raise SystemExit("--size must be a multiple of 32")

    import torch

    from scrfd_net import SCRFD, parse_model_config

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True) if not args.trust_checkpoint else \
        torch.load(args.weights, map_location="cpu", weights_only=False)
    if not (isinstance(ckpt, dict) and "meta" in ckpt and "config" in ckpt.get("meta", {})):
        raise SystemExit("checkpoint has no embedded mmdet config (meta['config']); is it an official SCRFD .pth?")
    net = SCRFD(parse_model_config(ckpt["meta"]["config"])).eval()
    state = load_state_dict(args.weights, args.trust_checkpoint)
    state = {k: v for k, v in state.items() if k != "bbox_head.integral.project"}   # DFL buffer, unused
    load_strict(net, state, "SCRFD")

    kind = "kps" if net.has_landmarks else "nokps"
    name = args.weights.stem.lower().removeprefix("scrfd_")          # SCRFD_2.5G_KPS -> 2.5g_kps
    out = args.out or ROOT / "models" / "onnx" / f"scrfd_{name}_{args.size}.onnx"
    names = ["scores", "boxes", "landmarks"] if net.has_landmarks else ["scores", "boxes"]
    export_onnx(net, torch.zeros(1, 3, args.size, args.size), out, ["input"], names, dynamic_batch=False)
    print(f"landmarks: {'yes' if net.has_landmarks else 'NO - detection-only, cannot drive recognition'} ({kind})")


if __name__ == "__main__":
    main()
