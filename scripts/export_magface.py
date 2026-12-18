"""Export MagFace (IrvingMeng/MagFace, iResNet50/100) to ONNX with a dynamic batch dimension.

    git clone https://github.com/IrvingMeng/MagFace third_party/MagFace
    # download the MS1MV2 iResNet50 or iResNet100 checkpoint linked in that repo's README
    python scripts/export_magface.py --repo third_party/MagFace \
        --weights weights/magface_iresnet50_MS1MV2_ddp_fp32.pth --arch iresnet50

The exported network outputs the *raw* 512-D feature; its L2 norm is MagFace's quality score.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _common import ROOT, export_onnx, load_state_dict, load_strict, strip_prefixes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True, help="clone of IrvingMeng/MagFace")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--arch", default="iresnet50", choices=["iresnet18", "iresnet50", "iresnet100"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--trust-checkpoint", action="store_true", help="allow full (unsafe) unpickling")
    args = ap.parse_args()

    import torch

    sys.path.insert(0, str(args.repo.resolve()))
    from models import iresnet  # noqa: E402  (from the cloned repo)

    net = getattr(iresnet, args.arch)(pretrained=False, num_classes=512)
    # Training checkpoints wrap the backbone as features.module.* (DDP) or features.*
    state = strip_prefixes(load_state_dict(args.weights, args.trust_checkpoint),
                           ("features.module.", "module.features.", "features.", "module."))
    load_strict(net, state, "MagFace")

    out = args.out or ROOT / "models" / "onnx" / f"magface_{args.arch}.onnx"
    dummy = torch.zeros(2, 3, 112, 112)
    export_onnx(net, dummy, out, ["input"], ["embedding"], dynamic_batch=True)


if __name__ == "__main__":
    main()
