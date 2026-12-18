"""Shared helpers for the offline scripts (export, conversion, evaluation)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


SAFE_LEGACY_GLOBALS = {
    "collections OrderedDict", "torch._utils _rebuild_tensor_v2", "torch._utils _rebuild_parameter",
    *(f"torch {t}Storage" for t in ("Float", "Long", "Int", "Half", "Double", "Byte", "Bool", "Char", "Short")),
}


def legacy_pickle_globals(path: Path) -> set[str]:
    """Every global a pre-1.6 (non-zip) torch checkpoint would import, read without executing it.
    The legacy format is five consecutive pickles followed by raw storage bytes."""
    import io
    import pickletools

    buf, found = io.BytesIO(Path(path).read_bytes()), set()
    for _ in range(5):
        strings: list[str] = []
        for op, arg, _pos in pickletools.genops(buf):
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
                strings.append(arg)
            elif op.name == "GLOBAL":
                found.add(arg)
            elif op.name == "STACK_GLOBAL":
                found.add(" ".join(strings[-2:]))
            elif op.name in ("INST", "OBJ"):
                found.add(f"<{op.name}>")   # never allowed
            elif op.name == "STOP":
                break
    return found


def load_state_dict(path: Path, trust: bool):
    """Load a PyTorch checkpoint's weights. ``weights_only`` unless the user vouches for the file,
    because a full unpickle executes arbitrary code embedded in the checkpoint. Legacy (pre-1.6)
    files, which ``weights_only`` cannot read, are loaded only if a static scan shows they import
    nothing beyond tensor/OrderedDict rebuilders."""
    import torch

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=not trust)
    except Exception as exc:
        if trust:
            raise
        if "zipfile format" in str(exc):
            try:
                found = legacy_pickle_globals(path)
            except Exception:
                found = {"<unparseable>"}
            unsafe = found - SAFE_LEGACY_GLOBALS
            if not unsafe:
                print(f"{Path(path).name}: legacy format; static scan found only tensor globals, loading")
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                return ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            print(f"{Path(path).name}: legacy checkpoint imports non-tensor globals: {sorted(unsafe)}")
        raise SystemExit(
            f"Could not load {path} in safe weights-only mode ({type(exc).__name__}: {exc}).\n"
            "If you downloaded this checkpoint from the official repository and trust it, rerun with "
            "--trust-checkpoint.") from exc
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    return ckpt


def strip_prefixes(state: dict, prefixes: tuple[str, ...]) -> dict:
    """Use the first prefix (in priority order) that any key carries, and keep only keys under it.
    Training checkpoints put the backbone under e.g. ``features.module.`` and the classifier head
    at the top level (``fc.weight``); stripping naively would let the head overwrite the backbone's fc."""
    for p in prefixes:
        if any(k.startswith(p) for k in state):
            return {k[len(p):]: v for k, v in state.items() if k.startswith(p)}
    return dict(state)


def load_strict(model, state: dict, name: str) -> None:
    own = model.state_dict()
    filtered = {k: v for k, v in state.items() if k in own}
    missing = sorted(set(own) - set(filtered))
    if missing:
        raise SystemExit(f"{name}: checkpoint is missing {len(missing)} weights, e.g. {missing[:5]} "
                         "- wrong architecture or checkpoint?")
    ignored = len(state) - len(filtered)
    if ignored:
        print(f"{name}: ignored {ignored} checkpoint entries not used at inference (e.g. classifier head)")
    model.load_state_dict(filtered, strict=True)


def export_onnx(model, dummy, out: Path, input_names, output_names, dynamic_batch: bool, opset: int = 17) -> None:
    """Export with the TorchDynamo exporter, falling back to the TorchScript exporter."""
    import torch

    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dyn_axes = {input_names[0]: {0: "batch"}, **{o: {0: "batch"} for o in output_names}} if dynamic_batch else None
    try:
        kwargs = {}
        if dynamic_batch:
            kwargs["dynamic_shapes"] = ({0: torch.export.Dim("batch", min=1, max=64)},)
        torch.onnx.export(model, (dummy,), str(out), input_names=input_names, output_names=output_names,
                          opset_version=max(opset, 18), dynamo=True, external_data=False, **kwargs)
    except Exception as exc:  # older torch, or a graph dynamo can't trace
        print(f"dynamo export failed ({type(exc).__name__}: {exc}); retrying with the TorchScript exporter")
        torch.onnx.export(model, dummy, str(out), input_names=input_names, output_names=output_names,
                          opset_version=opset, dynamic_axes=dyn_axes, dynamo=False)
    print(f"wrote {out}")
