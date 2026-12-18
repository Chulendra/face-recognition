"""OpenVINO compile helper tuned for single-request latency."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import openvino as ov

_core: ov.Core | None = None
_core_lock = threading.Lock()


def get_core() -> ov.Core:
    global _core
    with _core_lock:
        if _core is None:
            _core = ov.Core()
        return _core


def latency_config(num_threads: int | None = None) -> dict[str, str]:
    cfg = {
        "PERFORMANCE_HINT": "LATENCY",
        "NUM_STREAMS": "1",
        "ENABLE_CPU_PINNING": "YES",
    }
    if num_threads:
        cfg["INFERENCE_NUM_THREADS"] = str(num_threads)
    return cfg


class CompiledModel:
    """A compiled model plus one infer request per calling thread (requests are not thread-safe)."""

    def __init__(self, model: str | Path | ov.Model, device: str = "CPU", num_threads: int | None = None):
        core = get_core()
        if not isinstance(model, ov.Model):
            path = Path(model)
            if not path.exists():
                raise FileNotFoundError(f"OpenVINO model not found: {path}")
            model = core.read_model(path)
        self.model = model
        config = latency_config(num_threads) if device.upper().startswith("CPU") else {"PERFORMANCE_HINT": "LATENCY"}
        self.compiled = core.compile_model(model, device, config)
        self._local = threading.local()

    @property
    def input_partial_shape(self) -> ov.PartialShape:
        return self.compiled.input(0).get_partial_shape()

    def _request(self) -> ov.InferRequest:
        req = getattr(self._local, "req", None)
        if req is None:
            req = self.compiled.create_infer_request()
            self._local.req = req
        return req

    def infer(self, tensor: np.ndarray) -> list[np.ndarray]:
        req = self._request()
        req.infer({0: tensor})
        # copy: output tensors are reused by the next infer() on this request
        return [req.get_output_tensor(i).data.copy() for i in range(len(self.compiled.outputs))]
