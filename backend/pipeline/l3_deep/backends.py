"""Layer 3.2 — Dual Inference Backend Adapter (NVIDIA Triton v2 + Local ONNX Runtime + Graceful Fallback)."""
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np


class InferenceBackendError(RuntimeError):
    pass


class BaseInferenceBackend:
    backend_name: str = "base"

    def infer(self, model_name: str, inputs: Dict[str, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
        raise NotImplementedError

    def is_model_ready(self, model_name: str) -> bool:
        return False


class LocalStubBackend(BaseInferenceBackend):
    """Zero-GPU local development backend: never fabricates DL scores, returns None cleanly."""
    backend_name = "local_stub"

    def infer(self, model_name: str, inputs: Dict[str, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
        return None

    def is_model_ready(self, model_name: str) -> bool:
        return False


class OnnxLocalBackend(BaseInferenceBackend):
    """Runs exported .onnx models locally via onnxruntime (CUDA if available, else CPU)."""
    backend_name = "onnx_local"

    def __init__(self, weights_dir: Path):
        self.weights_dir = Path(weights_dir)
        self._sessions: Dict[str, Any] = {}

    def _model_path(self, model_name: str) -> Path:
        return self.weights_dir / f"{model_name}.onnx"

    def is_model_ready(self, model_name: str) -> bool:
        try:
            import onnxruntime  # noqa: F401
        except Exception:
            return False
        return self._model_path(model_name).is_file()

    def _get_session(self, model_name: str):
        if model_name in self._sessions:
            return self._sessions[model_name]
        import onnxruntime as ort  # type: ignore

        path = self._model_path(model_name)
        if not path.is_file():
            return None
        providers = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in providers] or ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(path), providers=preferred)
        self._sessions[model_name] = sess
        return sess

    def infer(self, model_name: str, inputs: Dict[str, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
        try:
            sess = self._get_session(model_name)
            if sess is None:
                return None
            # Map inputs cleanly to session input names
            sess_in_names = [i.name for i in sess.get_inputs()]
            feed = {}
            for idx, name in enumerate(sess_in_names):
                if name in inputs:
                    feed[name] = inputs[name].astype(np.float32)
                else:
                    # Positional fallback if tensor name differs
                    vals = list(inputs.values())
                    feed[name] = vals[min(idx, len(vals) - 1)].astype(np.float32)
            out_names = [o.name for o in sess.get_outputs()]
            raw_outs = sess.run(out_names, feed)
            return {name: np.asarray(arr, dtype=np.float32) for name, arr in zip(out_names, raw_outs)}
        except Exception:
            return None


class TritonBackend(BaseInferenceBackend):
    """Connects to NVIDIA Triton Inference Server (gRPC via tritonclient OR stdlib HTTP v2 API)."""
    backend_name = "triton"

    def __init__(self, triton_url: str, timeout_sec: float = 8.0):
        self.triton_url = triton_url.strip().rstrip("/")
        self.timeout_sec = timeout_sec
        self._http_base = self.triton_url if self.triton_url.startswith("http") else f"http://{self.triton_url}"

    def is_model_ready(self, model_name: str) -> bool:
        try:
            req = urllib.request.Request(f"{self._http_base}/v2/models/{model_name}/ready", method="GET")
            with urllib.request.urlopen(req, timeout=min(2.0, self.timeout_sec)) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _infer_via_grpc(self, model_name: str, inputs: Dict[str, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
        try:
            import tritonclient.grpc as grpcclient  # type: ignore
        except Exception:
            return None
        try:
            host = self.triton_url.replace("http://", "").replace("https://", "")
            client = grpcclient.InferenceServerClient(url=host)
            t_inputs = []
            for name, arr in inputs.items():
                arr_f = np.ascontiguousarray(arr, dtype=np.float32)
                inp = grpcclient.InferInput(name, list(arr_f.shape), "FP32")
                inp.set_data_from_numpy(arr_f)
                t_inputs.append(inp)
            res = client.infer(model_name=model_name, inputs=t_inputs)
            outputs = {}
            for out_meta in res.get_response().outputs:
                outputs[out_meta.name] = np.asarray(res.as_numpy(out_meta.name), dtype=np.float32)
            return outputs
        except Exception:
            return None

    def _infer_via_http_v2(self, model_name: str, inputs: Dict[str, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
        """Standard KServe / Triton Inference Protocol v2 over HTTP using Python stdlib only."""
        try:
            payload = {
                "inputs": [
                    {
                        "name": name,
                        "shape": list(arr.shape),
                        "datatype": "FP32",
                        "data": arr.astype(np.float32).flatten().tolist(),
                    }
                    for name, arr in inputs.items()
                ]
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self._http_base}/v2/models/{model_name}/infer",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            outputs: Dict[str, np.ndarray] = {}
            for item in body.get("outputs", []):
                shape = item.get("shape", [])
                arr = np.array(item.get("data", []), dtype=np.float32)
                if shape:
                    arr = arr.reshape(shape)
                outputs[item["name"]] = arr
            return outputs
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
            return None

    def infer(self, model_name: str, inputs: Dict[str, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
        # Prefer gRPC when port 8001 is configured & tritonclient is installed; else HTTP v2
        if ":8001" in self.triton_url:
            grpc_out = self._infer_via_grpc(model_name, inputs)
            if grpc_out is not None:
                return grpc_out
        return self._infer_via_http_v2(model_name, inputs)


def get_inference_backend(
    backend_mode: str = "local_stub",
    triton_url: str = "localhost:8001",
    weights_dir: str = "weights",
) -> BaseInferenceBackend:
    mode = (backend_mode or "local_stub").strip().lower()
    if mode == "triton":
        return TritonBackend(triton_url=triton_url)
    if mode == "onnx_local":
        return OnnxLocalBackend(weights_dir=Path(weights_dir))
    return LocalStubBackend()
