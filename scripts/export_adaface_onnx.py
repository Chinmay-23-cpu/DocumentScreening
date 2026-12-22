"""Offline AdaFace IR-101 ONNX exporter and verifier.

Zero network access. Supports:
  - --safetensors <file.safetensors> [--input-color rgb|bgr] (e.g. CVLFace safetensors)
  - --checkpoint <.ckpt> --adaface-repo <dir> (legacy mk-minchul/AdaFace checkpoint + net.py)
  - --verify-only <file.onnx> (contract, SHA-256, and CPU latency check)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_ir101(flip_bgr_to_rgb: bool):
    """Self-contained IR-101 backbone matching CVLFace models/iresnet/model.py."""
    import torch.nn as nn

    class _Flatten(nn.Module):
        def forward(self, x):
            return x.view(x.size(0), -1)

    class _BasicBlockIR(nn.Module):
        def __init__(self, in_channel: int, depth: int, stride: int) -> None:
            super().__init__()
            if in_channel == depth:
                self.shortcut_layer = nn.MaxPool2d(1, stride)
            else:
                self.shortcut_layer = nn.Sequential(
                    nn.Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                    nn.BatchNorm2d(depth),
                )
            self.res_layer = nn.Sequential(
                nn.BatchNorm2d(in_channel),
                nn.Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
                nn.BatchNorm2d(depth),
                nn.PReLU(depth),
                nn.Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
                nn.BatchNorm2d(depth),
            )

        def forward(self, x):
            return self.res_layer(x) + self.shortcut_layer(x)

    def _block(in_ch: int, depth: int, num_units: int, stride: int = 2):
        return [(in_ch, depth, stride)] + [(depth, depth, 1) for _ in range(num_units - 1)]

    class _Backbone(nn.Module):
        def __init__(self, flip: bool) -> None:
            super().__init__()
            self.flip = flip
            self.input_layer = nn.Sequential(
                nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False),
                nn.BatchNorm2d(64),
                nn.PReLU(64),
            )
            specs = [
                *_block(64, 64, 3),
                *_block(64, 128, 13),
                *_block(128, 256, 30),
                *_block(256, 512, 3),
            ]
            self.body = nn.Sequential(*[_BasicBlockIR(ic, d, s) for ic, d, s in specs])
            self.output_layer = nn.Sequential(
                nn.BatchNorm2d(512),
                nn.Dropout(0.4),
                _Flatten(),
                nn.Linear(512 * 7 * 7, 512),
                nn.BatchNorm1d(512, affine=False),
            )

        def forward(self, x):
            if self.flip:
                x = x.flip(1)
            x = self.input_layer(x)
            x = self.body(x)
            return self.output_layer(x)

    return _Backbone(flip=flip_bgr_to_rgb)


def verify_onnx(onnx_path: Path, *, runs: int = 5) -> dict[str, object]:
    """Verify ONNX input/output contract, SHA-256, file size, and CPU latency."""
    import onnxruntime as ort

    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]

    rng = np.random.default_rng(0)
    sample = rng.uniform(-1.0, 1.0, size=(1, 3, 112, 112)).astype(np.float32)

    session.run(None, {inp.name: sample})
    latencies: list[float] = []
    vec = None
    for _ in range(max(1, runs)):
        t0 = time.monotonic()
        vec = np.asarray(session.run(None, {inp.name: sample})[0], dtype=np.float32).reshape(-1)
        latencies.append((time.monotonic() - t0) * 1000.0)

    if vec is None or vec.shape != (512,):
        raise RuntimeError(f"Unexpected embedding shape {None if vec is None else vec.shape}; expected (512,).")
    if not np.isfinite(vec).all():
        raise RuntimeError("ONNX output contains NaN or Inf values.")

    return {
        "onnx_path": str(onnx_path),
        "size_bytes": onnx_path.stat().st_size,
        "sha256": _sha256(onnx_path),
        "input_name": inp.name,
        "input_shape": list(inp.shape),
        "output_name": out.name,
        "output_shape": list(out.shape),
        "embedding_dim": int(vec.shape[0]),
        "median_cpu_ms": round(float(np.median(latencies)), 2),
    }


def _export_and_check(
    model,
    source_path: Path,
    output_path: Path,
    *,
    opset: int = 17,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    import onnxruntime as ort
    import torch

    model.eval()
    rng = np.random.default_rng(42)
    dummy_np = rng.uniform(-1.0, 1.0, size=(1, 3, 112, 112)).astype(np.float32)
    dummy = torch.from_numpy(dummy_np)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        pt_out = model(dummy)
        if isinstance(pt_out, (tuple, list)):
            pt_out = pt_out[0]
        pt_vec = pt_out.cpu().numpy().astype(np.float32).reshape(-1)
        torch.onnx.export(
            model,
            dummy,
            str(output_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["embedding"],
            dynamo=False,
        )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(output_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    ort_vec = np.asarray(
        session.run(None, {session.get_inputs()[0].name: dummy_np})[0], dtype=np.float32
    ).reshape(-1)

    max_abs_diff = float(np.max(np.abs(pt_vec - ort_vec)))
    pt_norm = pt_vec / max(1e-12, float(np.linalg.norm(pt_vec)))
    ort_norm = ort_vec / max(1e-12, float(np.linalg.norm(ort_vec)))
    cos_sim = float(np.clip(np.dot(pt_norm, ort_norm), -1.0, 1.0))

    info = verify_onnx(output_path)
    info.update({
        "source_sha256": _sha256(source_path),
        "opset": opset,
        "parity_max_abs_diff": max_abs_diff,
        "parity_cosine": cos_sim,
    })
    if extra:
        info.update(extra)
    if max_abs_diff > 1e-4 or cos_sim < 0.99999:
        raise RuntimeError(
            f"PyTorch/ONNX parity check failed: max_abs_diff={max_abs_diff:.6g}, cosine={cos_sim:.8f}"
        )
    return info


def export_safetensors_to_onnx(
    safetensors_path: Path,
    output_path: Path,
    *,
    input_color: str = "rgb",
    opset: int = 17,
) -> dict[str, object]:
    """Export CVLFace/AdaFace IR-101 safetensors to BGR-accepting ONNX with strict key loading."""
    from safetensors.torch import load_file

    if not safetensors_path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {safetensors_path}")

    raw_sd = load_file(str(safetensors_path), device="cpu")
    cleaned = {}
    for k, v in raw_sd.items():
        if k.startswith("model.net."):
            cleaned[k[len("model.net.") :]] = v
        elif k.startswith("model."):
            cleaned[k[len("model.") :]] = v
        else:
            cleaned[k] = v

    flip = input_color.lower() == "rgb"
    model = _build_ir101(flip_bgr_to_rgb=flip)
    model.load_state_dict(cleaned, strict=True)
    return _export_and_check(
        model,
        safetensors_path,
        output_path,
        opset=opset,
        extra={"source_color_space": input_color.upper(), "onnx_expects_color_space": "BGR"},
    )


def export_ckpt_to_onnx(
    checkpoint_path: Path,
    adaface_repo: Path,
    output_path: Path,
    *,
    opset: int = 17,
) -> dict[str, object]:
    """Export local AdaFace IR-101 .ckpt to ONNX and verify PyTorch/ORT parity."""
    import torch

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    net_file = adaface_repo / "net.py"
    if not net_file.is_file():
        raise FileNotFoundError(f"Expected net.py inside --adaface-repo: {net_file}")

    sys.path.insert(0, str(adaface_repo.resolve()))
    import net as adaface_net  # type: ignore[import-not-found]

    model = adaface_net.build_model("ir_101")
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    cleaned = {
        k[6:] if k.startswith("model.") else k: v
        for k, v in state_dict.items()
        if not k.startswith("head.")
    }
    model.load_state_dict(cleaned, strict=False)
    return _export_and_check(
        model,
        checkpoint_path,
        output_path,
        opset=opset,
        extra={"source_color_space": "BGR", "onnx_expects_color_space": "BGR"},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export or verify local AdaFace IR-101 ONNX weights.")
    parser.add_argument("--verify-only", type=Path, default=None, help="Verify an existing ONNX file.")
    parser.add_argument("--safetensors", type=Path, default=None, help="Local AdaFace IR-101 .safetensors path.")
    parser.add_argument(
        "--input-color",
        choices=["rgb", "bgr"],
        default="rgb",
        help="Color channel order the source weights were trained on (CVLFace uses rgb; legacy AdaFace uses bgr).",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Local AdaFace .ckpt path.")
    parser.add_argument("--adaface-repo", type=Path, default=None, help="Local mk-minchul/AdaFace dir containing net.py.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ocr_module/models/adaface_ir101.onnx"),
        help="Destination ONNX path (gitignored).",
    )
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    if args.verify_only is not None:
        result = verify_onnx(args.verify_only)
    elif args.safetensors is not None:
        result = export_safetensors_to_onnx(
            args.safetensors, args.output, input_color=args.input_color, opset=args.opset
        )
    elif args.checkpoint is not None and args.adaface_repo is not None:
        result = export_ckpt_to_onnx(args.checkpoint, args.adaface_repo, args.output, opset=args.opset)
    else:
        parser.error(
            "Pass --verify-only <onnx>, --safetensors <file>, or both --checkpoint <.ckpt> and --adaface-repo <dir>."
        )
        return 2

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
