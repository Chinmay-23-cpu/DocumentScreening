"""Tests for AdaFace runtime readiness checks."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from screening import readiness


def _mock_probe(monkeypatch, tmp_path: Path, modules: dict[str, bool]) -> None:
    fake_py = tmp_path / "python"
    fake_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(readiness, "ROOT", tmp_path)
    monkeypatch.setattr(readiness, "PYTHON", fake_py)
    monkeypatch.setattr(
        readiness.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout=json.dumps(modules), stderr=""
        ),
    )


def test_readiness_flags_ckpt_without_net_runtime(monkeypatch, tmp_path: Path) -> None:
    models = tmp_path / "ocr_module/models"
    models.mkdir(parents=True)
    (models / "adaface_ir101_webface12m.ckpt").write_bytes(b"ckpt")
    _mock_probe(monkeypatch, tmp_path, {"onnxruntime": True, "torch": True, "net": False})
    inv = readiness.components()
    assert inv["adaface"] is False
    assert inv["adaface_backend"] == "ckpt_missing_runtime"


def test_readiness_accepts_onnx_and_pytorch_when_complete(monkeypatch, tmp_path: Path) -> None:
    models = tmp_path / "ocr_module/models"
    models.mkdir(parents=True)
    (models / "adaface_ir101_webface12m.ckpt").write_bytes(b"ckpt")
    _mock_probe(monkeypatch, tmp_path, {"onnxruntime": True, "torch": True, "net": True})
    inv_pt = readiness.components()
    assert inv_pt["adaface"] is True
    assert inv_pt["adaface_backend"] == "pytorch"

    (models / "adaface_ir101.onnx").write_bytes(b"onnx")
    _mock_probe(monkeypatch, tmp_path, {"onnxruntime": True, "torch": False, "net": False})
    inv_onnx = readiness.components()
    assert inv_onnx["adaface"] is True
    assert inv_onnx["adaface_backend"] == "onnx"
