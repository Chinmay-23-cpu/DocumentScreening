"""Mocked subprocess unit tests for pan_qr_adapter."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ocr_module import pan_qr_adapter
from ocr_module.pan_qr_adapter import decode_qr_string, decode_v2_string
from ocr_module.tests.pan._synthetic_v2 import make_test_webp

DUMMY_V2 = "1" * 700


def _write_fake_output(cwd: Path, pii: dict[str, Any] | None, webp: bytes | None, folder_name: str = "1700000000.1") -> None:
    out_dir = cwd / "output" / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if pii is not None:
        (out_dir / "output.json").write_text(json.dumps(pii), encoding="utf-8")
    if webp is not None:
        (out_dir / "image.webp").write_bytes(webp)


def _ok_pii(**overrides: str) -> dict[str, str]:
    base = {
        "PAN": "ABCPS1234K",
        "Name": "PRIYA SHARMA",
        "FName": "RAJESH SHARMA",
        "DOB": "22/03/1995",
    }
    base.update(overrides)
    return base


def test_adapter_ok_and_temp_dir_cleaned(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")
    seen_cwds: list[Path] = []

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        assert shell is False
        assert "--verify" in cmd
        assert timeout == 20.0
        seen_cwds.append(Path(cwd))
        _write_fake_output(Path(cwd), _ok_pii(), make_test_webp(96, 120))
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="INFO | Signature successfully verified!\n"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=fake_main)

    assert res.status == "OK"
    assert res.version == "v2"
    assert res.signature_verified is True
    assert res.fields["parent_name"] == "RAJESH SHARMA"
    assert res.photo_bytes is not None and res.photo_bytes.startswith(b"\x89PNG")
    assert res.photo_size == (96, 120)
    assert seen_cwds and not seen_cwds[0].exists()


def test_adapter_exit0_without_verify_line(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        _write_fake_output(Path(cwd), _ok_pii(), make_test_webp())
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="INFO | Files saved\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=fake_main)

    assert res.status == "OK"
    assert res.signature_verified is None
    assert "SIGNATURE_NOT_CHECKED" in res.raw_meta["warnings"]


def test_adapter_bad_signature_reruns_without_verify(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")
    calls: list[list[str]] = []
    cwds: list[Path] = []

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        calls.append(list(cmd))
        cwds.append(Path(cwd))
        if "--verify" in cmd:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="ecdsa.keys.BadSignatureError: Signature verification failed\n"
            )
        _write_fake_output(Path(cwd), _ok_pii(), make_test_webp(96, 120))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="INFO | Files saved\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=fake_main)

    assert len(calls) == 2
    assert "--verify" in calls[0]
    assert "--verify" not in calls[1]
    assert res.status == "OK"
    assert res.signature_verified is False
    assert "SIGNATURE_INVALID" in res.raw_meta["warnings"]
    assert res.fields["pan"] == "ABCPS1234K"
    assert res.photo_size == (96, 120)
    assert all(not d.exists() for d in cwds)


def test_adapter_stream_error_sanitizes_message(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")
    secret_digits = "9" * 600

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr=f"construct.core.StreamError: failed near ABCPS1234K payload={secret_digits}\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(secret_digits, opanqr_main_path=fake_main)

    assert res.status == "QR_DECODE_FAILED"
    msg = res.raw_meta["message"]
    assert secret_digits not in msg
    assert "ABCPS1234K" not in msg
    assert "ABCPS****K" in msg
    assert "<redacted-digits>" in msg


def test_adapter_index_error_maps_to_partial_fields(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="IndexError: list index out of range\n"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=fake_main)
    assert res.status == "PARTIAL_FIELDS"
    assert "OPANQR_PII_INDEX_ERROR" in res.raw_meta["warnings"]


def test_adapter_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=fake_main)
    assert res.status == "QR_DECODE_FAILED"
    assert "timed out" in res.raw_meta["message"].lower()


def test_adapter_missing_output_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="Signature successfully verified!\n"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=fake_main)
    assert res.status == "QR_DECODE_FAILED"
    assert "output" in res.raw_meta["message"].lower()


def test_adapter_corrupt_photo_partial_fields(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        _write_fake_output(Path(cwd), _ok_pii(), b"not-a-valid-webp")
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="Signature successfully verified!\n"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=fake_main)
    assert res.status == "PARTIAL_FIELDS"
    assert res.photo_bytes is None
    assert res.photo_size is None
    assert "QR_PHOTO_CORRUPT" in res.raw_meta["warnings"]


def test_adapter_business_pan_and_bad_field_sanity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        _write_fake_output(
            Path(cwd),
            _ok_pii(PAN="ABCCS1234K", DOB="31/02/1995"),
            make_test_webp(),
        )
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="Signature successfully verified!\n"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=fake_main)
    assert res.status == "PARTIAL_FIELDS"
    assert "NON_INDIVIDUAL_PAN" in res.raw_meta["warnings"]
    assert "DOB_INVALID" in res.raw_meta["field_issues"]


def test_adapter_unknown_blob_layout_reads_output_json_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_main = tmp_path / "main.py"
    fake_main.write_text("# stub", encoding="utf-8")

    def fake_run(cmd, shell, cwd, capture_output, text, timeout):
        _write_fake_output(
            Path(cwd),
            _ok_pii(Name="SURESH R.", FName="KUMAR R."),
            make_test_webp(96, 120),
            folder_name="1700000999.9",
        )
        return subprocess.CompletedProcess(
            cmd, 0, stdout="", stderr="debug: unknown blob in part 1, PII in part 2\nSignature successfully verified!\n"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=fake_main)
    assert res.status == "OK"
    assert res.fields["name"] == "SURESH R."
    assert res.fields["parent_name"] == "KUMAR R."


def test_adapter_v1_returns_format_unsupported_with_unsigned_warning() -> None:
    res = decode_qr_string("PAN: ABCPS1234K\nName: PRIYA SHARMA\nDOB: 22/03/1995")
    assert res.status == "QR_FORMAT_UNSUPPORTED"
    assert res.version == "v1"
    assert res.signature_verified is None
    assert "QR_V1_UNSIGNED" in res.raw_meta["warnings"]


def test_adapter_never_raises_on_missing_entrypoint(tmp_path: Path) -> None:
    res = decode_v2_string(DUMMY_V2, opanqr_main_path=tmp_path / "nonexistent.py")
    assert res.status == "LIBRARY_ERROR"
