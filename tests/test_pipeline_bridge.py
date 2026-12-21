"""Tests for POST /api/screen executing Stage 1 OCR strictly before Stage 2 SSIM."""

from __future__ import annotations

import base64
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine

from screening import pipeline_bridge, samples, storage
from screening.api import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "engine", create_engine("sqlite:///" + (tmp_path / "test.sqlite").as_posix()))
    monkeypatch.setenv("SCREENING_REVIEWER_PASSWORD", "test-only-reviewer")
    monkeypatch.setenv("SCREENING_ADMIN_PASSWORD", "test-only-admin")
    with TestClient(app) as c:
        yield c


def _login(client: TestClient) -> None:
    assert client.post("/api/login", json={"username": "reviewer", "password": "test-only-reviewer"}).status_code == 200


def _png_bytes(color=(120, 140, 160), size=(120, 160)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _data_url(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def test_screen_requires_auth(client: TestClient) -> None:
    resp = client.post("/api/screen", files={"front": ("f.png", _png_bytes(), "image/png")})
    assert resp.status_code == 401


def test_screen_runs_ocr_before_ssim_card_vs_qr_photo(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _login(client)
    order: list[str] = []
    portrait = _png_bytes((150, 130, 120), (100, 120))

    def fake_ocr(front_bytes, front_name, back_bytes, back_name):
        order.append("ocr")
        return (
            {
                "doc_type": "AADHAAR",
                "ocr": {"name": "AARAV MEHTA", "dob": "14/05/1992", "gender": "MALE", "last4": "0124"},
                "qr": {"name": "AARAV MEHTA", "dob": "14-05-1992", "gender": "MALE", "last4": "0124"},
                "match": {"overall": "ALL_MATCH"},
                "photo_match": {
                    "status": "SAME_PERSON_LIKELY",
                    "combined": 0.72,
                    "card_photo": _data_url(portrait),
                    "qr_photo": _data_url(portrait),
                },
            },
            "ocr_module_service",
        )

    orig_ssim = pipeline_bridge.run_ssim_stage

    def tracked_ssim(front_bytes, front_bgr, ocr_result):
        order.append("ssim")
        return orig_ssim(front_bytes, front_bgr, ocr_result)

    monkeypatch.setattr(pipeline_bridge, "run_ocr_stage", fake_ocr)
    monkeypatch.setattr(pipeline_bridge, "run_ssim_stage", tracked_ssim)

    resp = client.post("/api/screen", files={"front": ("front.png", _png_bytes(), "image/png")})
    assert resp.status_code == 200
    assert order == ["ocr", "ssim"]
    body = resp.json()
    assert body["pipeline"] == ["ocr", "ssim"]
    assert body["doc_type"] == "AADHAAR"
    assert body["stage_1_ocr"]["source"] == "ocr_module_service"
    assert body["stage_2_ssim"]["mode"] == "card_vs_qr_photo"
    assert body["stage_2_ssim"]["mean_ssim"] == pytest.approx(1.0, abs=1e-3)
    assert body["stage_2_ssim"]["diff_preview"].startswith("data:image/png;base64,")


def test_screen_runs_reference_template_ssim_for_registered_sample(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _login(client)
    monkeypatch.setattr(
        pipeline_bridge,
        "run_ocr_stage",
        lambda *_a: ({"doc_type": "PASSPORT"}, "ocr_module_service"),
    )
    raw = samples.sample_bytes("passport-discrepancy")
    resp = client.post("/api/screen", files={"front": ("passport.png", raw, "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["pipeline"] == ["ocr", "ssim"]
    assert body["stage_2_ssim"]["mode"] == "reference_template"
    assert 0.0 <= body["stage_2_ssim"]["mean_ssim"] <= 1.0
    assert body["stage_2_ssim"]["boxes_preview"].startswith("data:image/png;base64,")


def _jpeg_bytes(color=(120, 140, 160), size=(120, 160)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize(
    ("filename", "payload_fn", "mime"),
    [
        ("card.png", _png_bytes, "image/png"),
        ("card.jpg", _jpeg_bytes, "image/jpeg"),
        ("card.JPEG", _jpeg_bytes, "image/jpeg"),
        ("card", _jpeg_bytes, "application/octet-stream"),
    ],
)
def test_screen_accepts_png_jpg_jpeg(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    payload_fn,
    mime: str,
) -> None:
    _login(client)
    monkeypatch.setattr(
        pipeline_bridge,
        "run_ocr_stage",
        lambda *_a, **_kw: ({"doc_type": "PAN", "fields": {}}, "ocr_module_service"),
    )
    resp = client.post(
        "/api/screen",
        data={"doc_type": "pan"},
        files={"front": (filename, payload_fn(), mime)},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["doc_type"] == "PAN"


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("card.webp", _png_bytes()),
        ("card.bmp", _png_bytes()),
        ("card.tiff", _png_bytes()),
        ("card.gif", b"GIF89a\x01\x00\x01\x00"),
        ("renamed.png", b"RIFF\x00\x00\x00\x00WEBPfake"),
    ],
)
def test_screen_rejects_unsupported_formats(
    client: TestClient, filename: str, content: bytes
) -> None:
    _login(client)
    resp = client.post(
        "/api/screen",
        data={"doc_type": "pan"},
        files={"front": (filename, content, "image/png")},
    )
    assert resp.status_code == 400
    assert "PNG, JPG, or JPEG" in resp.json()["detail"]


def test_screen_enforces_two_images_for_aadhaar_and_one_for_pan(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _login(client)
    seen: list[tuple[str | None, bool]] = []

    def fake_ocr(_fb, _fn, bb, _bn, doc_type=None):
        seen.append((doc_type, bb is not None))
        if doc_type == "aadhaar":
            return ({"doc_type": "AADHAAR", "ocr": {}, "qr": {}, "match": {"overall": "ALL_MATCH"}}, "ocr_module_service")
        return ({"doc_type": "PAN", "fields": {"pan_number": {"value": "ABCPS1234K", "conf": 0.99}}}, "ocr_module_service")

    monkeypatch.setattr(pipeline_bridge, "run_ocr_stage", fake_ocr)

    # Aadhaar missing back -> 400
    r1 = client.post(
        "/api/screen",
        data={"doc_type": "aadhaar"},
        files={"front": ("front.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert r1.status_code == 400
    assert "two images" in r1.json()["detail"].lower()

    # Aadhaar with empty-filename zero-byte back -> still treated as missing -> 400
    r2 = client.post(
        "/api/screen",
        data={"doc_type": "aadhaar"},
        files={
            "front": ("front.jpg", _jpeg_bytes(), "image/jpeg"),
            "back": ("", b"", "application/octet-stream"),
        },
    )
    assert r2.status_code == 400

    # Aadhaar with front + back -> 200
    r3 = client.post(
        "/api/screen",
        data={"doc_type": "aadhaar"},
        files={
            "front": ("front.png", _png_bytes(), "image/png"),
            "back": ("back.jpeg", _jpeg_bytes(), "image/jpeg"),
        },
    )
    assert r3.status_code == 200
    assert r3.json()["doc_type"] == "AADHAAR"

    # PAN with back -> 400
    r4 = client.post(
        "/api/screen",
        data={"doc_type": "pan"},
        files={
            "front": ("pan.png", _png_bytes(), "image/png"),
            "back": ("extra.png", _png_bytes(), "image/png"),
        },
    )
    assert r4.status_code == 400
    assert "only one image" in r4.json()["detail"].lower()

    # PAN with empty-filename zero-byte back -> ignored -> 200
    r5 = client.post(
        "/api/screen",
        data={"doc_type": "pan"},
        files={
            "front": ("pan.jpg", _jpeg_bytes(), "image/jpeg"),
            "back": ("", b"", "application/octet-stream"),
        },
    )
    assert r5.status_code == 200
    assert r5.json()["doc_type"] == "PAN"

    # Invalid doc_type -> 400
    r6 = client.post(
        "/api/screen",
        data={"doc_type": "passport"},
        files={"front": ("p.png", _png_bytes(), "image/png")},
    )
    assert r6.status_code == 400
    assert seen == [("aadhaar", True), ("pan", False)]


def test_screen_pan_rejects_detected_aadhaar(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _login(client)
    monkeypatch.setattr(
        pipeline_bridge,
        "run_ocr_stage",
        lambda *_a, **_kw: ({"doc_type": "AADHAAR"}, "ocr_module_service"),
    )
    resp = client.post(
        "/api/screen",
        data={"doc_type": "pan"},
        files={"front": ("actually_aadhaar.jpg", _jpeg_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 400
    assert "aadhaar" in resp.json()["detail"].lower()


def test_call_ocr_http_routes_pan_directly_to_extract(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[tuple[str, str]] = []

    class FakeResp:
        status_code = 200

        def json(self):
            return {"doc_type": "PAN", "fields": {}}

    class FakeClient:
        def __init__(self, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def post(self, url, files):
            key = next(iter(files.keys()))
            called.append((url, files[key][2]))
            return FakeResp()

    monkeypatch.setattr(pipeline_bridge.httpx, "Client", FakeClient)
    result = pipeline_bridge._call_ocr_http(_jpeg_bytes(), "pan.jpg", None, None, doc_type="pan")
    assert result == {"doc_type": "PAN", "fields": {}}
    assert called == [("http://127.0.0.1:8001/api/extract", "image/jpeg")]


def test_call_ocr_subprocess_surfaces_exit_code_2_as_value_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    fake_py = tmp_path / "python"
    fake_py.write_text("", encoding="utf-8")
    monkeypatch.setattr(pipeline_bridge, "OCR_VENV_PYTHON", fake_py)

    class FakeProc:
        returncode = 2
        stdout = 'noisy warning\n{"error": "Aadhaar screening requires two images (front and back).", "status_code": 400}\n'
        stderr = ""

    monkeypatch.setattr(pipeline_bridge.subprocess, "run", lambda *_a, **_kw: FakeProc())
    with pytest.raises(ValueError, match="two images"):
        pipeline_bridge._call_ocr_subprocess(_png_bytes(), "front.png", None, None, doc_type="aadhaar")


def test_screen_flags_blurry_image_and_returns_layers(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _login(client)
    monkeypatch.setattr(
        pipeline_bridge,
        "run_ocr_stage",
        lambda *_a, **_kw: ({"doc_type": "PAN", "fields": {}, "validation": {}}, "ocr_module_service"),
    )
    resp = client.post(
        "/api/screen",
        data={"doc_type": "pan"},
        files={"front": ("blurry.png", _png_bytes((120, 120, 120), (160, 100)), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    blur = body["stage_1_ocr"]["blur_check"]
    assert blur["is_blurry"] is True
    assert blur["prompt_reupload"] is True
    assert "clear" in blur["message"].lower()

    layer_ids = [layer["id"] for layer in body["layers"]]
    for expected in ("original_front", "blur_map", "grayscale", "denoised", "threshold", "edges"):
        assert expected in layer_ids
    assert all(layer["src"].startswith("data:image/") for layer in body["layers"])


def test_assess_image_clarity_distinguishes_sharp_and_blurry() -> None:
    import cv2

    sharp = np.full((240, 380, 3), 255, dtype=np.uint8)
    for y in range(25, 220, 28):
        cv2.putText(sharp, "INCOME TAX DEPARTMENT PAN", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    blurry = cv2.GaussianBlur(sharp, (25, 25), 9.0)

    sharp_res = pipeline_bridge.assess_image_clarity(sharp, "front")
    blurry_res = pipeline_bridge.assess_image_clarity(blurry, "front")

    assert sharp_res["is_blurry"] is False
    assert sharp_res["status"] == "SHARP"
    assert blurry_res["is_blurry"] is True
    assert blurry_res["status"] == "BLURRY"
    assert sharp_res["laplacian_var"] > blurry_res["laplacian_var"]
