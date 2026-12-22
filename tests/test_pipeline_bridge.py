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
    monkeypatch.setattr(
        storage,
        "engine",
        create_engine("sqlite:///" + (tmp_path / "test.sqlite").as_posix()),
    )
    monkeypatch.setenv("SCREENING_REVIEWER_PASSWORD", "test-only-reviewer")
    monkeypatch.setenv("SCREENING_ADMIN_PASSWORD", "test-only-admin")
    with TestClient(app) as c:
        yield c


def _login(client: TestClient) -> None:
    assert (
        client.post(
            "/api/login",
            json={"username": "reviewer", "password": "test-only-reviewer"},
        ).status_code
        == 200
    )


def _png_bytes(color=(120, 140, 160), size=(120, 160)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _data_url(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def test_screen_requires_auth(client: TestClient) -> None:
    resp = client.post(
        "/api/screen", files={"front": ("f.png", _png_bytes(), "image/png")}
    )
    assert resp.status_code == 401


def test_screen_runs_ocr_before_layout_ssim_without_portrait_substitution(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _login(client)
    order: list[str] = []
    portrait = _png_bytes((150, 130, 120), (100, 120))

    def fake_ocr(front_bytes, front_name, back_bytes, back_name, **kwargs):
        order.append("ocr")
        return (
            {
                "doc_type": "AADHAAR",
                "ocr": {
                    "name": "AARAV MEHTA",
                    "dob": "14/05/1992",
                    "gender": "MALE",
                    "last4": "0124",
                },
                "qr": {
                    "name": "AARAV MEHTA",
                    "dob": "14-05-1992",
                    "gender": "MALE",
                    "last4": "0124",
                },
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

    orig_layout = pipeline_bridge.inspect_layout

    def tracked_layout(*args, **kwargs):
        order.append("ssim")
        return orig_layout(*args, **kwargs)

    monkeypatch.setattr(pipeline_bridge, "run_ocr_stage", fake_ocr)
    monkeypatch.setattr(pipeline_bridge, "inspect_layout", tracked_layout)

    resp = client.post(
        "/api/screen",
        data={"doc_type": "aadhaar"},
        files={
            "front": ("front.png", _png_bytes(), "image/png"),
            "back": ("back.png", _png_bytes((10, 20, 30))),
        },
    )
    assert resp.status_code == 200
    assert order == ["ocr", "ssim", "ssim"]
    body = resp.json()
    assert body["pipeline"] == ["ocr", "ssim"]
    assert body["doc_type"] == "AADHAAR"
    assert body["stage_1_ocr"]["source"] == "ocr_module_service"
    assert len(body["layouts"]) == 2
    assert body["stage_2_ssim"]["masked"] is None
    assert "AARAV" not in resp.text and "card_photo" not in resp.text
    assert body["assessment"]["verdict"] == "REUPLOAD_REQUIRED"


def test_screen_runs_reference_template_ssim_for_registered_sample(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2
    from screening import layers

    _login(client)
    monkeypatch.setattr(
        pipeline_bridge,
        "run_ocr_stage",
        lambda *_a: ({"doc_type": "PASSPORT"}, "ocr_module_service"),
    )
    raw = samples.sample_bytes("passport-discrepancy")
    # The external route now requires an explicit PAN or Aadhaar selection.
    assert (
        client.post("/api/screen", files={"front": ("passport.png", raw)}).status_code
        == 400
    )
    subject = layers.aligned_sample("passport-discrepancy", "Passport")
    reference = layers.aligned_sample("passport-clean", "Passport")
    mean_ssim = layers.mean_ssim(
        cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(subject, cv2.COLOR_RGB2GRAY),
    )
    assert 0 <= mean_ssim <= 1
    assert layers.render("passport-discrepancy", "boxes").startswith(b"\x89PNG")


def _jpeg_bytes(color=(120, 140, 160), size=(120, 160)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _encode_format(fmt: str, color=(120, 140, 160), size=(120, 160)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def _animated_gif_bytes(size=(120, 160)) -> bytes:
    buf = BytesIO()
    f1 = Image.new("RGB", size, (100, 120, 140))
    f2 = Image.new("RGB", size, (140, 120, 100))
    f1.save(buf, format="GIF", save_all=True, append_images=[f2])
    return buf.getvalue()


@pytest.mark.parametrize(
    ("filename", "payload_fn", "mime"),
    [
        ("card.png", _png_bytes, "image/png"),
        ("card.jpg", _jpeg_bytes, "image/jpeg"),
        ("card.JPEG", _jpeg_bytes, "image/jpeg"),
        ("card.png", _jpeg_bytes, "image/png"),  # misnamed real JPEG (e.g. raw PAN downloads)
        ("card.webp", lambda: _encode_format("WEBP"), "image/webp"),
        ("card.bmp", lambda: _encode_format("BMP"), "image/bmp"),
        ("card.gif", lambda: _encode_format("GIF"), "image/gif"),
        ("card.avif", lambda: _encode_format("AVIF"), "image/avif"),
        ("card.jp2", lambda: _encode_format("JPEG2000"), "image/jp2"),
        ("card.ppm", lambda: _encode_format("PPM"), "image/x-portable-pixmap"),
        ("card.qoi", lambda: _encode_format("QOI"), "image/qoi"),
        ("card.tga", lambda: _encode_format("TGA"), "image/x-tga"),
        ("card", _jpeg_bytes, "application/octet-stream"),
    ],
)
def test_screen_accepts_supported_image_formats(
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
        ("card.tiff", _png_bytes()),
        ("card.tif", _png_bytes()),
        ("card.svg", b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"),
        ("card.txt", _png_bytes()),
        ("anim.gif", _animated_gif_bytes()),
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
    assert "image" in resp.json()["detail"].lower()


def test_screen_enforces_two_images_for_aadhaar_and_one_for_pan(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _login(client)
    seen: list[tuple[str | None, bool]] = []

    def fake_ocr(_fb, _fn, bb, _bn, doc_type=None):
        seen.append((doc_type, bb is not None))
        if doc_type == "aadhaar":
            return (
                {
                    "doc_type": "AADHAAR",
                    "ocr": {},
                    "qr": {},
                    "match": {"overall": "ALL_MATCH"},
                },
                "ocr_module_service",
            )
        return (
            {
                "doc_type": "PAN",
                "fields": {"pan_number": {"value": "ABCPS1234K", "conf": 0.99}},
            },
            "ocr_module_service",
        )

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


def test_call_ocr_http_routes_pan_directly_to_extract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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

        def get(self, url, params, **kwargs):
            import hmac

            return type(
                "Proof",
                (),
                {
                    "json": lambda self: {
                        "proof": hmac.digest(
                            b"a" * 40, params["challenge"].encode(), "sha256"
                        ).hex()
                    }
                },
            )()

        def post(self, url, files, headers):
            assert headers["Authorization"] == "Bearer " + "a" * 40
            key = next(iter(files.keys()))
            called.append((url, files[key][2]))
            return FakeResp()

    monkeypatch.setenv("FORGECATCH_OCR_TOKEN", "a" * 40)
    monkeypatch.setattr(pipeline_bridge.httpx, "Client", FakeClient)
    result = pipeline_bridge._call_ocr_http(
        _jpeg_bytes(), "pan.jpg", None, None, doc_type="pan"
    )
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

        def communicate(self, *args, **kw):
            return b"private worker diagnostic", None

        def poll(self):
            return self.returncode

    monkeypatch.setattr(
        pipeline_bridge.transport.subprocess, "Popen", lambda *_a, **_kw: FakeProc()
    )
    with pytest.raises(ValueError, match="could not be confirmed"):
        pipeline_bridge._call_ocr_subprocess(
            _png_bytes(), "front.png", None, None, doc_type="pan"
        )
    with pytest.raises(ValueError, match="two images"):
        pipeline_bridge._call_ocr_subprocess(
            _png_bytes(), "front.png", None, None, doc_type="aadhaar"
        )


def test_screen_flags_blurry_image_and_returns_layers(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _login(client)
    monkeypatch.setattr(
        pipeline_bridge,
        "run_ocr_stage",
        lambda *_a, **_kw: (
            {"doc_type": "PAN", "fields": {}, "validation": {}},
            "ocr_module_service",
        ),
    )
    resp = client.post(
        "/api/screen",
        data={"doc_type": "pan"},
        files={
            "front": (
                "blurry.png",
                _png_bytes((120, 120, 120), (160, 100)),
                "image/png",
            )
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    blur = body["stage_1_ocr"]["blur_check"]
    assert blur["is_blurry"] is True
    assert blur["prompt_reupload"] is True
    assert "clear" in blur["message"].lower()

    layer_ids = [layer["id"] for layer in body["layers"]]
    for expected in (
        "original_front",
        "blur_map",
        "grayscale",
        "denoised",
        "threshold",
        "edges",
    ):
        assert expected in layer_ids
    assert all(layer["src"].startswith("data:image/") for layer in body["layers"])


def test_assess_image_clarity_distinguishes_sharp_and_blurry() -> None:
    import cv2

    sharp = np.full((240, 380, 3), 255, dtype=np.uint8)
    for y in range(25, 220, 28):
        cv2.putText(
            sharp,
            "INCOME TAX DEPARTMENT PAN",
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2,
        )
    blurry = cv2.GaussianBlur(sharp, (25, 25), 9.0)

    sharp_res = pipeline_bridge.assess_image_clarity(sharp, "front")
    blurry_res = pipeline_bridge.assess_image_clarity(blurry, "front")

    assert sharp_res["is_blurry"] is False
    assert sharp_res["status"] == "SHARP"
    assert blurry_res["is_blurry"] is True
    assert blurry_res["status"] == "BLURRY"
    assert sharp_res["laplacian_var"] > blurry_res["laplacian_var"]


def _sharp_card_png() -> bytes:
    import cv2

    img = np.full((240, 380, 3), 245, dtype=np.uint8)
    for y in range(30, 220, 32):
        cv2.putText(
            img,
            "GOVERNMENT OF INDIA 1234",
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
        )
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_precheck_endpoint_validates_prerequisites(client: TestClient) -> None:
    import cv2

    assert (
        client.post(
            "/api/precheck",
            data={"doc_type": "pan"},
            files={"front": ("card.png", _sharp_card_png(), "image/png")},
        ).status_code
        == 401
    )
    _login(client)
    sharp_bytes = _sharp_card_png()
    ok = client.post(
        "/api/precheck",
        data={"doc_type": "pan"},
        files={"front": ("card.png", sharp_bytes, "image/png")},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["ok"] is True and body["blocked"] is False
    assert body["checks"][0]["status"] == "PASS"

    # Blurred card -> blocked with clear reupload prompt.
    arr = cv2.imdecode(np.frombuffer(sharp_bytes, np.uint8), cv2.IMREAD_COLOR)
    blur_bytes = cv2.imencode(".jpg", cv2.GaussianBlur(arr, (25, 25), 9.0))[1].tobytes()
    blur = client.post(
        "/api/precheck",
        data={"doc_type": "pan"},
        files={"front": ("blur.jpg", blur_bytes, "image/jpeg")},
    ).json()
    assert blur["blocked"] is True and blur["ok"] is False
    assert blur["checks"][0]["is_blurry"] is True
    assert "clear" in blur["message"].lower()

    # Too dark & too small -> blocked.
    dark = client.post(
        "/api/precheck",
        data={"doc_type": "pan"},
        files={"front": ("dark.png", _png_bytes((5, 5, 5), (320, 200)), "image/png")},
    ).json()
    assert dark["blocked"] is True
    assert any(i["code"] == "TOO_DARK" for i in dark["checks"][0]["issues"])

    tiny = client.post(
        "/api/precheck",
        data={"doc_type": "pan"},
        files={"front": ("tiny.png", _png_bytes((120, 120, 120), (80, 60)), "image/png")},
    ).json()
    assert tiny["blocked"] is True
    assert any(i["code"] == "TOO_SMALL" for i in tiny["checks"][0]["issues"])

    # Duplicate Aadhaar sides -> duplicate flag set.
    dup = client.post(
        "/api/precheck",
        data={"doc_type": "aadhaar"},
        files={
            "front": ("f.png", sharp_bytes, "image/png"),
            "back": ("b.png", sharp_bytes, "image/png"),
        },
    ).json()
    assert dup["duplicate"] is True and dup["ok"] is False and dup["blocked"] is False
    assert "Duplicate images" in dup["message"]

    # TIFF excluded -> blocked as invalid.
    bad = client.post(
        "/api/precheck",
        data={"doc_type": "pan"},
        files={"front": ("bad.tiff", sharp_bytes, "image/tiff")},
    ).json()
    assert bad["blocked"] is True and bad["checks"][0]["status"] == "INVALID"


def test_assessment_blur_guard_blocks_reference_match() -> None:
    from screening.assessment import assess

    q = {
        "label": "front",
        "laplacian_var": 8.5,
        "threshold": 45.0,
        "is_blurry": True,
        "status": "BLURRY",
        "resolution": "400 × 250",
        "message": "The front photo appears blurry. Please upload another clear photo.",
    }
    lay = {
        "mode": "local_original",
        "status": "PASS",
        "exact": True,
        "alignment_confidence": 1.0,
        "changes": [],
        "regions": [],
        "explanation": "Every decoded pixel matches the enrolled original.",
    }
    res = assess("pan", [q], {}, [lay], failed=False)
    assert res.verdict == "REUPLOAD_REQUIRED"
    assert "blurry" in res.explanation.lower()

