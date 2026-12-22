"""Tests for ocr_module FastAPI upload endpoints (single and front+back Aadhaar)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient as Client

@pytest.fixture(autouse=True)
def worker_auth(monkeypatch):
    monkeypatch.setenv("FORGECATCH_OCR_TOKEN","a"*40)
    original=api_module.minimize
    def inspect(raw):
        inspect.raw=raw
        return original(raw)
    monkeypatch.setattr(api_module,"minimize",inspect)

def TestClient(app):
    return Client(app,headers={"Authorization":"Bearer "+"a"*40})

def extracted(resp):
    raw=api_module.minimize.raw
    assert resp.json()==api_module.minimize(raw)
    assert all(s not in resp.text for s in ("AARAV MEHTA","ABCPS1234K","14/05/1992","data:image","Indiranagar"))
    return raw
from PIL import Image, ImageDraw

from ocr_module import api as api_module
from ocr_module.aadhaar_extractor import verhoeff_checksum_digit
from ocr_module.preprocess import load_image, preprocess_image
from ocr_module.schemas import OCRToken
from ocr_module.tests.generate_samples import (
    DATA_DIR,
    _draw_text_with_box,
    _load_font,
    _render_qr,
    build_secure_qr_payload,
    generate_all,
)


class _ManifestOCRBackend:
    """Stub OCR backend projecting manifest ground-truth boxes into processed coords."""

    name = "manifest-stub"

    def __init__(self, entries: list[dict], image_path: Path) -> None:
        image = load_image(image_path)
        _proc, transform = preprocess_image(image)
        self._entries = entries
        self._fwd = np.asarray(transform.forward_matrix, dtype=np.float64)

    def read(self, image: np.ndarray) -> list[OCRToken]:
        del image
        tokens: list[OCRToken] = []
        for entry in self._entries:
            x1, y1, x2, y2 = entry["bbox"]
            pts = np.array(
                [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float64
            )
            mapped = cv2.transform(pts, self._fwd).reshape(-1, 2)
            poly = [(float(px), float(py)) for px, py in mapped]
            bbox = (
                int(round(mapped[:, 0].min())),
                int(round(mapped[:, 1].min())),
                int(round(mapped[:, 0].max())),
                int(round(mapped[:, 1].max())),
            )
            tokens.append(
                OCRToken(
                    text=entry["text"],
                    conf=float(entry["conf"]),
                    bbox=bbox,
                    polygon=poly,
                )
            )
        return tokens


class _ShapeRoutedOCRBackend:
    """Stub OCR backend routing front vs back synthetic images by image dimensions."""

    name = "routed-stub"

    def __init__(self, by_shape: dict[tuple[int, int], tuple[list[dict], np.ndarray]]) -> None:
        self._by_shape = by_shape

    def read(self, image: np.ndarray) -> list[OCRToken]:
        entries, fwd = self._by_shape[(image.shape[0], image.shape[1])]
        tokens: list[OCRToken] = []
        for entry in entries:
            x1, y1, x2, y2 = entry["bbox"]
            pts = np.array(
                [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float64
            )
            mapped = cv2.transform(pts, fwd).reshape(-1, 2)
            poly = [(float(px), float(py)) for px, py in mapped]
            bbox = (
                int(round(mapped[:, 0].min())),
                int(round(mapped[:, 1].min())),
                int(round(mapped[:, 0].max())),
                int(round(mapped[:, 1].max())),
            )
            tokens.append(
                OCRToken(
                    text=entry["text"],
                    conf=float(entry["conf"]),
                    bbox=bbox,
                    polygon=poly,
                )
            )
        return tokens


def _make_front_and_back_pair(
    tmp_path: Path, *, name_on_card: str = "AARAV MEHTA", dob_on_card: str = "14/05/1992"
) -> tuple[Path, Path, str, _ShapeRoutedOCRBackend]:
    uid_prefix = "23456789012"
    uid = f"{uid_prefix}{verhoeff_checksum_digit(uid_prefix)}"
    uid_grouped = f"{uid[:4]} {uid[4:8]} {uid[8:]}"

    f_hdr = _load_font(24, bold=True)
    f_body = _load_font(22, bold=True)

    # Front image (1000x620): identity fields, NO QR.
    front = Image.new("RGB", (1000, 620), (248, 250, 252))
    fd = ImageDraw.Draw(front)
    front_tokens: list[dict] = []
    for pos, text, font in [
        ((200, 40), "Government of India", f_hdr),
        ((200, 160), name_on_card, f_body),
        ((200, 210), f"DOB: {dob_on_card}", f_body),
        ((200, 260), "MALE", f_body),
        ((200, 400), uid_grouped, f_hdr),
    ]:
        front_tokens.append({"text": text, "conf": 0.97, "bbox": _draw_text_with_box(fd, pos, text, font)})
    front_path = tmp_path / "aadhaar_front.png"
    front.save(front_path)

    # Back image (1020x640, distinct shape for stub routing): address + Secure QR.
    back = Image.new("RGB", (1020, 640), (248, 250, 252))
    bd = ImageDraw.Draw(back)
    back_tokens: list[dict] = []
    for pos, text, font in [
        ((40, 40), "Unique Identification Authority of India", f_hdr),
        ((40, 150), "Address:", f_body),
        ((40, 190), "12A Indiranagar Bengaluru", f_body),
        ((40, 230), "Karnataka 560038", f_body),
    ]:
        back_tokens.append({"text": text, "conf": 0.96, "bbox": _draw_text_with_box(bd, pos, text, font)})

    qr_payload = build_secure_qr_payload(
        reference_id=f"{uid[-4:]}20240101123045123",
        name="AARAV MEHTA",
        dob="14-05-1992",
        gender="M",
        email_mobile_status="0",
        version="V2",
        last_4_mobile="4321",
    )
    back.paste(_render_qr(qr_payload, 360), (620, 160))
    back_path = tmp_path / "aadhaar_back.png"
    back.save(back_path)

    f_proc, f_meta = preprocess_image(load_image(front_path))
    b_proc, b_meta = preprocess_image(load_image(back_path))
    backend = _ShapeRoutedOCRBackend(
        {
            (f_proc.shape[0], f_proc.shape[1]): (
                front_tokens,
                np.asarray(f_meta.forward_matrix, dtype=np.float64),
            ),
            (b_proc.shape[0], b_proc.shape[1]): (
                back_tokens,
                np.asarray(b_meta.forward_matrix, dtype=np.float64),
            ),
        }
    )
    return front_path, back_path, uid[-4:], backend


@pytest.fixture(scope="module")
def sample_manifest() -> dict:
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        return generate_all(DATA_DIR)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def test_health_endpoint() -> None:
    client = TestClient(api_module.create_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "ocr_backend" in body
    assert "qr_decoder" in body
    assert resp.headers["cache-control"] == "no-store"
    assert resp.headers["x-content-type-options"] == "nosniff"


def test_aadhaar_verify_front_and_back_all_match(tmp_path: Path) -> None:
    front_path, back_path, last4, backend = _make_front_and_back_pair(tmp_path)
    client = TestClient(api_module.create_app(ocr_backend=backend))

    with front_path.open("rb") as ff, back_path.open("rb") as bf:
        resp = client.post(
            "/api/aadhaar/verify",
            files={
                "front": ("front.png", ff, "image/png"),
                "back": ("back.png", bf, "image/png"),
            },
        )

    assert resp.status_code == 200
    body = extracted(resp)
    assert set(body.keys()) >= {"ocr", "qr", "validation", "match", "photo_match", "warnings"}
    assert body["match"]["overall"] == "ALL_MATCH"
    assert body["match"]["qr_format"] == "SECURE_QR"
    assert body["match"]["qr_source"] == "back"
    assert body["match"]["signature_verified"] is None
    assert body["ocr"]["name"] == "AARAV MEHTA"
    assert body["ocr"]["dob"] == "14/05/1992"
    assert body["ocr"]["gender"] == "MALE"
    assert body["ocr"]["last4"] == last4
    assert body["ocr"]["address"] == "12A Indiranagar Bengaluru, Karnataka 560038"
    assert body["qr"] == {
        "name": "AARAV MEHTA",
        "dob": "14-05-1992",
        "gender": "MALE",
        "last4": last4,
    }


def test_aadhaar_verify_front_and_back_mismatch(tmp_path: Path) -> None:
    front_path, back_path, _last4, backend = _make_front_and_back_pair(
        tmp_path, name_on_card="ROHAN VERMA", dob_on_card="29/11/1988"
    )
    client = TestClient(api_module.create_app(ocr_backend=backend))

    with front_path.open("rb") as ff, back_path.open("rb") as bf:
        resp = client.post(
            "/api/aadhaar/verify",
            files={
                "front": ("front.png", ff, "image/png"),
                "back": ("back.png", bf, "image/png"),
            },
        )

    assert resp.status_code == 200
    body = extracted(resp)
    assert body["match"]["qr_source"] == "back"
    assert body["match"]["overall"] == "MISMATCH"
    bad = {entry["field"]: entry for entry in body["match"]["mismatched_fields"]}
    assert set(bad.keys()) == {"name", "dob"}
    assert bad["name"]["source"] == "front"
    assert bad["name"]["ocr"] == "ROHAN VERMA"
    assert bad["name"]["qr"] == "AARAV MEHTA"
    assert bad["name"]["bbox"] is not None


def test_aadhaar_verify_swapped_front_and_back_still_works(tmp_path: Path) -> None:
    front_path, back_path, _last4, backend = _make_front_and_back_pair(tmp_path)
    client = TestClient(api_module.create_app(ocr_backend=backend))

    with front_path.open("rb") as ff, back_path.open("rb") as bf:
        resp = client.post(
            "/api/aadhaar/verify",
            files={
                "front": ("back.png", bf, "image/png"),
                "back": ("front.png", ff, "image/png"),
            },
        )

    assert resp.status_code == 200
    body = extracted(resp)
    assert body["match"]["qr_source"] == "front"
    assert body["match"]["overall"] == "ALL_MATCH"
    assert body["ocr"]["name"] == "AARAV MEHTA"
    assert body["ocr"]["address"] == "12A Indiranagar Bengaluru, Karnataka 560038"


def test_aadhaar_verify_single_image_all_match(sample_manifest: dict) -> None:
    meta = sample_manifest["aadhaar_secure_clean"]
    img_path = DATA_DIR / meta["image"]
    backend = _ManifestOCRBackend(meta["tokens"], img_path)
    client = TestClient(api_module.create_app(ocr_backend=backend))

    with img_path.open("rb") as fh:
        resp = client.post(
            "/api/aadhaar/verify", files={"front": (meta["image"], fh, "image/png")}
        )

    assert resp.status_code == 200
    body = extracted(resp)
    assert body["match"]["qr_source"] == "front"
    assert body["match"]["overall"] == "ALL_MATCH"
    assert body["qr"] == {
        "name": "AARAV MEHTA",
        "dob": "14-05-1992",
        "gender": "MALE",
        "last4": meta["last4"],
    }


def test_aadhaar_verify_rejects_pan_and_extract_accepts_pan(sample_manifest: dict) -> None:
    meta = sample_manifest["pan_clean"]
    img_path = DATA_DIR / meta["image"]
    backend = _ManifestOCRBackend(meta["tokens"], img_path)
    client = TestClient(api_module.create_app(ocr_backend=backend))

    with img_path.open("rb") as fh:
        resp = client.post(
            "/api/aadhaar/verify", files={"front": (meta["image"], fh, "image/png")}
        )
    assert resp.status_code == 422

    with img_path.open("rb") as fh:
        resp2 = client.post(
            "/api/extract", files={"file": (meta["image"], fh, "image/png")}
        )
    assert resp2.status_code == 200
    body2 = extracted(resp2)
    assert body2["doc_type"] == "PAN"
    assert "qr_match" not in body2
    assert body2["fields"]["pan_number"]["value"] == "ABCPS1234K"


def test_aadhaar_verify_falls_back_to_back_qr_when_ocr_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    front_path, back_path, last4, _backend = _make_front_and_back_pair(tmp_path)

    def _raise_no_ocr(*args, **kwargs):
        raise RuntimeError("No local OCR backend is available.")

    monkeypatch.setattr(api_module, "run_ocr", _raise_no_ocr)
    client = TestClient(api_module.create_app(ocr_backend=_backend))

    with front_path.open("rb") as ff, back_path.open("rb") as bf:
        resp = client.post(
            "/api/aadhaar/verify",
            files={
                "front": ("front.png", ff, "image/png"),
                "back": ("back.png", bf, "image/png"),
            },
        )

    assert resp.status_code == 200
    body = extracted(resp)
    assert body["ocr"] is None
    assert body["match"]["qr_source"] == "back"
    assert body["match"]["qr_decoded"] is True
    assert body["match"]["qr_format"] == "SECURE_QR"
    assert body["match"]["overall"] == "OCR_UNAVAILABLE"
    assert body["qr"]["name"] == "AARAV MEHTA"
    assert body["qr"]["last4"] == last4
    assert any("OCR_BACKEND_UNAVAILABLE" in w for w in body["warnings"])


def test_upload_validation_errors(sample_manifest: dict) -> None:
    client = TestClient(api_module.create_app())
    meta = sample_manifest["aadhaar_secure_clean"]
    img_path = DATA_DIR / meta["image"]

    empty_resp = client.post(
        "/api/aadhaar/verify", files={"front": ("empty.png", b"", "image/png")}
    )
    assert empty_resp.status_code == 400

    bad_ext = client.post(
        "/api/aadhaar/verify",
        files={"front": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert bad_ext.status_code == 400

    bad_img = client.post(
        "/api/aadhaar/verify",
        files={"front": ("fake.png", b"not-an-image", "image/png")},
    )
    assert bad_img.status_code == 400

    with img_path.open("rb") as ff:
        bad_back = client.post(
            "/api/aadhaar/verify",
            files={
                "front": (meta["image"], ff, "image/png"),
                "back": ("bad_back.png", b"corrupt", "image/png"),
            },
        )
    assert bad_back.status_code == 400

    too_big = client.post(
        "/api/aadhaar/verify",
        files={"front": ("big.png", b"0" * (api_module.MAX_UPLOAD_BYTES + 1), "image/png")},
    )
    assert too_big.status_code == 413

    for bad_name in ("doc.tif", "doc.tiff", "doc.svg", "doc.txt"):
        with img_path.open("rb") as ff:
            resp_bad_ext = client.post(
                "/api/aadhaar/verify", files={"front": (bad_name, ff, "image/png")}
            )
        assert resp_bad_ext.status_code == 400

    for good_fmt, good_name in (("WEBP", "doc.webp"), ("BMP", "doc.bmp")):
        buf = io.BytesIO()
        Image.open(img_path).convert("RGB").save(buf, format=good_fmt)
        resp_ok = client.post(
            "/api/extract",
            files={"file": (good_name, buf.getvalue(), f"image/{good_fmt.lower()}")},
        )
        assert resp_ok.status_code == 200

    spoofed = client.post(
        "/api/aadhaar/verify",
        files={"front": ("fake.png", b"RIFF\x00\x00\x00\x00WEBPfake", "image/png")},
    )
    assert spoofed.status_code == 400


def test_extract_accepts_jpg_and_jpeg(tmp_path: Path, sample_manifest: dict) -> None:
    meta = sample_manifest["pan_clean"]
    img_path = DATA_DIR / meta["image"]
    backend = _ManifestOCRBackend(meta["tokens"], img_path)
    client = TestClient(api_module.create_app(ocr_backend=backend))
    jpg_path = tmp_path / "pan.JPG"
    Image.open(img_path).convert("RGB").save(jpg_path, format="JPEG")

    for name in ("pan.jpg", "pan.JPEG"):
        with jpg_path.open("rb") as fh:
            resp = client.post("/api/extract", files={"file": (name, fh, "image/jpeg")})
        assert resp.status_code == 200
        assert resp.json()["doc_type"] in {"PAN", "UNKNOWN"}


def test_bridge_enforces_doc_type_image_counts(tmp_path: Path, capsys) -> None:
    from ocr_module import bridge

    front = tmp_path / "front.png"
    back = tmp_path / "back.jpg"
    Image.new("RGB", (60, 60), (240, 240, 240)).save(front, format="PNG")
    Image.new("RGB", (60, 60), (240, 240, 240)).save(back, format="JPEG")

    rc1 = bridge.main(["--front", str(front), "--doc-type", "aadhaar"])
    assert rc1 == 2
    assert "two images" in json.loads(capsys.readouterr().out.strip())["error"].lower()

    rc2 = bridge.main(["--front", str(front), "--back", str(back), "--doc-type", "pan"])
    assert rc2 == 2
    assert "only one image" in json.loads(capsys.readouterr().out.strip())["error"].lower()


def test_worker_rejects_unauthenticated_upload_and_has_no_debug_ui():
    client=Client(api_module.create_app())
    assert client.get("/").status_code==404
    assert client.post("/api/extract?debug_qr=true").status_code==401
    assert client.post("/api/aadhaar/verify").status_code==401
