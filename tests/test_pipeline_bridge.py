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
