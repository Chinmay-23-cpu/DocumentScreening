"""Unit tests for pan_qr_decode: string classifier, zxing-first order, ladder, and no-QR layout."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pytest
import qrcode

from ocr_module import pan_qr_decode
from ocr_module.pan_qr_decode import classify_qr_string, decode_qr_image

PAN_CLEAN_PATH = Path(__file__).resolve().parents[1] / "data" / "pan_clean.png"


def _make_dense_qr_card(payload: str, *, blur: int = 0, rotate_deg: float = 0.0, downscale: float = 1.0, noise: float = 0.0) -> np.ndarray:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=4,
        border=4,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    qr_pil = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    qr_bgr = cv2.cvtColor(np.array(qr_pil), cv2.COLOR_RGB2BGR)

    # Place QR on the right third of a synthetic card canvas.
    qh, qw = qr_bgr.shape[:2]
    card_h = max(480, qh + 80)
    card_w = int(round(max(800, qw * 2.8)))
    card = np.full((card_h, card_w, 3), 248, dtype=np.uint8)
    x1 = card_w - qw - 30
    y1 = (card_h - qh) // 2
    card[y1 : y1 + qh, x1 : x1 + qw] = qr_bgr

    if downscale != 1.0:
        nh = max(64, int(round(card_h * downscale)))
        nw = max(64, int(round(card_w * downscale)))
        card = cv2.resize(card, (nw, nh), interpolation=cv2.INTER_AREA)
    if rotate_deg != 0.0:
        h, w = card.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rotate_deg, 1.0)
        card = cv2.warpAffine(card, mat, (w, h), borderValue=(255, 255, 255))
    if blur > 0:
        k = blur if blur % 2 == 1 else blur + 1
        card = cv2.GaussianBlur(card, (k, k), 0)
    if noise > 0:
        rng = np.random.default_rng(42)
        gauss = rng.normal(0, noise, card.shape).astype(np.float32)
        card = np.clip(card.astype(np.float32) + gauss, 0, 255).astype(np.uint8)
    return card


def test_classify_qr_string() -> None:
    assert classify_qr_string("1" * 600) == "v2"
    assert classify_qr_string("1" * 500) == "UNKNOWN"
    assert classify_qr_string("PAN: ABCPS1234K\nName: PRIYA SHARMA\nDOB: 22/03/1995") == "v1"
    assert classify_qr_string("PAN=ABCPS1234K;Name=PRIYA SHARMA") == "v1"
    assert classify_qr_string("random garbage without separators") == "UNKNOWN"
    assert classify_qr_string("") == "UNKNOWN"
    assert classify_qr_string("   \n\t  ") == "UNKNOWN"
    assert classify_qr_string(None) == "UNKNOWN"


def test_plain_zxing_tried_first_and_raw_string_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    payload = "1234567890" * 65  # 650 digits -> v2
    card = _make_dense_qr_card(payload)

    with caplog.at_level(logging.INFO, logger="ocr_module.pan_qr_decode"):
        res = decode_qr_image(card)

    assert res.status == "OK"
    assert res.version == "v2"
    assert res.decoder == "zxing-cpp"
    assert res.variant == "original"
    assert res.attempts[0] == "zxing-cpp:original"
    assert res.payload == payload
    assert payload not in caplog.text
    assert str(len(payload)) in caplog.text


def test_ladder_decodes_degraded_dense_qr(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = "9876543210" * 65  # 650 digits -> v2
    # Blur + downscale + mild noise + rotation.
    card = _make_dense_qr_card(payload, blur=3, rotate_deg=2.2, downscale=0.65, noise=6.0)

    real_zxing = pan_qr_decode._decode_with_zxing
    calls = {"count": 0}

    def zxing_skip_original(img: np.ndarray) -> str | None:
        calls["count"] += 1
        # Force ladder entry even if zxing-cpp happens to succeed on first try.
        if calls["count"] == 1:
            return None
        return real_zxing(img)

    monkeypatch.setattr(pan_qr_decode, "_decode_with_zxing", zxing_skip_original)
    res = decode_qr_image(card, time_budget_s=8.0)

    assert res.attempts[0] == "zxing-cpp:original"
    assert calls["count"] >= 2
    assert res.status == "OK"
    assert res.version == "v2"
    assert res.payload == payload
    assert res.variant != "original"


def test_no_qr_layout_returns_qr_not_present() -> None:
    if not PAN_CLEAN_PATH.is_file():
        pytest.skip("pan_clean.png not available")
    img = cv2.imread(str(PAN_CLEAN_PATH))
    res = decode_qr_image(img)
    assert res.status == "QR_NOT_PRESENT"
    assert res.payload is None
    assert res.version is None
