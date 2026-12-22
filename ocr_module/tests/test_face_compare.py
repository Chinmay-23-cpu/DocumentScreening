"""Tests for face_compare.py (aspect ratio, alignment fallback, domain match, decisions, debug, calibration)."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from ocr_module.calibrate_faces import compute_roc_and_eer, recommend_thresholds
from ocr_module.face_compare import (
    AlignedFace,
    AdaFaceEmbedder,
    compare_faces,
    make_degraded_card_face,
    upscale_qr_preserving_aspect,
)
from ocr_module.qr_aadhaar import extract_secure_qr_photo
from ocr_module.tests.test_qr_aadhaar import _build_secure_qr_with_jp2


class _FakeDetector:
    def __init__(self, *, card_ok: bool = True, qr_ok: bool = True, qr_conf: float = 0.9, qr_px: int = 44) -> None:
        self.card_ok = card_ok
        self.qr_ok = qr_ok
        self.qr_conf = qr_conf
        self.qr_px = qr_px

    def detect_and_align(
        self,
        image: np.ndarray,
        *,
        det_thresh: float = 0.5,
        is_qr: bool = False,
        qr_low_thresh: float = 0.15,
        scale_from_native: float = 1.0,
    ) -> AlignedFace:
        del det_thresh, qr_low_thresh, scale_from_native
        if is_qr:
            if not self.qr_ok:
                h, w = image.shape[:2]
                side = min(h, w)
                crop = cv2.resize(image[:side, :side], (112, 112))
                return AlignedFace(
                    aligned_112=crop,
                    bbox=(0, 0, side, side),
                    det_conf=None,
                    native_face_px=24,
                    used_fallback=True,
                )
            return AlignedFace(
                aligned_112=cv2.resize(image, (112, 112)),
                bbox=(0, 0, image.shape[1], image.shape[0]),
                det_conf=self.qr_conf,
                native_face_px=self.qr_px,
                used_fallback=False,
            )
        if not self.card_ok:
            return AlignedFace(aligned_112=None, bbox=None, det_conf=None, native_face_px=None, used_fallback=False)
        return AlignedFace(
            aligned_112=cv2.resize(image, (112, 112)),
            bbox=(10, 10, 122, 122),
            det_conf=0.95,
            native_face_px=112,
            used_fallback=False,
        )


class _MeanColorEmbedder:
    """Deterministic unit-norm embedder mapping image channel stats to a vector."""

    def __init__(self, name: str) -> None:
        self.name = name

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        means = aligned_bgr_112.astype(np.float32).mean(axis=(0, 1)) - 127.5
        vec = np.array(
            [means[0], means[1], means[2], float(np.std(aligned_bgr_112)) - 50.0],
            dtype=np.float32,
        )
        return vec / (np.linalg.norm(vec) + 1e-12)


def _base_config() -> dict:
    return {
        "models": {
            "adaface": {"enabled": True, "weight": 0.6},
            "arcface": {"enabled": True, "weight": 0.4},
        },
        "thresholds": {
            "T_high": 0.85,
            "T_low": 0.55,
            "uncertain_margin_low_quality": 0.12,
        },
        "quality": {
            "min_qr_face_px": 28,
            "min_qr_blur_var": 5.0,
            "min_qr_det_conf": 0.5,
        },
        "domain_matching": {
            "qr_upscale_target_min_side": 160,
            "qr_upscale_max_factor": 4.0,
            "degrade_jpeg_quality": 65,
        },
        "restoration": {"enabled": False},
    }


def _make_textured_face(base_bgr: tuple[int, int, int], accent_bgr: tuple[int, int, int], h: int, w: int) -> np.ndarray:
    img = np.full((h, w, 3), base_bgr, dtype=np.uint8)
    cv2.rectangle(img, (w // 5, h // 5), (4 * w // 5, 4 * h // 5), accent_bgr, -1)
    cv2.circle(img, (w // 3, h // 3), max(4, min(h, w) // 10), (20, 20, 20), -1)
    cv2.circle(img, (2 * w // 3, h // 3), max(4, min(h, w) // 10), (20, 20, 20), -1)
    return img


def test_qr_photo_aspect_ratio_preserved_on_decode_and_upscale() -> None:
    # Non-square portrait (80x120, aspect 2:3).
    portrait = _make_textured_face((210, 180, 140), (90, 120, 160), 120, 80)
    payload = _build_secure_qr_with_jp2(portrait, version="V2")
    decoded = extract_secure_qr_photo(payload)
    assert decoded is not None
    assert decoded.shape[:2] == (120, 80)

    # Tiny non-square QR portrait (40x60) upscaled with Lanczos preserving exact ratio.
    tiny = cv2.resize(portrait, (40, 60), interpolation=cv2.INTER_AREA)
    upscaled, scale = upscale_qr_preserving_aspect(tiny, target_min_side=160, max_factor=4.0)
    assert 3.0 <= scale <= 4.0
    orig_ratio = tiny.shape[1] / tiny.shape[0]
    up_ratio = upscaled.shape[1] / upscaled.shape[0]
    assert abs(orig_ratio - up_ratio) < 1e-3


def test_same_face_two_resolutions_vs_different_faces() -> None:
    card_face = _make_textured_face((220, 160, 120), (40, 120, 210), 200, 160)
    qr_same = cv2.resize(card_face, (40, 50), interpolation=cv2.INTER_AREA)
    qr_diff = _make_textured_face((20, 210, 30), (250, 20, 20), 50, 40)

    det = _FakeDetector(card_ok=True, qr_ok=True, qr_conf=0.92, qr_px=40)
    embs = {"adaface": _MeanColorEmbedder("adaface"), "arcface": _MeanColorEmbedder("arcface")}
    cfg = _base_config()

    same = compare_faces(card_face, qr_same, config=cfg, detector=det, embedders=embs)
    assert same["status"] == "SAME_PERSON_LIKELY"
    assert same["combined"] >= 0.95
    assert same["score_adaface"] is not None and same["score_arcface"] is not None

    diff = compare_faces(card_face, qr_diff, config=cfg, detector=det, embedders=embs)
    assert diff["status"] == "DIFFERENT_PERSON_LIKELY"
    assert diff["combined"] < same["combined"]


def test_fallback_paths_and_low_quality_widens_uncertain() -> None:
    card = _make_textured_face((200, 170, 150), (60, 90, 140), 180, 150)
    qr = _make_textured_face((198, 168, 148), (62, 88, 142), 50, 40)
    embs = {"adaface": _MeanColorEmbedder("adaface"), "arcface": _MeanColorEmbedder("arcface")}
    cfg = _base_config()

    # No face in card photo -> PHOTO_NOT_FOUND.
    no_card = compare_faces(card, qr, config=cfg, detector=_FakeDetector(card_ok=False), embedders=embs)
    assert no_card["status"] == "PHOTO_NOT_FOUND"
    assert "CARD_FACE_NOT_FOUND" in no_card["quality_flags"]

    # No face in QR photo -> centered fallback + ALIGNMENT_FALLBACK + LOW_QR_QUALITY.
    no_qr_det = compare_faces(card, qr, config=cfg, detector=_FakeDetector(qr_ok=False), embedders=embs)
    assert "ALIGNMENT_FALLBACK" in no_qr_det["quality_flags"]
    assert "LOW_QR_QUALITY" in no_qr_det["quality_flags"]
    assert no_qr_det["thresholds_used"]["T_high"] > cfg["thresholds"]["T_high"]
    assert no_qr_det["thresholds_used"]["T_low"] < cfg["thresholds"]["T_low"]


def test_adaface_preprocess_normalization() -> None:
    img = np.zeros((112, 112, 3), dtype=np.uint8)
    img[:, :, 0] = 255  # B=255 -> +1.0, G=0 -> -1.0, R=0 -> -1.0
    blob = AdaFaceEmbedder.preprocess_bgr(img)
    assert blob.shape == (1, 3, 112, 112)
    assert blob.dtype == np.float32
    assert np.isclose(blob[0, 0, 0, 0], 1.0)
    assert np.isclose(blob[0, 1, 0, 0], -1.0)
    assert np.isclose(blob[0, 2, 0, 0], -1.0)


def test_degraded_card_face_shape_and_debug_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    card = _make_textured_face((210, 180, 140), (70, 110, 170), 160, 160)
    degr = make_degraded_card_face(cv2.resize(card, (112, 112)), 40, jpeg_quality=55)
    assert degr.shape == (112, 112, 3)

    monkeypatch.chdir(tmp_path)
    det = _FakeDetector(card_ok=True, qr_ok=True, qr_conf=0.9, qr_px=40)
    embs = {"arcface": _MeanColorEmbedder("arcface")}
    cfg = _base_config()

    monkeypatch.delenv("DEBUG_QR", raising=False)
    compare_faces(card, cv2.resize(card, (40, 40)), config=cfg, detector=det, embedders=embs)
    assert not (tmp_path / "debug_out").exists()

    monkeypatch.setenv("DEBUG_QR", "1")
    compare_faces(card, cv2.resize(card, (40, 40)), config=cfg, detector=det, embedders=embs)
    assert not (tmp_path / "debug_out").exists()
    assert not capsys.readouterr().out


def test_calibration_roc_eer_and_thresholds() -> None:
    genuine = np.array([0.75, 0.78, 0.82, 0.85, 0.88, 0.90, 0.92])
    impostor = np.array([0.05, 0.10, 0.12, 0.15, 0.20, 0.22, 0.28])
    fars, tprs, _thrs, eer, _eer_thr = compute_roc_and_eer(genuine, impostor)
    assert len(fars) == len(tprs)
    assert 0.0 <= eer <= 0.05
    t_low, t_high, _ = recommend_thresholds(genuine, impostor, target_far=0.01, target_frr=0.01)
    assert 0.28 <= t_high <= 0.75
    assert t_low <= t_high


def test_local_insightface_buffalo_l_loads_offline() -> None:
    from ocr_module.face_compare import _load_local_models, load_face_config

    model_dir = Path(os.path.expanduser("~/.insightface/models/buffalo_l"))
    if not (model_dir / "det_10g.onnx").is_file():
        pytest.skip("buffalo_l not cached locally")
    det, embs, _flags = _load_local_models(load_face_config())
    assert det is not None
    assert "arcface" in embs
    blank = np.full((200, 200, 3), 240, dtype=np.uint8)
    assert det.detect_and_align(blank, is_qr=False).aligned_112 is None


def test_compare_face_pair_modes_and_abstention_reason() -> None:
    from ocr_module.face_compare import compare_face_pair

    det = _FakeDetector(card_ok=True, qr_ok=True, qr_conf=0.92, qr_px=40)
    embs = {"arcface": _MeanColorEmbedder("arcface")}
    cfg = _base_config()
    a = _make_textured_face((215, 165, 125), (45, 125, 205), 180, 150)
    b = _make_textured_face((215, 165, 125), (45, 125, 205), 180, 150)
    diff = _make_textured_face((20, 210, 30), (250, 20, 20), 180, 150)

    c2c_same = compare_face_pair(a, b, mode="card_to_card", config=cfg, detector=det, embedders=embs)
    assert c2c_same["status"] == "SAME_PERSON_LIKELY"
    assert c2c_same["abstention_reason"] is None

    c2c_diff = compare_face_pair(a, diff, mode="card_to_card", config=cfg, detector=det, embedders=embs)
    assert c2c_diff["status"] == "DIFFERENT_PERSON_LIKELY"

    q2q_same = compare_face_pair(
        cv2.resize(a, (48, 60)),
        cv2.resize(b, (48, 60)),
        mode="qr_to_qr",
        config=cfg,
        detector=det,
        embedders=embs,
    )
    assert q2q_same["status"] == "SAME_PERSON_LIKELY"

    missing = compare_face_pair(a, None, mode="card_to_card", config=cfg, detector=det, embedders=embs)
    assert missing["combined"] is None
    assert missing["abstention_reason"] == "REFERENCE_PHOTO_MISSING"


def test_portrait_preview_can_show_both_crops_without_a_score(monkeypatch):
    from ocr_module import bridge, pan_photo

    crop = np.full((36, 28, 3), 100, dtype=np.uint8)
    monkeypatch.setattr(pan_photo, "detect_pan_card_photo", lambda _: (crop, (0, 0, 28, 36)))
    result = bridge._portrait_preview({"photo_match": {"combined": None}}, crop, crop, "aadhaar")
    assert result["ocr"].startswith("data:image/jpeg;base64,")
    assert result["qr"].startswith("data:image/jpeg;base64,")
    assert result["ocr_source"] == "Detected portrait area"
