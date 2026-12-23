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


def test_resolve_thresholds_prefers_model_key_with_fallback() -> None:
    from ocr_module.face_compare import _resolve_thresholds

    cfg = {
        "thresholds": {"T_high": 0.45, "T_low": 0.25, "uncertain_margin_low_quality": 0.1},
        "thresholds_by_model": {
            "adaface+arcface": {"T_high": 0.58, "T_low": 0.34, "uncertain_margin_low_quality": 0.08},
            "arcface": {"T_high": 0.52, "T_low": 0.30},
        },
    }
    assert _resolve_thresholds(cfg, ["arcface", "adaface"]) == (
        0.58,
        0.34,
        0.08,
        "adaface+arcface",
        "thresholds_by_model",
    )
    assert _resolve_thresholds(cfg, ["arcface"]) == (
        0.52,
        0.30,
        0.1,
        "arcface",
        "thresholds_by_model",
    )
    assert _resolve_thresholds(cfg, ["adaface"]) == (
        0.45,
        0.25,
        0.1,
        "adaface",
        "thresholds",
    )


def test_calibrate_manifest_grouping_dry_run_apply_gate_and_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from ocr_module import calibrate_faces as cf
    from ocr_module.pan_qr_adapter import PanQrResult

    dataset = tmp_path / "ds"
    dataset.mkdir()
    p1_front = _make_textured_face((220, 160, 120), (40, 120, 210), 160, 140)
    p2_front = _make_textured_face((30, 200, 40), (240, 40, 30), 160, 140)
    for name, img in [
        ("p1_f1.png", p1_front),
        ("p1_f2.png", p1_front),
        ("p1_b1.png", p1_front),
        ("p2_f1.png", p2_front),
        ("p2_b1.png", p2_front),
        ("p1_swap.png", p2_front),
        ("pan_p1.png", p1_front),
    ]:
        cv2.imwrite(str(dataset / name), img)

    manifest = dataset / "manifest.csv"
    manifest.write_text(
        "\n".join([
            "photo_id,document,label,filename_person,reference_person,image_path,reference_path,reference_rotation_degrees,reason,source_batch,source_photo_id,source_file",
            "id1,aadhaar_front,genuine,ALICE_SECRET,ALICE_SECRET,p1_f1.png,p1_f1.png,0,,b1,s1,f1",
            "id2,aadhaar_front,genuine,ALICE_SECRET,ALICE_SECRET,p1_f2.png,p1_f1.png,0,,b1,s2,f2",
            "id3,aadhaar_back,genuine,ALICE_SECRET,ALICE_SECRET,p1_b1.png,p1_b1.png,0,,b1,s3,f3",
            "id4,aadhaar_front,genuine,BOB_SECRET,BOB_SECRET,p2_f1.png,p2_f1.png,0,,b1,s4,f4",
            "id5,aadhaar_back,genuine,BOB_SECRET,BOB_SECRET,p2_b1.png,p2_b1.png,0,,b1,s5,f5",
            "id6,aadhaar_front,tampered,ALICE_SECRET,ALICE_SECRET,p1_swap.png,p1_f1.png,0,Personal details and photograph are mismatched,b1,s6,f6",
            "id7,pan,genuine,ALICE_SECRET,ALICE_SECRET,pan_p1.png,pan_p1.png,0,,b1,s7,f7",
        ]) + "\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "config.json"
    cfg_orig = json.dumps(_base_config() | {"calibration": {"calibrated": False}}, indent=2) + "\n"
    cfg_path.write_text(cfg_orig, encoding="utf-8")

    # Mock Aadhaar and PAN QR decoders cleanly without external tools.
    monkeypatch.setattr(cf, "detect_and_decode_qr", lambda img: "mock_qr")
    monkeypatch.setattr(cf, "extract_secure_qr_photo", lambda _raw: cv2.resize(p1_front, (44, 52)))

    ok, pan_png = cv2.imencode(".png", cv2.resize(p1_front, (48, 56)))
    assert ok
    monkeypatch.setattr(
        cf.pan_qr_adapter,
        "decode",
        lambda _img, debug_qr=False: PanQrResult(status="OK", version="v2", photo_bytes=pan_png.tobytes()),
    )

    # Override Aadhaar QR photo for BOB_SECRET back image so genuine/impostor separate.
    def _fake_extract_qr(front, back, *, doc_type="auto", same_image=False):
        if doc_type == "pan":
            return cv2.resize(p1_front, (48, 56)), None
        mean_g = float(back[:, :, 1].mean())
        return cv2.resize(p2_front if mean_g > 180 else p1_front, (44, 52)), None

    monkeypatch.setattr(cf, "_extract_qr_photo", _fake_extract_qr)

    det = _FakeDetector(card_ok=True, qr_ok=True, qr_conf=0.92, qr_px=44)
    embs = {"adaface": _MeanColorEmbedder("adaface"), "arcface": _MeanColorEmbedder("arcface")}
    out_dir = tmp_path / "out"

    # Dry-run must not modify config.json and must not leak raw person names/paths.
    report = cf.calibrate(
        manifest_path=manifest,
        dataset_root=dataset,
        config_path=cfg_path,
        out_dir=out_dir,
        modes=("card_to_qr", "card_to_card"),
        sweep_weights=(0.0, 0.6, 1.0),
        apply=False,
        detector=det,
        embedders=embs,
    )
    assert cfg_path.read_text(encoding="utf-8") == cfg_orig
    assert report["applied"] is False
    assert report["dataset"]["unique_identities"] == 2
    assert report["dataset"]["valid_swapped_attacks"] == 1
    assert report["modes"]["card_to_qr"]["by_model"]["adaface+arcface"]["resolvable"] is False
    assert report["modes"]["card_to_qr"]["by_doc_type"]["pan"]["status"] in ("insufficient_pairs", "ok")
    assert len(report["weight_sweep"]) == 3
    report_text = (out_dir / "calibration_report.json").read_text(encoding="utf-8")
    assert "ALICE_SECRET" not in report_text
    assert "BOB_SECRET" not in report_text
    assert "p1_f1.png" not in report_text
    assert (out_dir / "histograms.png").is_file()
    assert (out_dir / "roc_curve.png").is_file()

    # --apply must refuse below min_identities.
    with pytest.raises(RuntimeError, match="Refusing to apply"):
        cf.calibrate(
            manifest_path=manifest,
            dataset_root=dataset,
            config_path=cfg_path,
            out_dir=out_dir,
            min_identities=20,
            apply=True,
            detector=det,
            embedders=embs,
        )
    assert cfg_path.read_text(encoding="utf-8") == cfg_orig

    # --apply succeeds when min_identities gate is met and populates thresholds_by_model.
    applied = cf.calibrate(
        manifest_path=manifest,
        dataset_root=dataset,
        config_path=cfg_path,
        out_dir=out_dir,
        min_identities=2,
        apply=True,
        detector=det,
        embedders=embs,
    )
    assert applied["applied"] is True
    updated = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert updated["calibration"]["calibrated"] is True
    assert set(updated["thresholds_by_model"].keys()) == {"adaface", "arcface", "adaface+arcface"}
    assert list(tmp_path.glob("config.json.bak.*"))


def test_evidence_calibrated_requires_matching_model_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from ocr_module import evidence, face_compare

    monkeypatch.setattr(
        face_compare,
        "load_face_config",
        lambda: {
            "calibration": {"calibrated": True},
            "thresholds_by_model": {
                "adaface+arcface": {"T_high": 0.55, "T_low": 0.30, "calibrated": True}
            },
        },
    )
    res_arc_only = evidence.minimize({
        "doc_type": "PAN",
        "photo": {"face_match": {"combined": 0.8, "score_arcface": 0.8, "score_adaface": None, "model_key": "arcface"}},
    })
    assert res_arc_only["face"]["calibrated"] is False
    assert res_arc_only["face"]["model_key"] == "arcface"

    res_ensemble = evidence.minimize({
        "doc_type": "PAN",
        "photo": {
            "face_match": {
                "combined": 0.8,
                "score_arcface": 0.8,
                "score_adaface": 0.8,
                "model_key": "adaface+arcface",
            }
        },
    })
    assert res_ensemble["face"]["calibrated"] is True


def test_extract_qr_photo_pan_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    from ocr_module import calibrate_faces as cf
    from ocr_module.pan_qr_adapter import PanQrResult

    sample = _make_textured_face((200, 170, 150), (50, 100, 180), 60, 48)
    ok, png = cv2.imencode(".png", sample)
    assert ok
    monkeypatch.setattr(
        cf.pan_qr_adapter,
        "decode",
        lambda _img, debug_qr=False: PanQrResult(status="OK", version="v2", photo_bytes=png.tobytes()),
    )
    img, err = cf._extract_qr_photo(sample, sample, doc_type="pan", same_image=True)
    assert err is None
    assert img is not None and img.shape[:2] == (60, 48)

    monkeypatch.setattr(
        cf.pan_qr_adapter,
        "decode",
        lambda _img, debug_qr=False: PanQrResult(status="QR_NOT_FOUND", version=None, photo_bytes=None),
    )
    missing, err2 = cf._extract_qr_photo(sample, sample, doc_type="pan", same_image=True)
    assert missing is None and err2 == "NO_QR"


def test_is_plausible_qr_detection_filters_tiny_and_bad_landmarks() -> None:
    from ocr_module.face_compare import _is_plausible_qr_detection

    good_kps = np.array([[52, 62], [108, 62], [80, 92], [58, 122], [102, 122]], dtype=np.float32)
    assert _is_plausible_qr_detection((20, 20, 140, 150), good_kps, 160, 160, 0.82, 0.5)
    assert _is_plausible_qr_detection((20, 20, 140, 150), good_kps, 160, 160, 0.35, 0.5)

    # 15px false-positive patch inside 60px portrait (40px inside 160px upscaled) at conf=0.3277.
    tiny_kps = np.array([[72, 42], [88, 42], [80, 52], [74, 62], [86, 62]], dtype=np.float32)
    assert not _is_plausible_qr_detection((60, 30, 100, 70), tiny_kps, 160, 160, 0.3277, 0.5)

    # Collapsed eye distance or out-of-bounds landmarks must be rejected.
    collapsed_kps = np.array([[80, 62], [82, 62], [81, 92], [75, 122], [85, 122]], dtype=np.float32)
    assert not _is_plausible_qr_detection((20, 20, 140, 150), collapsed_kps, 160, 160, 0.9, 0.5)
    oob_kps = np.array([[-90, 62], [108, 62], [80, 92], [58, 122], [102, 122]], dtype=np.float32)
    assert not _is_plausible_qr_detection((20, 20, 140, 150), oob_kps, 160, 160, 0.9, 0.5)


def test_scrfd_qr_tries_padded_before_low_thresh_and_rejects_tiny_fp() -> None:
    from ocr_module.face_compare import SCRFDDetector

    class _StubDet:
        def __init__(self, handler):
            self.det_thresh = 0.5
            self._handler = handler
            self.calls: list[tuple[tuple[int, int], float]] = []

        def detect(self, img, max_num=0, metric="default"):
            del max_num, metric
            self.calls.append((img.shape[:2], self.det_thresh))
            return self._handler(img.shape[:2], self.det_thresh)

    class _StubAlign:
        def __init__(self):
            self.seen: list[tuple[tuple[int, int], np.ndarray]] = []

        def norm_crop(self, img, landmark, image_size=112):
            self.seen.append((img.shape[:2], landmark.copy()))
            return cv2.resize(img, (image_size, image_size))

    qr_img = _make_textured_face((210, 175, 145), (70, 110, 150), 160, 160)

    # Case 1: unpadded misses at 0.5 and emits a tiny 0.33 FP at 0.15; padded hits 0.84 at 0.5.
    def _padded_wins(shape, thresh):
        if shape == (160, 160):
            if thresh >= 0.5:
                return np.empty((0, 5)), np.empty((0, 5, 2))
            return (
                np.array([[60, 30, 100, 70, 0.33]], dtype=np.float32),
                np.array([[[72, 42], [88, 42], [80, 52], [74, 62], [86, 62]]], dtype=np.float32),
            )
        if shape == (320, 320):  # pad_50 = 80
            return (
                np.array([[100, 96, 220, 224, 0.84]], dtype=np.float32),
                np.array([[[132, 142], [188, 142], [160, 172], [138, 202], [182, 202]]], dtype=np.float32),
            )
        return np.empty((0, 5)), np.empty((0, 5, 2))

    det_obj = SCRFDDetector.__new__(SCRFDDetector)
    det_obj._det = _StubDet(_padded_wins)
    det_obj._face_align = _StubAlign()
    res = det_obj.detect_and_align(qr_img, det_thresh=0.5, is_qr=True, qr_low_thresh=0.15, scale_from_native=160 / 60)
    assert not res.used_fallback
    assert res.det_conf == pytest.approx(0.84)
    assert res.bbox == (20, 16, 140, 144)
    assert res.native_face_px is not None and res.native_face_px >= 44
    # Must never have dropped below 0.5 before finding the padded face.
    assert all(th >= 0.5 for _, th in det_obj._det.calls)
    # Landmarks passed to norm_crop must be shifted back to the unpadded 160x160 image.
    assert det_obj._face_align.seen[0][0] == (160, 160)
    assert det_obj._face_align.seen[0][1][0, 0] == pytest.approx(52.0)

    # Case 2: only tiny 0.33 FP exists anywhere -> rejected and falls back cleanly.
    def _only_tiny_fp(shape, thresh):
        if thresh >= 0.5:
            return np.empty((0, 5)), np.empty((0, 5, 2))
        if shape == (160, 160):
            return (
                np.array([[60, 30, 100, 70, 0.33]], dtype=np.float32),
                np.array([[[72, 42], [88, 42], [80, 52], [74, 62], [86, 62]]], dtype=np.float32),
            )
        return np.empty((0, 5)), np.empty((0, 5, 2))

    det_obj._det = _StubDet(_only_tiny_fp)
    det_obj._face_align = _StubAlign()
    fb = det_obj.detect_and_align(qr_img, det_thresh=0.5, is_qr=True, qr_low_thresh=0.15, scale_from_native=160 / 60)
    assert fb.used_fallback
    assert fb.det_conf is None
    assert not det_obj._face_align.seen


def test_compare_faces_returns_unwarped_qr_preview_on_low_conf_or_fallback() -> None:
    import base64

    card = _make_textured_face((200, 170, 150), (60, 90, 140), 180, 150)
    # Distinct rectangular QR photo (60x90) so we can verify aspect ratio is preserved when un-warped.
    qr = np.full((90, 60, 3), (30, 60, 190), dtype=np.uint8)
    cv2.rectangle(qr, (10, 15), (50, 75), (220, 200, 180), -1)
    embs = {"adaface": _MeanColorEmbedder("adaface"), "arcface": _MeanColorEmbedder("arcface")}
    cfg = _base_config()

    for det in (
        _FakeDetector(card_ok=True, qr_ok=False),
        _FakeDetector(card_ok=True, qr_ok=True, qr_conf=0.33, qr_px=40),
    ):
        res = compare_faces(card, qr, config=cfg, detector=det, embedders=embs)
        raw_jpg = base64.b64decode(res["qr_photo"].split(",", 1)[1])
        thumb = cv2.imdecode(np.frombuffer(raw_jpg, np.uint8), cv2.IMREAD_COLOR)
        assert thumb is not None
        # Rectangular QR aspect ratio (h > w) must be preserved instead of a square 112x112 crop.
        assert thumb.shape[0] > thumb.shape[1]

    # Confident QR detection still returns the 112x112 aligned preview.
    ok_res = compare_faces(card, qr, config=cfg, detector=_FakeDetector(qr_conf=0.92, qr_px=40), embedders=embs)
    ok_jpg = base64.b64decode(ok_res["qr_photo"].split(",", 1)[1])
    ok_thumb = cv2.imdecode(np.frombuffer(ok_jpg, np.uint8), cv2.IMREAD_COLOR)
    assert ok_thumb is not None and ok_thumb.shape[:2] == (112, 112)
