"""Robust, calibrated local card-photo vs QR-photo face comparison."""

from __future__ import annotations

import base64
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from .schemas import BBox

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.json"
_BASE_DIR = Path(__file__).parent


class FaceEmbedder(Protocol):
    """Protocol for face embedding backends returning 512-d L2-normalized vectors."""

    name: str

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        """Return a 1-D L2-normalized embedding for a 112x112 BGR aligned face."""


@dataclass
class AlignedFace:
    """Result of face detection and 5-landmark ArcFace template alignment."""

    aligned_112: np.ndarray | None
    bbox: BBox | None
    det_conf: float | None
    native_face_px: int | None
    used_fallback: bool
    landmarks: np.ndarray | None = None


def load_face_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load thresholds, weights, quality gates, and model paths from config.json."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _resolve_path(raw: str) -> Path:
    path = Path(os.path.expanduser(raw))
    if path.is_absolute():
        return path
    return _BASE_DIR / path


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.zeros_like(arr)
    return arr / norm


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(np.dot(_l2_normalize(a), _l2_normalize(b)), -1.0, 1.0))


def embed_with_flip(embedder: FaceEmbedder, aligned_bgr_112: np.ndarray) -> np.ndarray:
    """Test-time horizontal-flip augmentation: average original and flipped embeddings."""
    e_orig = _l2_normalize(embedder.embed(aligned_bgr_112))
    flipped = cv2.flip(aligned_bgr_112, 1)
    e_flip = _l2_normalize(embedder.embed(flipped))
    return _l2_normalize(e_orig + e_flip)


def upscale_qr_preserving_aspect(
    qr_photo: np.ndarray,
    *,
    target_min_side: int = 160,
    max_factor: float = 4.0,
) -> tuple[np.ndarray, float]:
    """Upscale a tiny QR portrait using Lanczos4 while strictly preserving aspect ratio."""
    h, w = qr_photo.shape[:2]
    min_side = min(h, w)
    if min_side <= 0 or min_side >= target_min_side:
        return qr_photo.copy(), 1.0
    scale = min(float(max_factor), float(target_min_side) / float(min_side))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    upscaled = cv2.resize(qr_photo, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    return upscaled, scale


def _centered_square_crop(image: np.ndarray, size: int = 112) -> tuple[np.ndarray, BBox]:
    """Aspect-preserving centered square crop resized to 112x112 (no distortion)."""
    h, w = image.shape[:2]
    side = min(h, w)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    crop = image[y1 : y1 + side, x1 : x1 + side]
    interp = cv2.INTER_LANCZOS4 if side < size else cv2.INTER_AREA
    return cv2.resize(crop, (size, size), interpolation=interp), (x1, y1, x1 + side, y1 + side)


def _laplacian_blur_var(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_quality(
    face_image: np.ndarray,
    native_face_px: int | None,
    det_conf: float | None,
    quality_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Estimate face size, blur variance (Laplacian), and detector confidence."""
    blur_var = _laplacian_blur_var(face_image)
    face_px = native_face_px if native_face_px is not None else int(min(face_image.shape[:2]))
    min_px = int(quality_cfg.get("min_qr_face_px", 28))
    min_blur = float(quality_cfg.get("min_qr_blur_var", 30.0))
    min_conf = float(quality_cfg.get("min_qr_det_conf", 0.5))

    low_reasons: list[str] = []
    if face_px < min_px:
        low_reasons.append("SMALL_FACE")
    if blur_var < min_blur:
        low_reasons.append("BLURRY")
    if det_conf is None or det_conf < min_conf:
        low_reasons.append("LOW_DET_CONF")

    return {
        "face_px": int(face_px),
        "blur_var": round(blur_var, 2),
        "det_conf": round(float(det_conf), 4) if det_conf is not None else None,
        "low_quality": bool(low_reasons),
        "reasons": low_reasons,
    }


def make_degraded_card_face(
    aligned_card_112: np.ndarray,
    native_qr_face_px: int | None,
    *,
    jpeg_quality: int = 65,
) -> np.ndarray:
    """Degrade aligned card face to match QR resolution and JPEG compression artifacts."""
    target_px = max(16, min(112, int(native_qr_face_px or 48)))
    small = cv2.resize(
        aligned_card_112, (target_px, target_px), interpolation=cv2.INTER_AREA
    )
    ok, buf = cv2.imencode(
        ".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 15, 95))]
    )
    if ok:
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if decoded is not None:
            small = decoded
    return cv2.resize(small, (112, 112), interpolation=cv2.INTER_LANCZOS4)


def _crop_with_margin(image: np.ndarray, bbox: BBox | None, pad_x: float = 0.35, pad_y: float = 0.45) -> np.ndarray:
    """Crop comfortably around a face bbox for UI display without tight clipping."""
    if bbox is None:
        return image
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx1 = max(0, int(round(x1 - bw * pad_x)))
    cy1 = max(0, int(round(y1 - bh * pad_y * 0.85)))
    cx2 = min(w, int(round(x2 + bw * pad_x)))
    cy2 = min(h, int(round(y2 + bh * pad_y)))
    crop = image[cy1:cy2, cx1:cx2]
    return crop if crop.size > 0 else image


def _encode_thumbnail_data_url(image: np.ndarray | None, max_side: int = 160) -> str | None:
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    thumb = (
        cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image
    )
    ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _default_ort_threads() -> int:
    raw = os.getenv("FORGECATCH_ORT_THREADS")
    if raw and raw.isdigit():
        return max(1, min(16, int(raw)))
    return min(6, max(2, (os.cpu_count() or 4) // 2))


def _cpu_model(path: Path):
    # Use P-core-friendly thread count and keep InsightFace's provider banner off stdout.
    import contextlib
    import sys
    from insightface.model_zoo.model_zoo import ModelRouter
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = _default_ort_threads()
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    with contextlib.redirect_stdout(sys.stderr):
        return ModelRouter(str(path)).get_model(sess_options=options, providers=["CPUExecutionProvider"])


def _is_plausible_qr_detection(
    bbox: BBox,
    kps: np.ndarray,
    orig_w: int,
    orig_h: int,
    conf: float | None,
    det_thresh: float,
) -> bool:
    """Reject tiny or degenerate landmark false positives inside QR portrait crops."""
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    if bw < 1 or bh < 1:
        return False
    min_orig = float(max(1, min(orig_h, orig_w)))
    min_ratio = float(min(bw, bh)) / min_orig
    # Low-confidence retries must span a realistic fraction of a portrait crop so a
    # patch around an eye or cheek is never blown up via norm_crop.
    min_required = 0.40 if (conf is None or conf < det_thresh) else 0.25
    if min_ratio < min_required:
        return False
    pts = np.asarray(kps, dtype=np.float32)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        return False
    if (
        np.any(pts[:, 0] < -0.25 * orig_w)
        or np.any(pts[:, 0] > 1.25 * orig_w)
        or np.any(pts[:, 1] < -0.25 * orig_h)
        or np.any(pts[:, 1] > 1.25 * orig_h)
    ):
        return False
    eye_dist = float(np.linalg.norm(pts[1] - pts[0]))
    if eye_dist < 0.12 * min_orig or eye_dist < 0.18 * float(bw):
        return False
    return True


def _qr_display_image(
    qr_aligned: AlignedFace,
    qr_upscaled: np.ndarray,
    qr_quality: dict[str, Any],
) -> np.ndarray:
    """Return the aligned face when reliable, else the un-warped extracted QR portrait."""
    reasons = set(qr_quality.get("reasons") or ())
    if qr_aligned.used_fallback or "LOW_DET_CONF" in reasons or "SMALL_FACE" in reasons:
        return qr_upscaled
    return qr_aligned.aligned_112 if qr_aligned.aligned_112 is not None else qr_upscaled


class SCRFDDetector:
    """Offline InsightFace SCRFD detector loaded directly from local .onnx files."""

    def __init__(self, det_onnx_path: Path, det_size: tuple[int, int] = (640, 640)) -> None:
        from insightface.utils import face_align  # type: ignore[import-not-found]

        self._face_align = face_align
        self._det = _cpu_model(det_onnx_path)
        self._det.prepare(ctx_id=-1, input_size=det_size, det_thresh=0.5)
        self._det_size = det_size

    def _collect_candidates(
        self,
        candidate: np.ndarray,
        thresh: float,
        pad_offset: int,
        orig_w: int,
        orig_h: int,
        *,
        is_qr: bool,
        det_thresh: float,
    ) -> list[tuple[float, float, BBox, np.ndarray]]:
        """Run SCRFD on one candidate image and return (conf, area, bbox, kps) tuples."""
        self._det.det_thresh = float(thresh)
        bboxes, kpss = self._det.detect(candidate, max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0 or kpss is None or len(kpss) == 0:
            return []
        accepted: list[tuple[float, float, BBox, np.ndarray]] = []
        for raw_box, raw_kps in zip(bboxes, kpss, strict=False):
            box = raw_box.copy()
            kps = raw_kps.copy()
            conf = float(box[4]) if len(box) > 4 else None
            if pad_offset > 0:
                box[:4] -= float(pad_offset)
                kps -= float(pad_offset)
            bbox: BBox = (
                max(0, int(round(box[0]))),
                max(0, int(round(box[1]))),
                min(orig_w, int(round(box[2]))),
                min(orig_h, int(round(box[3]))),
            )
            if is_qr and not _is_plausible_qr_detection(
                bbox, kps, orig_w, orig_h, conf, det_thresh
            ):
                continue
            area = float(max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1]))
            if area <= 0.0:
                continue
            accepted.append((conf if conf is not None else 0.0, area, bbox, kps))
        return accepted

    def detect_and_align(
        self,
        image: np.ndarray,
        *,
        det_thresh: float = 0.5,
        is_qr: bool = False,
        qr_low_thresh: float = 0.15,
        scale_from_native: float = 1.0,
    ) -> AlignedFace:
        """Detect face bbox + 5 landmarks and warp via norm_crop to 112x112."""
        orig_h, orig_w = image.shape[:2]
        candidates: list[tuple[np.ndarray, int]] = [(image, 0)]
        if is_qr:
            pad_25 = max(24, int(max(orig_h, orig_w) * 0.25))
            pad_50 = max(48, int(max(orig_h, orig_w) * 0.50))
            border_val = 255 if image.ndim == 2 else (255, 255, 255)
            # Tightly-cropped QR headshots often fail unpadded at det_thresh; padding
            # at full threshold restores the face before any low-threshold retry runs.
            candidates.extend(
                [
                    (
                        cv2.copyMakeBorder(
                            image, pad_50, pad_50, pad_50, pad_50, cv2.BORDER_CONSTANT, value=border_val
                        ),
                        pad_50,
                    ),
                    (
                        cv2.copyMakeBorder(image, pad_50, pad_50, pad_50, pad_50, cv2.BORDER_REPLICATE),
                        pad_50,
                    ),
                    (
                        cv2.copyMakeBorder(image, pad_25, pad_25, pad_25, pad_25, cv2.BORDER_REPLICATE),
                        pad_25,
                    ),
                ]
            )

        best: tuple[float, float, BBox, np.ndarray] | None = None
        for candidate, pad_offset in candidates:
            hits = self._collect_candidates(
                candidate,
                det_thresh,
                pad_offset,
                orig_w,
                orig_h,
                is_qr=is_qr,
                det_thresh=det_thresh,
            )
            if hits:
                key = (lambda h: (h[0], h[1])) if is_qr else (lambda h: (h[1], h[0]))
                best = max(hits, key=key)
                break

        if best is None and is_qr and qr_low_thresh < det_thresh:
            low_hits: list[tuple[float, float, BBox, np.ndarray]] = []
            for candidate, pad_offset in candidates:
                low_hits.extend(
                    self._collect_candidates(
                        candidate,
                        qr_low_thresh,
                        pad_offset,
                        orig_w,
                        orig_h,
                        is_qr=True,
                        det_thresh=det_thresh,
                    )
                )
            if low_hits:
                best = max(low_hits, key=lambda h: (h[0], h[1]))

        if best is not None:
            conf, _area, bbox, kps = best
            # Align from original image (never from a padded canvas).
            aligned = self._face_align.norm_crop(image, landmark=kps, image_size=112)
            det_min_px = int(
                round(min(bbox[2] - bbox[0], bbox[3] - bbox[1]) / max(1e-6, scale_from_native))
            )
            return AlignedFace(
                aligned_112=aligned,
                bbox=bbox,
                det_conf=conf,
                native_face_px=max(1, det_min_px),
                used_fallback=False,
                landmarks=kps,
            )

        if is_qr:
            crop, bbox = _centered_square_crop(image, size=112)
            native_px = int(round(min(orig_h, orig_w) / max(1e-6, scale_from_native)))
            return AlignedFace(
                aligned_112=crop,
                bbox=bbox,
                det_conf=None,
                native_face_px=max(1, native_px),
                used_fallback=True,
                landmarks=None,
            )

        return AlignedFace(
            aligned_112=None,
            bbox=None,
            det_conf=None,
            native_face_px=None,
            used_fallback=False,
        )


class ArcFaceEmbedder:
    """Offline InsightFace recognition embedder loaded directly from local .onnx."""

    name = "arcface"

    def __init__(self, rec_onnx_path: Path) -> None:

        self.model_path = rec_onnx_path
        self._model = _cpu_model(rec_onnx_path)
        self._model.prepare(ctx_id=-1)

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        feat = self._model.get_feat(aligned_bgr_112)
        return _l2_normalize(feat)


class AdaFaceEmbedder:
    """Offline AdaFace IR-101 embedder supporting ONNX or local PyTorch checkpoints.

    Normalization matches official mk-minchul/AdaFace inference.py:
        BGR uint8 (112x112) -> ((bgr / 255.0) - 0.5) / 0.5 -> NCHW float32
    """

    name = "adaface"

    def __init__(self, onnx_path: Path | None = None, checkpoint_path: Path | None = None) -> None:
        self._session: Any = None
        self._input_name: str | None = None
        self._torch_model: Any = None

        if onnx_path and onnx_path.is_file():
            import onnxruntime as ort  # type: ignore[import-not-found]

            options = ort.SessionOptions()
            options.intra_op_num_threads = _default_ort_threads()
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(onnx_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            return

        if checkpoint_path and checkpoint_path.is_file():
            import torch  # type: ignore[import-not-found]

            if checkpoint_path.suffix.lower() in {".pt", ".ts"}:
                model = torch.jit.load(str(checkpoint_path), map_location="cpu")
                model.eval()
                self._torch_model = model
                return

            # Official .ckpt state dict requires AdaFace's net.py (build_model('ir_101')).
            try:
                import net as adaface_net  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Found AdaFace .ckpt weights, but official AdaFace net.py is not on PYTHONPATH. "
                    "Place ONNX model at models/adaface_ir101.onnx or add mk-minchul/AdaFace net.py."
                ) from exc

            model = adaface_net.build_model("ir_101")
            ckpt = torch.load(str(checkpoint_path), map_location="cpu")
            state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            cleaned = {
                k[6:] if k.startswith("model.") else k: v
                for k, v in state_dict.items()
                if not k.startswith("head.")
            }
            model.load_state_dict(cleaned, strict=False)
            model.eval()
            self._torch_model = model
            return

        raise FileNotFoundError(
            "AdaFace IR-101 local model file not found "
            f"(checked onnx={onnx_path}, ckpt={checkpoint_path})."
        )

    @staticmethod
    def preprocess_bgr(aligned_bgr_112: np.ndarray) -> np.ndarray:
        """Official AdaFace BGR preprocessing: ((bgr / 255.0) - 0.5) / 0.5 in NCHW."""
        if aligned_bgr_112.shape[:2] != (112, 112):
            aligned_bgr_112 = cv2.resize(
                aligned_bgr_112, (112, 112), interpolation=cv2.INTER_LANCZOS4
            )
        norm = ((aligned_bgr_112.astype(np.float32) / 255.0) - 0.5) / 0.5
        return np.transpose(norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        blob = self.preprocess_bgr(aligned_bgr_112)
        if self._session is not None and self._input_name is not None:
            outputs = self._session.run(None, {self._input_name: blob})
            return _l2_normalize(outputs[0])

        import torch  # type: ignore[import-not-found]

        with torch.no_grad():
            tensor = torch.from_numpy(blob)
            out = self._torch_model(tensor)
            feat = out[0] if isinstance(out, (tuple, list)) else out
            return _l2_normalize(feat.cpu().numpy())


_RUNTIME_CACHE: dict[str, Any] = {}


def _load_local_models(cfg: dict[str, Any]) -> tuple[SCRFDDetector | None, dict[str, FaceEmbedder], list[str]]:
    """Load locally cached SCRFD, ArcFace, and AdaFace models with zero network calls."""
    cache_key = json.dumps(cfg.get("models", {}), sort_keys=True)
    if cache_key in _RUNTIME_CACHE:
        return _RUNTIME_CACHE[cache_key]

    flags: list[str] = []
    models_cfg = cfg.get("models", {})
    arc_cfg = models_cfg.get("arcface", {})
    ada_cfg = models_cfg.get("adaface", {})

    pack = str(arc_cfg.get("pack", "buffalo_l"))
    model_dir = Path(os.path.expanduser(str(arc_cfg.get("model_root", "~/.insightface")))) / "models" / pack
    det_size_raw = arc_cfg.get("det_size", [640, 640])
    det_size = (int(det_size_raw[0]), int(det_size_raw[1]))

    detector: SCRFDDetector | None = None
    det_path = model_dir / "det_10g.onnx"
    if det_path.is_file():
        try:
            detector = SCRFDDetector(det_path, det_size=det_size)
        except Exception as exc:
            logger.warning("Local face component unavailable.")
            flags.append("DETECTOR_UNAVAILABLE")
    else:
        flags.append("DETECTOR_UNAVAILABLE")

    embedders: dict[str, FaceEmbedder] = {}
    if arc_cfg.get("enabled", True):
        # Prefer R100 (glintr100.onnx) if installed, else buffalo_l's w600k_r50.onnx.
        rec_path = next(
            (model_dir / name for name in ("glintr100.onnx", "w600k_r50.onnx") if (model_dir / name).is_file()),
            None,
        )
        if rec_path is not None:
            try:
                embedders["arcface"] = ArcFaceEmbedder(rec_path)
            except Exception as exc:
                logger.warning("Local face component unavailable.")
                flags.append("ARCFACE_UNAVAILABLE")
        else:
            flags.append("ARCFACE_UNAVAILABLE")

    if ada_cfg.get("enabled", True):
        onnx_p = _resolve_path(str(ada_cfg.get("onnx_path", "models/adaface_ir101.onnx")))
        ckpt_p = _resolve_path(str(ada_cfg.get("checkpoint_path", "models/adaface_ir101_webface12m.ckpt")))
        try:
            embedders["adaface"] = AdaFaceEmbedder(onnx_path=onnx_p, checkpoint_path=ckpt_p)
        except Exception as exc:
            logger.info("Local face component unavailable.")
            flags.append("ADAFACE_UNAVAILABLE")

    result = (detector, embedders, flags)
    _RUNTIME_CACHE[cache_key] = result
    return result


def _maybe_restore_qr_face(qr_img: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray | None, str | None]:
    """Optional GFPGAN face restoration (OFF by default). Never downloads weights."""
    rest_cfg = cfg.get("restoration", {})
    if not rest_cfg.get("enabled", False):
        return None, None
    model_path = _resolve_path(str(rest_cfg.get("model_path", "models/GFPGANv1.4.pth")))
    if not model_path.is_file():
        return None, "RESTORATION_MODEL_MISSING"
    try:
        from gfpgan import GFPGANer  # type: ignore[import-not-found]

        restorer = GFPGANer(model_path=str(model_path), upscale=1, arch="clean", channel_multiplier=2)
        _, _, restored = restorer.enhance(qr_img, has_aligned=True, only_center_face=True, paste_back=False)
        if restored is not None and restored.size > 0:
            return restored, None
    except Exception as exc:
        logger.warning("Local face component unavailable.")
        return None, "RESTORATION_FAILED"
    return None, "RESTORATION_FAILED"


def _is_clear_decision(
    per_model: dict[str, float],
    combined: float,
    eff_high: float,
    eff_low: float,
    clear_margin: float,
) -> bool:
    if not per_model:
        return False
    if combined >= eff_high + clear_margin and all(s >= eff_high for s in per_model.values()):
        return True
    if combined <= eff_low - clear_margin and all(s <= eff_low for s in per_model.values()):
        return True
    return False


def _weighted_combined(per_model: dict[str, float], weights: dict[str, float]) -> float:
    total_w = sum(weights.values()) or 1.0
    return float(sum(per_model[k] * (weights[k] / total_w) for k in per_model))


def _score_models(
    card_orig_112: np.ndarray,
    card_degr_112: np.ndarray | None,
    qr_aligned_112: np.ndarray,
    embedders: dict[str, FaceEmbedder],
    models_cfg: dict[str, Any],
    *,
    degrade_fn: Any | None = None,
    eff_high: float | None = None,
    eff_low: float | None = None,
    fast_path: bool = False,
    clear_margin: float = 0.08,
) -> tuple[float | None, float | None, float | None, dict[str, str]]:
    """Score models, using a single unflipped pass on clear scores when fast_path=True."""
    if not embedders:
        return None, None, None, {}

    weights = {
        name: float(models_cfg.get(name, {}).get("weight", 1.0))
        for name in embedders
    }
    use_fast = fast_path and eff_high is not None and eff_low is not None

    if use_fast:
        qr_orig_embs: dict[str, np.ndarray] = {}
        card_orig_embs: dict[str, np.ndarray] = {}
        fast_scores: dict[str, float] = {}
        for name, emb_model in embedders.items():
            q_emb = _l2_normalize(emb_model.embed(qr_aligned_112))
            c_emb = _l2_normalize(emb_model.embed(card_orig_112))
            qr_orig_embs[name] = q_emb
            card_orig_embs[name] = c_emb
            fast_scores[name] = _cosine_similarity(c_emb, q_emb)
        fast_combined = _weighted_combined(fast_scores, weights)
        if _is_clear_decision(fast_scores, fast_combined, float(eff_high), float(eff_low), clear_margin):
            return (
                round(fast_scores["adaface"], 4) if "adaface" in fast_scores else None,
                round(fast_scores["arcface"], 4) if "arcface" in fast_scores else None,
                round(fast_combined, 4),
                {name: "original_fast" for name in fast_scores},
            )
    else:
        qr_orig_embs = {}
        card_orig_embs = {}

    if card_degr_112 is None and degrade_fn is not None:
        card_degr_112 = degrade_fn()

    per_model: dict[str, float] = {}
    variant_used: dict[str, str] = {}
    flipped_qr = cv2.flip(qr_aligned_112, 1)
    flipped_card = cv2.flip(card_orig_112, 1)

    for name, emb_model in embedders.items():
        if name in qr_orig_embs:
            q_flip = _l2_normalize(emb_model.embed(flipped_qr))
            qr_emb = _l2_normalize(qr_orig_embs[name] + q_flip)
            c_flip = _l2_normalize(emb_model.embed(flipped_card))
            orig_emb = _l2_normalize(card_orig_embs[name] + c_flip)
        else:
            qr_emb = embed_with_flip(emb_model, qr_aligned_112)
            orig_emb = embed_with_flip(emb_model, card_orig_112)

        sim_orig = _cosine_similarity(orig_emb, qr_emb)
        if card_degr_112 is not None:
            degr_emb = embed_with_flip(emb_model, card_degr_112)
            sim_degr = _cosine_similarity(degr_emb, qr_emb)
        else:
            sim_degr = -2.0

        if sim_degr >= sim_orig:
            per_model[name] = sim_degr
            variant_used[name] = "degraded"
        else:
            per_model[name] = sim_orig
            variant_used[name] = "original"

    combined = _weighted_combined(per_model, weights)
    return (
        round(per_model["adaface"], 4) if "adaface" in per_model else None,
        round(per_model["arcface"], 4) if "arcface" in per_model else None,
        round(combined, 4),
        variant_used,
    )


def _resolve_thresholds(
    cfg: dict[str, Any],
    active_models: list[str] | tuple[str, ...] | set[str],
) -> tuple[float, float, float, str, str]:
    """Select (T_high, T_low, margin, model_key, source) matching loaded embedders."""
    model_key = "+".join(sorted(active_models))
    base_thr = cfg.get("thresholds") or {}
    by_model = cfg.get("thresholds_by_model")
    entry = by_model.get(model_key) if isinstance(by_model, dict) and model_key else None
    if isinstance(entry, dict) and "T_high" in entry and "T_low" in entry:
        thr = entry
        source = "thresholds_by_model"
    else:
        thr = base_thr
        source = "thresholds"
    t_high = float(thr.get("T_high", base_thr.get("T_high", 0.45)))
    t_low = float(thr.get("T_low", base_thr.get("T_low", 0.25)))
    margin = float(
        thr.get(
            "uncertain_margin_low_quality",
            base_thr.get("uncertain_margin_low_quality", 0.1),
        )
    )
    return t_high, t_low, margin, model_key, source


def _decide_status(
    combined: float | None,
    t_high: float,
    t_low: float,
    margin: float,
    low_qr_quality: bool,
) -> tuple[str, float, float]:
    eff_high = min(1.0, t_high + margin) if low_qr_quality else t_high
    eff_low = max(-1.0, t_low - margin) if low_qr_quality else t_low
    if combined is None:
        return "PHOTO_NOT_FOUND", eff_high, eff_low
    if combined >= eff_high:
        return "SAME_PERSON_LIKELY", eff_high, eff_low
    if combined <= eff_low:
        return "DIFFERENT_PERSON_LIKELY", eff_high, eff_low
    return "UNCERTAIN", eff_high, eff_low


def compare_faces(
    card_image: np.ndarray,
    qr_photo: np.ndarray | None,
    *,
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
    detector: Any | None = None,
    embedders: dict[str, FaceEmbedder] | None = None,
    debug_qr: bool | None = None,
    precomputed_card_aligned: AlignedFace | None = None,
) -> dict[str, Any]:
    """Compare card portrait vs QR-embedded portrait with alignment and domain matching."""
    cfg = config if config is not None else load_face_config(config_path)
    quality_flags: list[str] = []

    if qr_photo is None or qr_photo.size == 0:
        quality_flags.append("QR_PHOTO_MISSING")
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "PHOTO_NOT_FOUND",
            "abstention_reason": "QR_PHOTO_MISSING",
            "quality_flags": quality_flags,
            "variant_used": {},
            "card_photo": None,
            "qr_photo": None,
            "note": "No embedded QR photo available for comparison.",
        }

    qr_h, qr_w = qr_photo.shape[:2]

    if detector is None or embedders is None:
        loaded_det, loaded_embs, model_flags = _load_local_models(cfg)
        quality_flags.extend(model_flags)
        if detector is None:
            detector = loaded_det
        if embedders is None:
            embedders = loaded_embs

    models_cfg = cfg.get("models", {})
    arc_cfg = models_cfg.get("arcface", {})
    dom_cfg = cfg.get("domain_matching", {})
    qual_cfg = cfg.get("quality", {})
    fast_cfg = cfg.get("fast_path") or {}
    fast_enabled = bool(fast_cfg.get("enabled", True))
    clear_margin = float(fast_cfg.get("clear_margin", 0.08))

    if detector is None:
        quality_flags.append("DETECTOR_UNAVAILABLE")
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "PHOTO_NOT_FOUND",
            "abstention_reason": "DETECTOR_UNAVAILABLE",
            "quality_flags": quality_flags,
            "variant_used": {},
            "card_photo": None,
            "qr_photo": _encode_thumbnail_data_url(qr_photo),
            "note": "SCRFD face detector is not available locally.",
        }

    # Step 1: Upscale tiny QR portrait preserving aspect ratio.
    qr_upscaled, qr_scale = upscale_qr_preserving_aspect(
        qr_photo,
        target_min_side=int(dom_cfg.get("qr_upscale_target_min_side", 160)),
        max_factor=float(dom_cfg.get("qr_upscale_max_factor", 4.0)),
    )

    # Step 2: Detect & align both faces to 112x112 ArcFace template.
    det_thresh = float(arc_cfg.get("det_thresh", 0.5))
    qr_low_thresh = float(arc_cfg.get("qr_low_det_thresh", 0.15))

    card_aligned = (
        precomputed_card_aligned
        if precomputed_card_aligned is not None
        else detector.detect_and_align(card_image, det_thresh=det_thresh, is_qr=False)
    )
    if card_aligned.aligned_112 is None:
        quality_flags.append("CARD_FACE_NOT_FOUND")
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "PHOTO_NOT_FOUND",
            "abstention_reason": "CARD_FACE_NOT_FOUND",
            "quality_flags": quality_flags,
            "variant_used": {},
            "card_photo": None,
            "qr_photo": _encode_thumbnail_data_url(qr_upscaled),
            "note": "No face detected on the card image.",
        }

    qr_aligned = detector.detect_and_align(
        qr_upscaled,
        det_thresh=det_thresh,
        is_qr=True,
        qr_low_thresh=qr_low_thresh,
        scale_from_native=qr_scale,
    )
    if qr_aligned.used_fallback:
        quality_flags.append("ALIGNMENT_FALLBACK")

    if qr_aligned.aligned_112 is None:
        quality_flags.append("QR_FACE_NOT_FOUND")
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "PHOTO_NOT_FOUND",
            "abstention_reason": "QR_FACE_NOT_FOUND",
            "quality_flags": quality_flags,
            "variant_used": {},
            "card_photo": _encode_thumbnail_data_url(card_aligned.aligned_112),
            "qr_photo": _encode_thumbnail_data_url(qr_upscaled),
            "note": "No face could be extracted from the QR photo.",
        }

    # Step 3: Estimate quality on QR face.
    qr_quality = estimate_quality(
        qr_photo, qr_aligned.native_face_px, qr_aligned.det_conf, qual_cfg
    )
    if qr_quality["low_quality"]:
        quality_flags.append("LOW_QR_QUALITY")
        quality_flags.extend(qr_quality["reasons"])

    card_quality = estimate_quality(
        card_aligned.aligned_112, card_aligned.native_face_px, card_aligned.det_conf, qual_cfg
    )

    # Step 4: Model inference (fast single unflipped pass on clear scores; escalate to
    # flip augmentation + domain-matched degraded card copy only when borderline).
    if not embedders:
        quality_flags.append("NO_RECOGNITION_MODEL")
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "UNCERTAIN",
            "abstention_reason": "NO_RECOGNITION_MODEL",
            "quality_flags": quality_flags,
            "variant_used": {},
            "quality": {"qr": qr_quality, "card": card_quality},
            "card_photo": _encode_thumbnail_data_url(card_aligned.aligned_112),
            "qr_photo": _encode_thumbnail_data_url(_qr_display_image(qr_aligned, qr_upscaled, qr_quality)),
            "note": "No local face recognition model available; similarity not computed.",
        }

    t_high, t_low, margin, model_key, thr_source = _resolve_thresholds(cfg, list(embedders.keys()))
    eff_high = min(1.0, t_high + margin) if qr_quality["low_quality"] else t_high
    eff_low = max(-1.0, t_low - margin) if qr_quality["low_quality"] else t_low

    degrade_fn = lambda: make_degraded_card_face(
        card_aligned.aligned_112,
        qr_aligned.native_face_px,
        jpeg_quality=int(dom_cfg.get("degrade_jpeg_quality", 65)),
    )
    s_ada, s_arc, combined, variant_used = _score_models(
        card_aligned.aligned_112,
        None,
        qr_aligned.aligned_112,
        embedders,
        models_cfg,
        degrade_fn=degrade_fn,
        eff_high=eff_high,
        eff_low=eff_low,
        fast_path=fast_enabled,
        clear_margin=clear_margin,
    )

    # Step 5: Optional restoration experiment (OFF by default).
    restoration_info: dict[str, Any] | None = None
    restored_qr, rest_err = _maybe_restore_qr_face(qr_aligned.aligned_112, cfg)
    if rest_err:
        quality_flags.append(rest_err)
    elif restored_qr is not None:
        card_degraded = degrade_fn()
        r_ada, r_arc, r_comb, r_var = _score_models(
            card_aligned.aligned_112, card_degraded, restored_qr, embedders, models_cfg
        )
        restoration_info = {
            "enabled": True,
            "without_restoration": {"adaface": s_ada, "arcface": s_arc, "combined": combined},
            "with_restoration": {"adaface": r_ada, "arcface": r_arc, "combined": r_comb, "variant_used": r_var},
        }
        logger.info("Local restoration experiment completed.")
        s_ada, s_arc, combined, variant_used = r_ada, r_arc, r_comb, r_var
        quality_flags.append("RESTORATION_APPLIED")

    # Step 6: Decision logic with model-matched T_high/T_low and low-quality band widening.
    status, eff_high, eff_low = _decide_status(
        combined, t_high, t_low, margin, bool(qr_quality["low_quality"])
    )

    if qr_aligned.used_fallback or card_quality["low_quality"]:
        status = "UNCERTAIN"
    if card_quality["low_quality"]:
        quality_flags.append("LOW_CARD_QUALITY")
    result: dict[str, Any] = {
        "score_adaface": s_ada,
        "score_arcface": s_arc,
        "combined": combined,
        "status": status,
        "abstention_reason": None,
        "model_key": model_key,
        "thresholds_source": thr_source,
        "quality_flags": quality_flags,
        "variant_used": variant_used,
        "quality": {"qr": qr_quality, "card": card_quality},
        "thresholds_used": {"T_high": round(eff_high, 4), "T_low": round(eff_low, 4)},
        "card_bbox": list(card_aligned.bbox) if card_aligned.bbox else None,
        "qr_size": [qr_w, qr_h],
        "scale": round(qr_scale, 3),
        "aligned_size": 112,
        "card_photo": _encode_thumbnail_data_url(card_aligned.aligned_112),
        "qr_photo": _encode_thumbnail_data_url(_qr_display_image(qr_aligned, qr_upscaled, qr_quality)),
        "note": "Similarity signal only; combine with OCR/QR checks. Never a standalone forgery verdict.",
    }
    if restoration_info is not None:
        result["restoration"] = restoration_info

    return result


def compare_face_pair(
    image_a: np.ndarray | None,
    image_b: np.ndarray | None,
    *,
    mode: str = "card_to_qr",
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
    detector: Any | None = None,
    embedders: dict[str, FaceEmbedder] | None = None,
) -> dict[str, Any]:
    """Compare two face images in card_to_qr, card_to_card, or qr_to_qr mode."""
    if mode == "card_to_qr":
        if image_a is None or image_a.size == 0:
            return {
                "score_adaface": None,
                "score_arcface": None,
                "combined": None,
                "status": "PHOTO_NOT_FOUND",
                "abstention_reason": "CARD_IMAGE_MISSING",
                "quality_flags": ["CARD_IMAGE_MISSING"],
            }
        return compare_faces(
            image_a,
            image_b,
            config=config,
            config_path=config_path,
            detector=detector,
            embedders=embedders,
        )

    if mode not in {"card_to_card", "qr_to_qr"}:
        raise ValueError(f"Unsupported face comparison mode: {mode}")

    cfg = config if config is not None else load_face_config(config_path)
    quality_flags: list[str] = []
    if image_a is None or image_a.size == 0 or image_b is None or image_b.size == 0:
        reason = "REFERENCE_PHOTO_MISSING" if (image_b is None or image_b.size == 0) else "UPLOAD_PHOTO_MISSING"
        quality_flags.append(reason)
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "PHOTO_NOT_FOUND",
            "abstention_reason": reason,
            "quality_flags": quality_flags,
        }

    if detector is None or embedders is None:
        loaded_det, loaded_embs, model_flags = _load_local_models(cfg)
        quality_flags.extend(model_flags)
        if detector is None:
            detector = loaded_det
        if embedders is None:
            embedders = loaded_embs

    if detector is None:
        quality_flags.append("DETECTOR_UNAVAILABLE")
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "PHOTO_NOT_FOUND",
            "abstention_reason": "DETECTOR_UNAVAILABLE",
            "quality_flags": quality_flags,
        }

    models_cfg = cfg.get("models", {})
    arc_cfg = models_cfg.get("arcface", {})
    dom_cfg = cfg.get("domain_matching", {})
    qual_cfg = cfg.get("quality", {})
    thr_cfg = cfg.get("thresholds", {})
    det_thresh = float(arc_cfg.get("det_thresh", 0.5))
    qr_low_thresh = float(arc_cfg.get("qr_low_det_thresh", 0.15))

    is_qr = mode == "qr_to_qr"
    if is_qr:
        target_min = int(dom_cfg.get("qr_upscale_target_min_side", 160))
        max_fac = float(dom_cfg.get("qr_upscale_max_factor", 4.0))
        proc_a, scale_a = upscale_qr_preserving_aspect(image_a, target_min_side=target_min, max_factor=max_fac)
        proc_b, scale_b = upscale_qr_preserving_aspect(image_b, target_min_side=target_min, max_factor=max_fac)
    else:
        proc_a, scale_a = image_a, 1.0
        proc_b, scale_b = image_b, 1.0

    aligned_a = detector.detect_and_align(
        proc_a, det_thresh=det_thresh, is_qr=is_qr, qr_low_thresh=qr_low_thresh, scale_from_native=scale_a
    )
    if aligned_a.aligned_112 is None:
        code = "UPLOAD_FACE_NOT_FOUND"
        quality_flags.append(code)
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "PHOTO_NOT_FOUND",
            "abstention_reason": code,
            "quality_flags": quality_flags,
        }

    aligned_b = detector.detect_and_align(
        proc_b, det_thresh=det_thresh, is_qr=is_qr, qr_low_thresh=qr_low_thresh, scale_from_native=scale_b
    )
    if aligned_b.aligned_112 is None:
        code = "REFERENCE_FACE_NOT_FOUND"
        quality_flags.append(code)
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "PHOTO_NOT_FOUND",
            "abstention_reason": code,
            "quality_flags": quality_flags,
        }

    if aligned_a.used_fallback or aligned_b.used_fallback:
        quality_flags.append("ALIGNMENT_FALLBACK")

    if not embedders:
        quality_flags.append("NO_RECOGNITION_MODEL")
        return {
            "score_adaface": None,
            "score_arcface": None,
            "combined": None,
            "status": "UNCERTAIN",
            "abstention_reason": "NO_RECOGNITION_MODEL",
            "quality_flags": quality_flags,
            "photo_b": _encode_thumbnail_data_url(
                proc_b if (is_qr and aligned_b.used_fallback) else aligned_b.aligned_112
            ),
        }

    qual_a = estimate_quality(image_a if is_qr else aligned_a.aligned_112, aligned_a.native_face_px, aligned_a.det_conf, qual_cfg)
    qual_b = estimate_quality(image_b if is_qr else aligned_b.aligned_112, aligned_b.native_face_px, aligned_b.det_conf, qual_cfg)
    low_q = bool(is_qr and (qual_a["low_quality"] or qual_b["low_quality"]))
    if low_q:
        quality_flags.append("LOW_QR_QUALITY")

    t_high, t_low, margin, model_key, thr_source = _resolve_thresholds(cfg, list(embedders.keys()))
    eff_high = min(1.0, t_high + margin) if low_q else t_high
    eff_low = max(-1.0, t_low - margin) if low_q else t_low
    fast_cfg = cfg.get("fast_path") or {}
    s_ada, s_arc, combined, _variant_used = _score_models(
        aligned_a.aligned_112,
        None,
        aligned_b.aligned_112,
        embedders,
        models_cfg,
        eff_high=eff_high,
        eff_low=eff_low,
        fast_path=bool(fast_cfg.get("enabled", True)),
        clear_margin=float(fast_cfg.get("clear_margin", 0.08)),
    )
    status, eff_high, eff_low = _decide_status(combined, t_high, t_low, margin, low_q)
    if aligned_a.used_fallback or aligned_b.used_fallback:
        status = "UNCERTAIN"

    return {
        "mode": mode,
        "score_adaface": s_ada,
        "score_arcface": s_arc,
        "combined": combined,
        "status": status,
        "abstention_reason": None,
        "model_key": model_key,
        "thresholds_source": thr_source,
        "exact": False,
        "quality_flags": quality_flags,
        "thresholds_used": {"T_high": round(eff_high, 4), "T_low": round(eff_low, 4)},
        "aligned_size": 112,
        "photo_a": _encode_thumbnail_data_url(
            _qr_display_image(aligned_a, proc_a, qual_a) if is_qr else aligned_a.aligned_112
        ),
        "photo_b": _encode_thumbnail_data_url(
            _qr_display_image(aligned_b, proc_b, qual_b) if is_qr else aligned_b.aligned_112
        ),
    }
