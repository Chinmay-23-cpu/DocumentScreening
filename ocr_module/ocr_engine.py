"""OCR engine wrapper with PaddleOCR primary, EasyOCR fallback, and bbox un-mapping."""

from __future__ import annotations

import logging
import os
from typing import Any, Protocol

import cv2
import numpy as np

from .schemas import BBox, OCRToken, TransformMeta

logger = logging.getLogger(__name__)


class OCRBackend(Protocol):
    """Protocol implemented by OCR backends returning processed-image tokens."""

    name: str

    def read(self, image: np.ndarray) -> list[OCRToken]:
        """Run OCR on a preprocessed image and return tokens in that image's coords."""


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Convert grayscale/BGRA image to 3-channel BGR for OCR model input."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _quad_to_token(quad: Any, text: str, conf: float) -> OCRToken | None:
    """Convert a 4-point polygon, text, and score into an OCRToken."""
    cleaned = text.strip()
    if not cleaned:
        return None
    pts = [(float(p[0]), float(p[1])) for p in quad]
    if len(pts) < 4:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox: BBox = (
        int(round(min(xs))),
        int(round(min(ys))),
        int(round(max(xs))),
        int(round(max(ys))),
    )
    score = max(0.0, min(1.0, float(conf)))
    return OCRToken(text=cleaned, conf=score, bbox=bbox, polygon=pts)


class PaddleOCRBackend:
    """PaddleOCR backend supporting both 3.x (predict) and 2.x (ocr) APIs."""

    name = "paddleocr"

    def __init__(self, lang: str = "en") -> None:
        self.lang = lang
        self._engine: Any = None
        self._use_predict_api = False

    def _load(self) -> None:
        if self._engine is not None:
            return
        os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR  # type: ignore[import-not-found]

        rec_model = (
            "devanagari_PP-OCRv3_mobile_rec"
            if self.lang == "hi"
            else "en_PP-OCRv5_mobile_rec"
        )
        try:
            self._engine = PaddleOCR(
                text_detection_model_name="PP-OCRv3_mobile_det",
                text_recognition_model_name=rec_model,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=True,
                text_det_limit_side_len=960,
            )
            self._use_predict_api = hasattr(self._engine, "predict")
        except TypeError:
            try:
                self._engine = PaddleOCR(
                    lang=self.lang,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                )
                self._use_predict_api = hasattr(self._engine, "predict")
            except TypeError:
                # PaddleOCR 2.x signature fallback.
                self._engine = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
                self._use_predict_api = False

    def read(self, image: np.ndarray) -> list[OCRToken]:
        """Run PaddleOCR and return tokens in the input image coordinate frame."""
        self._load()
        bgr = _ensure_bgr(image)
        if self._use_predict_api:
            return self._parse_v3(self._engine.predict(bgr))
        return self._parse_v2(self._engine.ocr(bgr, cls=True))

    @staticmethod
    def _parse_v3(results: Any) -> list[OCRToken]:
        tokens: list[OCRToken] = []
        for res in results or []:
            if hasattr(res, "json") and isinstance(res.json, dict):
                payload = res.json.get("res", res.json)
            elif isinstance(res, dict):
                payload = res
            else:
                continue
            polys = payload.get("dt_polys") or payload.get("rec_polys") or []
            texts = payload.get("rec_texts") or []
            scores = payload.get("rec_scores") or []
            for poly, text, score in zip(polys, texts, scores):
                tok = _quad_to_token(poly, str(text), float(score))
                if tok is not None:
                    tokens.append(tok)
        return tokens

    @staticmethod
    def _parse_v2(results: Any) -> list[OCRToken]:
        tokens: list[OCRToken] = []
        for page in results or []:
            if not page:
                continue
            for entry in page:
                if not entry or len(entry) < 2:
                    continue
                quad, rec = entry[0], entry[1]
                if not rec or len(rec) < 2:
                    continue
                tok = _quad_to_token(quad, str(rec[0]), float(rec[1]))
                if tok is not None:
                    tokens.append(tok)
        return tokens


class EasyOCRBackend:
    """EasyOCR fallback backend configured for bilingual English + Hindi."""

    name = "easyocr"

    def __init__(self, languages: list[str] | None = None, gpu: bool = False) -> None:
        self.languages = languages or ["en", "hi"]
        self.gpu = gpu
        self._reader: Any = None

    def _load(self) -> None:
        if self._reader is not None:
            return
        import easyocr  # type: ignore[import-not-found]

        allow_download = os.getenv("OCR_ALLOW_MODEL_DOWNLOAD", "0").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        self._reader = easyocr.Reader(
            self.languages,
            gpu=self.gpu,
            download_enabled=allow_download,
        )

    def read(self, image: np.ndarray) -> list[OCRToken]:
        """Run EasyOCR ['en', 'hi'] and return tokens in the input image frame."""
        self._load()
        bgr = _ensure_bgr(image)
        results = self._reader.readtext(bgr, detail=1, paragraph=False)
        tokens: list[OCRToken] = []
        for entry in results or []:
            if len(entry) < 3:
                continue
            quad, text, conf = entry[0], entry[1], entry[2]
            tok = _quad_to_token(quad, str(text), float(conf))
            if tok is not None:
                tokens.append(tok)
        return tokens


def _map_tokens_to_original(
    tokens: list[OCRToken], transform: TransformMeta
) -> list[OCRToken]:
    """Project all token bboxes/polygons from processed coordinates to original image."""
    mapped: list[OCRToken] = []
    for tok in tokens:
        orig_bbox = transform.map_bbox_to_original(tok.bbox, tok.polygon)
        mapped.append(OCRToken(text=tok.text, conf=tok.conf, bbox=orig_bbox))
    return mapped


_PADDLE_CACHE: dict[str, PaddleOCRBackend] = {}
_EASY_CACHE: dict[tuple[tuple[str, ...], bool], EasyOCRBackend] = {}


def _get_paddle_backend(lang: str) -> PaddleOCRBackend:
    cached = _PADDLE_CACHE.get(lang)
    if cached is None:
        cached = PaddleOCRBackend(lang=lang)
        _PADDLE_CACHE[lang] = cached
    return cached


def _get_easy_backend(languages: list[str], gpu: bool = False) -> EasyOCRBackend:
    key = (tuple(languages), gpu)
    cached = _EASY_CACHE.get(key)
    if cached is None:
        cached = EasyOCRBackend(languages=languages, gpu=gpu)
        _EASY_CACHE[key] = cached
    return cached


def run_ocr(
    processed_image: np.ndarray,
    transform: TransformMeta,
    *,
    backend: OCRBackend | None = None,
    paddle_lang: str = "en",
) -> tuple[list[OCRToken], list[str]]:
    """Run OCR using injected backend, PaddleOCR, or EasyOCR ['en', 'hi'] fallback.

    Returns (tokens_in_original_coords, warnings).
    """
    warnings: list[str] = []

    if backend is not None:
        raw_tokens = backend.read(processed_image)
        return _map_tokens_to_original(raw_tokens, transform), warnings

    paddle = _get_paddle_backend(paddle_lang)
    try:
        raw_tokens = paddle.read(processed_image)
        return _map_tokens_to_original(raw_tokens, transform), warnings
    except Exception as exc:
        logger.warning("PaddleOCR unavailable (%s); falling back to EasyOCR.", exc)
        warnings.append(f"OCR_FALLBACK: PaddleOCR failed ({type(exc).__name__}); using EasyOCR")

    easy = _get_easy_backend(["en", "hi"], gpu=False)
    try:
        raw_tokens = easy.read(processed_image)
        return _map_tokens_to_original(raw_tokens, transform), warnings
    except Exception as exc:
        raise RuntimeError(
            "No local OCR backend is available. Install paddleocr (with paddlepaddle) "
            "or easyocr with locally cached ['en', 'hi'] models."
        ) from exc
