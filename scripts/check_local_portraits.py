"""Measure separability on enrolled Aadhaar pairs, never persist face images or embeddings."""
import contextlib
import json
import sys
import cv2
import numpy as np

from ocr_module.calibrate_faces import recommend_thresholds
from ocr_module.face_compare import compare_faces
from ocr_module.qr_aadhaar import detect_and_decode_qr, extract_secure_qr_photo
from screening.reference_matcher import library


def measure():
    genuine, swapped = [], []
    for back in library("aadhaar_back"):
        qr = extract_secure_qr_photo(detect_and_decode_qr(back.image) or "")
        if qr is None:
            continue
        for front in library("aadhaar_front"):
            result = compare_faces(front.image,qr)
            if result.get("combined") is not None and "ALIGNMENT_FALLBACK" not in result["quality_flags"]:
                (genuine if front.group==back.group else swapped).append(result["combined"])
    summary=dict(genuine=len(genuine),swapped=len(swapped),automatic_decisions=False)
    if genuine and swapped:
        low,high,eer=recommend_thresholds(np.array(genuine),np.array(swapped))
        summary.update(low=low, high=high, apparent_eer=eer, min_genuine=min(genuine),max_swapped=max(swapped))
    return summary


if __name__=="__main__":
    cv2.setNumThreads(2)
    with contextlib.redirect_stdout(sys.stderr):
        summary=measure()
    print(json.dumps(summary))
