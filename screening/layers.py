"""Views of the PDF's PAN comparison workflow for registered synthetic samples."""
from functools import lru_cache
from typing import Literal

import cv2
import numpy as np

from . import imaging, samples

Layer = Literal["reference", "aligned", "grayscale", "difference", "threshold",
                "edges", "contours", "boxes", "reference-boxes"]


def similarity_map(left, right):
    """Population SSIM for grayscale pixels in [0,255], including negative scores."""
    x, y = left.astype(np.float64), right.astype(np.float64)

    def smooth(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    mx, my = smooth(x), smooth(y)
    vx = np.maximum(smooth(x*x) - mx*mx, 0)
    vy = np.maximum(smooth(y*y) - my*my, 0)
    covariance = smooth(x*y) - mx*my
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    similarity = ((2*mx*my+c1)*(2*covariance+c2)
                  / ((mx*mx+my*my+c1)*(vx+vy+c2)))
    return similarity


def mean_ssim(left, right):
    return float(similarity_map(left, right)[5:-5, 5:-5].mean())


def similarity_image(left, right):
    """Display only. Never recover a score from a rendered layer."""
    return np.rint(255*np.clip(similarity_map(left, right), 0, 1)).astype(np.uint8)


def aligned_sample(sample_id, kind):
    image = samples.decode(samples.sample_bytes(sample_id))
    _, inverse, aligned = imaging.align(np.asarray(image))
    if not aligned:
        raise ValueError("The sample could not be aligned.")
    safe = imaging.redacted_image(image, inverse, kind)
    return cv2.warpPerspective(np.asarray(safe), inverse, imaging.CANON,
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


@lru_cache(maxsize=24)
def render(sample_id: str, layer: Layer):
    # Use the admitted sample's family, including after a reviewer's type override.
    kind = next(row["type"] for row in samples.catalog() if row["id"] == sample_id)
    if kind not in {"Passport", "Visa"}:
        raise ValueError("No comparison reference for this layout.")
    subject = aligned_sample(sample_id, kind)
    gray = cv2.cvtColor(subject, cv2.COLOR_RGB2GRAY)
    if layer == "aligned":
        image = subject
    elif layer == "grayscale":
        image = gray
    elif layer == "edges":
        image = cv2.Canny(gray, 60, 150)
    else:
        reference = aligned_sample(kind.lower()+"-clean", kind)
        image = reference
        if layer != "reference":
            image = similarity_image(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY), gray)
            if layer != "difference":
                _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
                if layer != "threshold":
                    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    image = reference if layer == "reference-boxes" else subject
                    if layer == "contours":
                        cv2.drawContours(image, contours, -1, (213, 57, 47), 2)
                    else:
                        for contour in contours:
                            x, y, w, h = cv2.boundingRect(contour)
                            cv2.rectangle(image, (x,y), (x+w-1,y+h-1), (213,57,47), 2)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".png", image)[1].tobytes()
