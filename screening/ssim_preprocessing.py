"""Local card geometry and quality checks shared by offline and live screening."""

import hashlib
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps

VERSION = "card-1"
SIZE = (640, 400)
# Conservative interior of the common printed header. Coordinates are exclusive at right/bottom.
LAYOUTS = {
    "pan": (
        "bilingual-qr",
        {
            "department": (16, 8, 284, 80),
            "emblem": (303, 8, 377, 80),
            "government": (389, 8, 629, 80),
        },
    ),
    "aadhaar_front": (
        "kn-en-front",
        {"emblem": (60, 3, 128, 70), "government": (170, 3, 565, 70)},
    ),
    "aadhaar_back": (
        "kn-en-back",
        {
            "emblem": (15, 3, 80, 68),
            "authority": (116, 3, 514, 68),
            "logo": (527, 3, 630, 68),
        },
    ),
}


@dataclass(frozen=True)
class Config:
    max_pixels: int = 20_000_000
    max_side: int = 8192
    min_sharpness: float = 35
    min_inliers: int = 7
    min_span: float = 110
    min_coverage: float = 0.78
    noise_sigma: float = 0.65
    contrast_limit: float = 2.5


DEFAULT = Config()


ALLOWED_FORMATS = (
    "PNG",
    "JPEG",
    "WEBP",
    "BMP",
    "GIF",
    "AVIF",
    "JPEG2000",
    "PPM",
    "QOI",
    "TGA",
    "ICO",
)
FORMAT_META = {
    "PNG": (".png", "image/png"),
    "JPEG": (".jpg", "image/jpeg"),
    "WEBP": (".webp", "image/webp"),
    "BMP": (".bmp", "image/bmp"),
    "GIF": (".gif", "image/gif"),
    "AVIF": (".avif", "image/avif"),
    "JPEG2000": (".jp2", "image/jp2"),
    "PPM": (".ppm", "image/x-portable-pixmap"),
    "QOI": (".qoi", "image/qoi"),
    "TGA": (".tga", "image/x-tga"),
    "ICO": (".ico", "image/x-icon"),
}
ALLOWED_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".jfif",
        ".webp",
        ".bmp",
        ".gif",
        ".avif",
        ".jp2",
        ".j2k",
        ".jpx",
        ".ppm",
        ".pgm",
        ".pbm",
        ".pnm",
        ".qoi",
        ".tga",
        ".ico",
    }
)


def decode(raw, cfg=DEFAULT):
    if len(raw) > 10 * 1024**2:
        raise ValueError("oversized")
    try:
        with Image.open(BytesIO(raw), formats=ALLOWED_FORMATS) as im:
            if (
                max(im.size) > cfg.max_side
                or im.width * im.height > cfg.max_pixels
                or getattr(im, "n_frames", 1) != 1
            ):
                raise ValueError("dimensions")
            fmt = im.format
            if fmt not in FORMAT_META:
                raise ValueError("unsupported format")
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or (
                im.mode == "P" and "transparency" in im.info
            ):
                rgba = im.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                canvas.paste(rgba, mask=rgba.getchannel("A"))
                im = canvas
            else:
                im = im.convert("RGB")
            return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR), fmt
    except (OSError, Image.DecompressionBombError, SyntaxError, ValueError) as exc:
        raise ValueError("Invalid or oversized image") from exc


def digest(a):
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def mask_for(boxes):
    mask = np.zeros(SIZE[::-1], np.uint8)
    for x, y, x2, y2 in boxes.values():
        mask[y:y2, x:x2] = 1
    return mask


def rectify(gray, matrices=None):
    """Rectify a confidently detected outer quadrilateral, otherwise retain the frame."""
    h, w = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 25, 75)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < 0.46 * w * h:
            break
        q = cv2.approxPolyDP(c, 0.025 * cv2.arcLength(c, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        pts = q[:, 0].astype(np.float32)
        s = pts.sum(1)
        d = pts[:, 0] - pts[:, 1]
        pts = pts[[s.argmin(), d.argmax(), s.argmax(), d.argmin()]]
        a, b, c, d = np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)
        if min(a, b, c, d) == 0 or not 1.34 < (b + d) / (a + c) < 1.9:
            continue
        dst = np.float32([[0, 0], [639, 0], [639, 399], [0, 399]])
        transform = cv2.getPerspectiveTransform(pts, dst)
        if matrices is not None:
            matrices.append(transform)
        return cv2.warpPerspective(gray, transform, SIZE), True
    return gray, False


@dataclass
class Card:
    gray: np.ndarray
    image: np.ndarray
    valid: np.ndarray
    quality: dict
    points: np.ndarray
    descriptors: np.ndarray | None
    transform: np.ndarray | None = None


def features(gray, mask):
    keys, desc = cv2.SIFT_create(contrastThreshold=0.018).detectAndCompute(gray, mask)
    return np.float32([k.pt for k in keys]), desc


def prepare(bgr, kind, cfg=DEFAULT):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rotation = 0
    matrices = []

    def resize_matrix(sx, sy, x=0, y=0):
        matrices.append(
            np.array([[sx, 0, x + (sx - 1) / 2], [0, sy, y + (sy - 1) / 2], [0, 0, 1]])
        )

    if g.shape[0] > g.shape[1]:
        g = cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE)
        matrices.append(np.array([[0, -1, g.shape[1] - 1], [1, 0, 0], [0, 0, 1]]))
        rotation = 90
    if g.shape[1] > 1280:
        before = g.shape
        g = cv2.resize(
            g,
            (1280, round(1280 * g.shape[0] / g.shape[1]) or 1),
            interpolation=cv2.INTER_AREA,
        )
        resize_matrix(1280 / before[1], g.shape[0] / before[0])
    g, boundary = rectify(g, matrices)
    h, w = g.shape
    scale = min(640 / w, 400 / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (640 - nw) // 2, (400 - nh) // 2
    resize_matrix(nw / w, nh / h, x, y)
    gray = np.full(SIZE[::-1], 127, np.uint8)
    valid = np.zeros_like(gray)
    gray[y : y + nh, x : x + nw] = cv2.resize(
        g, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    valid[y : y + nh, x : x + nw] = 1

    # Use texture position only for coarse orientation, never QR contents for scoring.
    def orientation(a):
        if kind == "aadhaar_back":
            return a[10:60, 115:438].mean()
        if kind == "aadhaar_front":
            return a[90:230, 55:162].mean() - a[145:280, 475:580].mean()
        return a[125:255, 460:580].mean() - a[145:275, 60:180].mean()

    edges = cv2.Canny(gray, 45, 120)
    if orientation(edges[::-1, ::-1]) > orientation(edges):
        gray, valid = [cv2.flip(a, -1) for a in (gray, valid)]
        matrices.append(np.array([[-1, 0, 639], [0, -1, 399], [0, 0, 1]]))
        rotation += 180
    header = gray[7:70, 15:625]
    sharp = float(cv2.Laplacian(header, cv2.CV_64F).var())
    # Large clipped patches are only a warning on designs with white paper.
    glare = float((header >= 253).mean())
    lo, hi = np.percentile(header, [5, 95])
    gain = np.clip(185 / max(1, hi - lo), 0.75, cfg.contrast_limit)
    normalized = np.clip((gray.astype(float) - (lo + hi) / 2) * gain + 128, 0, 255)
    image = cv2.GaussianBlur(normalized, (3, 3), cfg.noise_sigma)
    quality = {
        "rotation": rotation,
        "boundary": boundary,
        "sharpness": sharp,
        "clipped_fraction": glare,
        "possible_glare": glare > 0.8,
        "blur": sharp < cfg.min_sharpness,
        "crop": nh < 330 or nw < 540,
        "low_contrast": bool(hi - lo < 15),
    }
    # Search beyond the header to tolerate skew and capture margins.
    search = np.zeros_like(valid)
    search[:116] = valid[:116]
    transform = np.eye(3)
    for matrix in matrices:
        transform = matrix @ transform
    return Card(
        gray,
        image,
        valid,
        quality,
        *features(image.astype(np.uint8), search),
        transform,
    )


@dataclass
class Template:
    image: np.ndarray
    boxes: dict
    points: np.ndarray
    descriptors: np.ndarray | None


def template(card, boxes):
    mask = mask_for(boxes) & card.valid
    # Never serialize keypoints, descriptors or pixels from outside approved regions.
    safe = np.where(mask, card.image, 128.0)
    return Template(safe, boxes, *features(safe.astype(np.uint8), mask))


def register(card, ref, cfg=DEFAULT, *, with_transform=False):
    if any(card.quality[k] for k in ("blur", "crop", "low_contrast")):
        raise ValueError("quality")
    if ref.descriptors is None or card.descriptors is None or len(card.descriptors) < 2:
        raise ValueError("no landmarks")
    matches = cv2.BFMatcher().knnMatch(ref.descriptors, card.descriptors, k=2)
    good = [m for m, n in matches if m.distance < 0.78 * n.distance]
    if len(good) < cfg.min_inliers:
        raise ValueError("few matches")
    src = np.float32([card.points[m.trainIdx] for m in good])
    dst = np.float32([ref.points[m.queryIdx] for m in good])
    transform, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3
    )
    if transform is None:
        raise ValueError("registration")
    keep = inliers.ravel().astype(bool)
    span = float(np.ptp(dst[keep, 0]))
    scale = np.linalg.norm(transform[0, :2])
    residual = np.linalg.norm(
        src[keep] @ transform[:, :2].T + transform[:, 2] - dst[keep], axis=1
    )
    if (
        keep.sum() < cfg.min_inliers
        or span < cfg.min_span
        or keep.mean() < 0.3
        or not 0.74 < scale < 1.34
        or transform[0, 0] < 0.7
        or abs(transform[1, 0]) > 0.32
        or np.median(residual) > 2
    ):
        raise ValueError("unreliable registration")
    aligned = cv2.warpAffine(card.image, transform, SIZE, borderValue=128)
    valid = cv2.warpAffine(card.valid.astype(float), transform, SIZE) >= 0.999
    confidence = float(
        keep.mean() * min(1, span / 320) * np.exp(-np.median(residual) / 3)
    )
    if with_transform:
        return (
            aligned,
            valid,
            confidence,
            np.vstack([transform, [0, 0, 1]]) @ card.transform,
        )
    return aligned, valid, confidence
