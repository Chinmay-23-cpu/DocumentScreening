"""Local installation checks. Never open a user's document during startup."""

import json
import subprocess
import sys
from pathlib import Path
from .transport import ROOT, PYTHON


def components():
    home = Path.home()
    model = home / ".paddlex/official_models"
    face = home / ".insightface/models/buffalo_l"
    profiles = ROOT / ".local/ssim"
    installed = {}
    if PYTHON.is_file():
        try:
            probe = subprocess.run(
                [
                    str(PYTHON),
                    "-c",
                    "import importlib.util as u,json;print(json.dumps({p:u.find_spec(p) is not None for p in ['paddleocr','paddle','easyocr','zxingcpp','onnxruntime','insightface','ecdsa','torch','net']}))",
                ],
                capture_output=True,
                timeout=6,
                check=True,
            )
            installed = json.loads(probe.stdout)
        except (ValueError, subprocess.SubprocessError, OSError):
            pass
    try:
        index = json.loads((profiles / "reference_index.json").read_text())
        configs = json.loads((profiles / "thresholds.json").read_text())
        layouts = {
            r["kind"]
            for r in index
            if (profiles / "references" / (r["id"] + ".npy")).is_file()
        }
        active = [
            r["kind"] for r in configs if r["enabled"] and r["status"] == "validated"
        ]
    except (OSError, ValueError, KeyError, TypeError):
        layouts = set()
        active = []
    adaface_enabled = False
    try:
        face_cfg = json.loads((ROOT / "ocr_module/config.json").read_text())
        adaface_enabled = bool(
            (face_cfg.get("models") or {}).get("adaface", {}).get("enabled")
        )
    except (OSError, ValueError, TypeError):
        pass
    models_dir = ROOT / "ocr_module/models"
    has_adaface_onnx = (models_dir / "adaface_ir101.onnx").is_file()
    has_adaface_ckpt = (models_dir / "adaface_ir101_webface12m.ckpt").is_file()
    if has_adaface_onnx and installed.get("onnxruntime"):
        adaface_backend = "onnx"
    elif has_adaface_ckpt and installed.get("torch") and installed.get("net"):
        adaface_backend = "pytorch"
    elif has_adaface_ckpt:
        adaface_backend = "ckpt_missing_runtime"
    else:
        adaface_backend = "missing"
    from .reference_enrollment import list_entries as list_enrolled

    try:
        enrolled_count = len(list_enrolled())
    except (OSError, ValueError, TypeError):
        enrolled_count = 0
    return dict(
        ocr_environment=bool(installed),
        paddle=bool(
            installed.get("paddleocr")
            and installed.get("paddle")
            and all(
                (model / n / "inference.pdiparams").is_file()
                for n in ("PP-OCRv3_mobile_det", "en_PP-OCRv5_mobile_rec")
            )
        ),
        easyocr=bool(
            installed.get("easyocr")
            and all(
                (home / ".EasyOCR/model" / n).is_file()
                for n in ("craft_mlt_25k.pth", "devanagari.pth")
            )
        ),
        zxing=bool(installed.get("zxingcpp")),
        opanqr=bool(
            installed.get("ecdsa") and (ROOT / "third_party/OPANqr/main.py").is_file()
        ),
        arcface=bool(
            installed.get("insightface")
            and installed.get("onnxruntime")
            and (face / "det_10g.onnx").is_file()
            and any((face / n).is_file() for n in ("glintr100.onnx", "w600k_r50.onnx"))
        ),
        adaface_enabled=adaface_enabled,
        adaface=adaface_backend in ("onnx", "pytorch"),
        adaface_backend=adaface_backend,
        reference_store_count=enrolled_count,
        vgg16_advisory="deferred",
        ssim_layouts=sorted(layouts),
        enabled_ssim_thresholds=active,
    )


def stale():
    dist = ROOT / "dist/index.html"
    if not dist.is_file():
        return True
    stamp = dist.stat().st_mtime
    paths = [
        ROOT / n
        for n in (
            "index.html",
            "tsconfig.json",
            "package.json",
            "package-lock.json",
            "vite.config.js",
        )
    ]
    return any(
        p.is_file() and p.stat().st_mtime > stamp
        for p in [*paths, *(ROOT / "ui").rglob("*"), *(ROOT / "public").rglob("*")]
    )


if __name__ == "__main__":
    if "--stale" in sys.argv:
        sys.exit(0 if stale() else 1)
    print("Local component inventory", json.dumps(components()))
