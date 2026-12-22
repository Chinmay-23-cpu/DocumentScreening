"""Run offline calibration with the main venv and requirements-ssim.txt."""

import argparse
import os
from pathlib import Path

from screening.ssim_calibration import run_comparisons
from screening.ssim_reports import reports
from screening.ssim_statistics import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [
        ("dataset", "ssim_dataset"),
        ("output", ".local/ssim"),
        ("reports", "output/ssim"),
    ]:
        parser.add_argument("--" + name, type=Path, default=Path(default))
    args = parser.parse_args()
    root, out, directory = [
        p.resolve() for p in (args.dataset, args.output, args.reports)
    ]
    if any(p.is_relative_to(root) for p in (out, directory)) or out == directory:
        parser.error("Use separate output and report directories outside the dataset.")
    os.umask(0o077)
    inv, scores, index = run_comparisons(root, out)
    summary = summarize(out, inv, scores, index)
    reports(directory, out, inv, summary)
    for s in summary:
        print(
            s["kind"],
            s["mode"],
            "genuine",
            s["genuine"]["n"],
            "tampered",
            s["tampered"]["n"],
            "auc",
            s["auc"],
        )
    print("Experimental only. No thresholds enabled.")


if __name__ == "__main__":
    main()
