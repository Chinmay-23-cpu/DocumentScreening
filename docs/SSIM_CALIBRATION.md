# Local SSIM calibration

Use the main application environment. Calibration reads only the local manifest and images. The OCR environment has separate dependencies.

```sh
.venv/bin/python -m pip install -r requirements-ssim.txt
.venv/bin/python -m scripts.calibrate_ssim --dataset ssim_dataset --output .local/ssim --reports output/ssim
.venv/bin/python -m pytest -q tests/test_ssim.py
```

Keep source images, references, scores, masks and reports in the ignored locations. The command regenerates outputs. Archive a run privately before changing its dataset or settings. The runtime reads the profile index and settings in `.local/ssim`. The calibrator always writes disabled thresholds.

## Input and layout scope

The root contains one CSV. See `FIELDS` in `screening/ssim_calibration.py` for the schema. Each evaluation row links a genuine or altered capture to its reference by a dataset-relative path. The reference identity must consistently identify the same source. A new capture ID alone does not establish a new identity. Identity conflicts, inconsistent labels and ambiguous links require manual inspection. The near-duplicate heuristic is sensitive to orientation and image content.

The three supported profiles use manually inspected header rectangles in `LAYOUTS` in `screening/ssim_preprocessing.py`. Inspect new designs locally before adding references. Confirm landmark correspondence and check that each retained region is static. Use a separate layout ID and calibration run for a new design. Version the preprocessing and regenerate references after changing geometry or masks.

## Output interpretation

- `dataset_inventory.json` contains anonymous IDs, links, format and quality checks, duplicate pairs, comparison rejections and SSIM agreement checks.
- `scores.csv` has one row per successful comparison. `regional_scores.csv` breaks it down by region. The generic raw mean includes neutral areas. Use the masked score for structural evaluation. Paired scores cover the full valid document and rely on the CSV association.
- `sample_scores.csv` contains one median per image and mode. Group counts measure source diversity. Each image contributes once within its mode. Multiple alterations of a single original are dependent observations.
- `calibration_summary.json` includes distributions, ROC and precision-recall coordinates, folds and conditional bootstrap intervals. Confusion matrices have genuine and tampered rows, with pass and flag columns.
- `thresholds.json` lists full-sample experimental candidates and separate held-out metrics for each rule. Flag when SSIM is strictly below the cutoff. Use full precision for comparisons. Otsu cutoffs segment local differences only.

A rejected registration requires review. White clipping is a glare proxy and can also occur on white paper. Header similarity cannot verify personalized fields. Keep OCR, portrait and QR evidence separate. Collect new independent original documents, repeated genuine captures and verified alterations before evaluating any proposed decision rule on untouched identities.
