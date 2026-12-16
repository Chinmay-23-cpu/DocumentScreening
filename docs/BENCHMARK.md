# CPU benchmark and evidence limits

On a 13th Gen Intel Core i5-13420H running Windows 11 and Python 3.14.8, **warm upload-to-result p95 was 586.3 ms**. The 15 measured requests met the five-second target. Median latency was 476.5 ms. Cold application import, migration, login and the first live OCR probe took 1,887.5 ms, measured after interpreter startup.

The run used local English Tesseract WASM, a resident worker, single-threaded OpenCV, encrypted SQLite snapshots and the locked packages. Each timed request uploaded one image to a fresh case. Five samples ran three times each. Timing starts before multipart submission and ends after the response arrives through the in-process FastAPI test transport. Browser rendering and TCP transit are outside this measurement. Images were 1200 × 820 pixels, with a 1200 × 615 crop. [Raw measurements and configurations](../evaluation/results.json)

## Extraction

The generator separates the Harbor demo collection from the Estuary evaluation variant with a different fictional identity. All derivatives of each source stay in its own split. The variants share a layout family, typography and alignment scheme. The evaluation comprises 22 images, including one unsupported type. The test set contains one identity and cannot establish performance on unfamiliar people, real documents or unrelated layouts.

| Printed profile | Images | Correct classifications | Correct / expected fields | Normalized field accuracy | Extracted coverage | Coverage at score ≥75 |
|---|---:|---:|---:|---:|---:|---:|
| Passport | 12 | 11 | 72 / 84 | 85.7% | 91.7% | 86.9% |
| Visa | 3 | 3 | 27 / 27 | 100% | 100% | 100% |
| Aadhaar | 6 | 6 | 36 / 36 | 100% | 100% | 100% |
| Unsupported | 1 | 1 | 2 / 2 printed labels | 100% | 100% | 100% |

Accuracy credits exact equality after Unicode NFKC, case folding and whitespace normalization. Missing values count against accuracy. Coverage measures field presence. A returned value can have weak OCR confidence. The unsupported sample can expose legible labels while retaining an Unknown profile.

Eight results needed review. Blur and glare accounted for all 12 incorrect or missing printed values. Other inconclusive examples included a cropped passport, an unreadable MRZ, an ambiguous name discrepancy, unreadable QR evidence on two held-out variants and an unsupported profile. The held-out QR mismatch sample did not yield a confirmed mismatch. The demo-library mismatch sample did. [Per-image outcomes and errors](../evaluation/results.json)

## Visual evidence

| Signal | True detections / positives | Precision | Recall | False positives / assessed controls | Mean localization IoU |
|---|---:|---:|---:|---:|---:|
| Portrait inset edge | 1 / 1 | 1.00 | 1.00 | 0 / 5 | 0.7851 |
| Text-row appearance and alignment | 1 / 1 | 1.00 | 1.00 | 0 / 5 | 0.9235 |
| Duplicate fictional stamp | 1 / 1 | 1.00 | 1.00 | 0 / 5 | 1.0000 |

Each family had eight eligible clean or benign control images. All three detectors abstained on the blur, glare and crop controls. False-positive rate was 0% on the five assessed controls per family. Precision includes false detections across the evaluated images. IoU compares each predicted rectangle with the labelled rectangular edit region. The masks and labels remain outside the runtime image. One labelled positive per family supports a regression check only.

| Held-out processing stage | p50 | p95 |
|---|---:|---:|
| Decode, align and assess capture | 43.2 ms | 58.5 ms |
| OCR and MRZ reading | 277.8 ms | 383.2 ms |
| Visual checks, QR and preview redaction | 26.4 ms | 35.2 ms |
| Total image analysis | 342.9 ms | 459.4 ms |

A compact U-Net experiment needs more independent, labelled edit sources for training, validation and comparison. The shipped implementation uses Tesseract, fictional-font MRZ glyph matching and bounded OpenCV measurements. YOLO layout detection, Siamese stamp embeddings, PaddleOCR, PostgreSQL, PDF ingestion and direct scanner integration remain extensions. No external document dataset was imported. External training data would require licensing and data-use review.
