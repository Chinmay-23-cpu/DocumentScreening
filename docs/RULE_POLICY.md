# Screening rules and triage policy v1.0

The workstation screens evidence from marked synthetic images. A human records the disposition. The score measures the priority assigned by this demonstration policy. A score cannot establish the identity or legal status of a person or the authenticity of a document. Aadhaar is optional supporting evidence. Sex, nationality and birth information are used only for consistency checks.

## Machine-readable profiles

| Profile | Supported layout and evidence |
|---|---|
| TD3 passport | Two 44-character lines. Check digits cover the document number, birth date, expiry and optional data. The composite calculation covers positions 1–10, 14–20 and 22–43 on the second line, counting from one. An entirely unused optional field accepts either 0 or a filler for its check digit. |
| MRV-A and MRV-B | Two lines of 44 or 36 characters respectively. Three check digits cover the number, birth date and validity end. The visa MRZ number may describe a passport or visa. Only a visibly labelled passport link participates in a cross-document number comparison. |
| Visual-only visa | A legible printed profile explicitly identifies a supported visual-only layout. Missing MRZ evidence in this profile is inapplicable. A missing or malformed expected MRZ yields uncertain coverage. |

The check digit uses repeating weights 7, 3 and 1, alphabetic values starting at 10, and zero for a filler. The sum modulo 10 produces the check digit. The parser preserves the characters supplied by the reader. Extended document numbers, other form factors and unfamiliar field structures require manual review. A nonstandard code such as the fictional issuing code XZZ carries no issuer or nationality verification. The parser leaves the century unresolved until a compatible printed four-digit year is available. Partial birth dates and OCR-confusable characters remain uncertain. See [ICAO Doc 9303 Part 3, §§4.8–4.9](https://www.icao.int/publications/Documents/9303_p3_cons_en.pdf), [Part 4, §4.2.2.2](https://www.icao.int/sites/default/files/publications/DocSeries/9303_p4_cons_en.pdf) and [Part 7, §§4.2.2.2 and 7.2.2.2](https://www.icao.int/sites/default/files/publications/DocSeries/9303_p7_cons_en.pdf).

The visible-zone comparisons cover the name, full printed dates, printed sex and nationality when available, and the passport document number. Name normalization uses Unicode NFKC, case folding and punctuation/whitespace tokenization. It preserves both diacritics and token multiplicity. Reordered tokens, spelling similarity of at least 0.84 under Python's SequenceMatcher, and other differences receive distinct review explanations. The code does not infer transliterations. A name difference alone adds no points.

The rules compare visible dates as ISO calendar dates. Impossible dates need review. A future birth date or reversed printed visa validity interval raises a document finding. A birth year alone can contradict a known year but cannot establish equal full dates. The separately printed stay duration is reported as printed. Setting `VISA_CHRONOLOGY_CUE=1` enables a zero-point chronology cue when an explicitly linked visa has a later printed validity end than the passport expiry.

## Score calculation

| Evidence group | Weights and limits |
|---|---|
| Document, cap 40 | Confirmed invalid MRZ checksum 40, clear printed/MRZ value conflict 30, impossible date order 20, failed signed demo QR check 18. |
| Visual, cap 25 | A supported portrait, text or duplicate-stamp signal contributes 15 per family. Alignment and capture failures withhold the comparison. |
| Cross-document, cap 20 | Contradictory birth dates, confirmed birth years, or explicit linked-passport numbers contribute 20. Similar names and differences of precision require review without adding points. |
| Simulated records, cap 15 | Confirmed fictional watchlist or lost/stolen hit contributes 15. Missing records, name-only similarities and incomplete keys add zero. |

Sum the capped contributions for the baseline. Within a group the largest observation for each correlation key counts once. Correlated TD3 digit failures share one key. A confirmed invalid applicable check digit or an exact confirmed simulated hit imposes a minimum of 60. The stored override lists the triggering reason. Score bands are Low at 0–29, Medium at 30–59 and High at 60–100. These cutoffs are chosen for demonstrating prioritization. They have no population calibration.

For each case, attach conflicts to the compared document IDs. Compute each candidate document baseline plus distinct case conflicts. Exclude duplicate evidence for a conflicting printed field already flagged against its MRZ on that document. Take the maximum resulting priority, preserving all applicable override reasons. Distinct document scores never add together.

Coverage is the fraction of applicable required checks with a pass or fail, rounded to the nearest percent. Unavailable or uncertain required evidence yields **Needs review**. The case uses the lowest document or applicable comparison coverage. A below-30 baseline with insufficient required evidence is **Unassessed**. An empty case has zero coverage. Higher bands remain visible alongside the separate coverage status.

## Record sources, thresholds and evidence limits

The independent local JSON seeds contain fictional records only. The simulated watchlist requires the printed name and passport number to match the same row for a confirmed demo hit. A similar name or the same number alone is a possible match. The simulated lost/stolen register uses the exact explicitly identified passport number. Both lookups require legible printed fields or reviewer confirmation. Every record result identifies its source as **Simulated**. `SCREENING_RECORDS=off` exercises the unavailable-source path.

The rules use a minimum reading score of 75/100 and reject automated comparison on poor captures. OCR scores are engine outputs. A confirmed reviewer value takes precedence for the permitted field while its OCR evidence remains visible. The MRZ reader must provide sufficient reading confidence plus independent agreement to promote a checksum failure. Unconfirmed invalid digits trigger review. The English/Latin fictional-layout reader and these thresholds require evaluation on each supported image collection.

The optional Aadhaar checksum operates transiently on a full synthetic number when supplied. An already masked number cannot support that check. The QR provider checks a project-owned Ed25519 demo key, and the application reports UIDAI signature verification as unavailable. A passing checksum or demonstration signature establishes no real-world identity. The generated examples, tests and local seeded sources have no access to government systems.

## Reproducing the rule checks

From the repository root in PowerShell, run `.\.venv\Scripts\python.exe -m pytest tests/test_rules.py -q`. The parser fixtures include ICAO control values with independently published digits. The suite also covers contradictory evidence, digit confirmation, printed-date precision, simulated lookups, revision-aware values, group caps, cross-case separation and coverage. See [rule implementation](../screening/rules.py) and [parser and scoring tests](../tests/test_rules.py).
