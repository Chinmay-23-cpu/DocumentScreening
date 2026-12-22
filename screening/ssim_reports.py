"""Aggregate-only reports and a generated, fictional illustration."""

import csv
from collections import Counter
from datetime import date

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

from .ssim_analysis import localize, similarity_map
from .ssim_preprocessing import LAYOUTS, prepare, register, template

NAMES = {"pan": "PAN", "aadhaar_front": "Aadhaar front", "aadhaar_back": "Aadhaar back"}
BLUE = "#155b85"
TEAL = "#00776b"
ORANGE = "#bb5027"
INK = "#132e46"


def synthetic():
    """A fictional card with a high-texture fixed header and an edited body."""
    a = np.full((400, 640, 3), (234, 241, 243), np.uint8)
    cv2.rectangle(a, (0, 0), (639, 81), (73, 50, 19), -1)
    for x in range(32, 620, 34):
        cv2.circle(a, (x, 16), x % 8 + 3, (127, 214, 220), 2)
    cv2.putText(
        a,
        "SPECIMEN    01    TEST CARD",
        (24, 63),
        0,
        1.24,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    for i in range(4):
        cv2.line(a, (45, 135 + i * 49), (362, 135 + i * 49), (140, 137, 109), 6)
    rng = np.random.default_rng(40)
    a[120:270, 440:590] = cv2.resize(
        rng.integers(0, 2, (20, 20, 1), dtype=np.uint8) * 170,
        (150, 150),
        interpolation=0,
    )[:, :, None]
    cv2.putText(a, "SYNTHETIC   /   NO IDENTITY", (40, 365), 0, 1, (94, 86, 70), 2)
    b = a.copy()
    cv2.rectangle(b, (80, 176), (280, 260), (230, 237, 240), -1)
    cv2.putText(b, "EDIT", (100, 235), 0, 1.7, (45, 66, 162), 4)
    b = cv2.warpAffine(
        b,
        cv2.getRotationMatrix2D((320, 200), 2, 0.97),
        (640, 400),
        borderValue=(124, 124, 124),
    )
    return a, b


def example(path):
    a, b = synthetic()
    ref, card = [prepare(z, "pan") for z in (a, b)]
    aligned, valid, _ = register(card, template(ref, LAYOUTS["pan"][1]))
    sim = similarity_map(ref.image, aligned)
    valid = (
        cv2.erode(
            valid.astype(np.uint8),
            np.ones((11, 11), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    binary, _ = localize(sim, valid)
    binary = binary.astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 45]
    base = cv2.cvtColor(aligned.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    marked = cv2.drawContours(base.copy(), contours, -1, (46, 50, 232), 3)
    boxes = base.copy()
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(boxes, (x, y), (x + w, y + h), (46, 50, 232), 3)
    heat = cv2.applyColorMap(
        np.clip(255 * (1 - sim), 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO
    )
    tiles = [
        ("Original capture", b),
        ("Aligned", aligned),
        ("Reference", a),
        ("Grayscale", card.gray),
        ("Denoised", card.image),
        ("Edges", cv2.Canny(card.image.astype(np.uint8), 60, 150)),
        ("SSIM map", sim * 255),
        ("Difference heatmap", heat),
        ("Otsu mask", binary),
        ("Contours", marked),
        ("Bounding boxes", boxes),
        ("Reference & edit", np.hstack([ref.image, aligned])),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(12, 11), layout="constrained")
    for i, (ax, (label, img)) in enumerate(zip(axes.flat, tiles)):
        ax.imshow(
            img[:, :, ::-1] if img.ndim == 3 else img, cmap="gray", vmin=0, vmax=255
        )
        ax.set_title(f"{i + 1:02}   {label}", loc="left", color=INK, fontsize=13)
        ax.axis("off")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def graphs(directory, summary, obs):
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "font.size": 10,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#a6b6c2",
        }
    )
    for graph in [
        "score_distributions",
        "roc_curves",
        "precision_recall_curves",
        "confusion_matrices",
        "threshold_comparison",
        "paired_distributions",
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.35), layout="constrained")
        paired = graph.startswith("paired")
        for ax, s in zip(
            axes,
            [g for g in summary if g["mode"] == ("paired" if paired else "generic")],
        ):
            k = s["kind"]
            ax.set_title(NAMES[k], fontweight="bold", color=INK)
            m = s["validation"].get("p05")
            if graph.endswith("distributions"):
                for label, color in [("genuine", TEAL), ("tampered", ORANGE)]:
                    data = sorted(
                        float(o["score"])
                        for o in obs
                        if o["kind"] == k
                        and o["mode"] == s["mode"]
                        and o["label"] == label
                    )
                    if data:
                        ax.step(
                            data,
                            np.arange(1, len(data) + 1) / len(data),
                            where="post",
                            label=f"{label} ({len(data)})",
                            color=color,
                            lw=2,
                            marker=".",
                            ms=5,
                        )
                ax.set(
                    xlabel="Whole document SSIM" if paired else "Masked SSIM",
                    ylabel="Cumulative fraction",
                    ylim=(-0.03, 1.05),
                )
                if ax.lines:
                    ax.legend(frameon=False, loc="upper left", fontsize=8)
            elif not m:
                ax.text(
                    0.5,
                    0.5,
                    "Insufficient independent data",
                    ha="center",
                    transform=ax.transAxes,
                )
            elif graph == "roc_curves":
                ax.plot([0, 1], [0, 1], ls=":", color="gray")
                ax.plot(*s["roc"], color=BLUE, lw=2, label=f"AUC {s['auc']:.3f}")
                ax.legend(frameon=False, loc="lower right")
                ax.set(xlabel="Genuine flagged", ylabel="Tampered flagged")
            elif graph == "precision_recall_curves":
                ax.axhline(
                    s["tampered"]["n"] / (s["genuine"]["n"] + s["tampered"]["n"]),
                    ls=":",
                    color="gray",
                )
                ax.step(*s["pr"], color=TEAL, lw=2, where="post")
                ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.05))
            elif graph == "confusion_matrices":
                mat = np.asarray(m["confusion"])
                ax.imshow(mat / mat.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
                for (i, j), v in np.ndenumerate(mat):
                    ax.text(
                        j,
                        i,
                        str(v),
                        ha="center",
                        va="center",
                        fontsize=16,
                        color="white" if v > mat[i].sum() * 0.54 else INK,
                    )
                ax.set(
                    xticks=[0, 1],
                    xticklabels=["Pass", "Flag"],
                    yticks=[0, 1],
                    yticklabels=["Genuine", "Tampered"],
                )
            else:
                for i, (method, color) in enumerate(
                    [("p05", TEAL), ("youden", ORANGE)]
                ):
                    if method not in s["validation"]:
                        continue
                    vals = s["validation"][method]
                    ax.bar(
                        np.arange(3) + i * 0.32 - 0.16,
                        [vals[j] for j in ("far", "frr", "balanced_accuracy")],
                        0.31,
                        color=color,
                        label=method,
                    )
                ax.set(
                    xticks=[0, 1, 2],
                    xticklabels=["FAR", "FRR", "Balanced acc."],
                    ylim=(0, 1.08),
                )
                ax.legend(frameon=False, ncol=2, fontsize=8)
        fig.savefig(directory / (graph + ".png"), dpi=165)
        plt.close(fig)
    example(directory / "synthetic_workflow.png")


def fmt(v):
    return "-" if v is None else f"{v:.4f}"


class Report:
    def __init__(self, directory):
        self.directory = directory
        self.md = ["# ForgeCatch | SSIM calibration"]
        self.pdf = Canvas(
            str(directory / "calibration_report.pdf"), pagesize=(640, 850)
        )
        self.pdf.setTitle("ForgeCatch | SSIM calibration")
        self.num = 0

    def line(self, text, x, y, size=11, color=INK, font="Helvetica"):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.setFont(font, size)
        self.pdf.drawString(x, y, text)

    def page(self, title):
        if self.num:
            self.pdf.showPage()
        self.num += 1
        self.line(
            "FORGECATCH     /     STRUCTURAL SCREENING                                     EXPERIMENTAL",
            36,
            812,
            10,
            TEAL,
            "Helvetica-Bold",
        )
        self.line(title, 36, 767, 23, INK, "Helvetica-Bold")
        self.line(
            f"Calibration   /   {date.today().isoformat()}      +      Local analysis only",
            36,
            25,
            9,
            BLUE,
        )
        self.line(f"{self.num:02}", 583, 25, 10, TEAL)
        self.y = 731
        self.md.append("## " + title)

    def text(self, s):
        for line in simpleSplit(s, "Helvetica", 11, 565):
            self.line(line, 36, self.y)
            self.y -= 15
        self.y -= 10
        self.md.append(s)

    def heading(self, s):
        self.line(s, 36, self.y, 14, TEAL, "Helvetica-Bold")
        self.y -= 22
        self.md.append("### " + s)

    def table(self, headers, rows):
        widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
        scale = 564 / (sum(widths) + 2 * len(headers))
        for i, row in enumerate([headers] + rows):
            self.pdf.setFillColor(
                HexColor(INK if not i else "#e8f1f5" if i % 2 else "#f5f8fa")
            )
            self.pdf.rect(36, self.y - 6, 568, 21, fill=1, stroke=0)
            x = 42
            for j, val in enumerate(row):
                self.line(
                    str(val),
                    x,
                    self.y,
                    min(10, scale * 1.55),
                    "#ffffff" if not i else INK,
                    "Courier-Bold" if not i else "Courier",
                )
                x += (widths[j] + 2) * scale
            self.y -= 21
        self.y -= 9
        self.md.append(
            "\n".join(
                "| " + " | ".join(map(str, row)) + " |"
                for row in [headers, ["---"] * len(headers)] + rows
            )
        )

    def chart(self, name, h=158):
        self.y -= h
        self.pdf.drawImage(
            str(self.directory / (name + ".png")),
            36,
            self.y,
            568,
            h,
            preserveAspectRatio=True,
        )
        self.y -= 20
        self.md.append(f"![{name.replace('_', ' ')}]({name}.png)")

    def finish(self):
        self.pdf.save()
        (self.directory / "calibration_report.md").write_text(
            "\n\n".join(self.md) + "\n"
        )


def reports(directory, out, inv, summary):
    directory.mkdir(parents=True, exist_ok=True)
    with (out / "sample_scores.csv").open() as f:
        obs = list(csv.DictReader(f))
    graphs(directory, summary, obs)
    d = inv["summary"]
    rows = inv["samples"]
    gen = summary[::2]
    pairs = summary[1::2]
    report = Report(directory)
    page, text, head, table, chart = (
        report.page,
        report.text,
        report.heading,
        report.table,
        report.chart,
    )

    def name(s):
        return NAMES[s["kind"]]

    def metric(s, key):
        return fmt(s["validation"].get("p05", {}).get(key))

    page("Structural similarity cannot clear a document")
    text(
        "Keep automatic decisions disabled. Header features can stay intact when names, numbers, photographs or QR contents change. A high SSIM measures local resemblance and gives no probability of authenticity."
    )
    head("Generic reference results")
    table(
        ["Side", "G src", "T src", "G mean", "T mean", "AUC", "FAR", "FRR", "Bal acc"],
        [
            [
                name(s),
                s["genuine"]["sources"],
                s["tampered"]["sources"],
                fmt(s["genuine"].get("mean")),
                fmt(s["tampered"].get("mean")),
                fmt(s["auc"]),
                *[metric(s, k) for k in ("far", "frr", "balanced_accuracy")],
            ]
            for s in gen
        ],
    )
    text(
        "G and T count source identities within each class. The same sources occur in both classes. Means weight each eligible image once. AUC ranks lower scores as stronger evidence of tampering. Error rates use held-out predictions from the genuine fifth percentile rule."
    )
    chart("score_distributions")
    head("What the errors mean")
    text(
        "Tampered is positive. FAR is the fraction of tampered images passing the check. FRR is the fraction of genuine images flagged. Balanced accuracy averages sensitivity and specificity. A dash means the quantity cannot be estimated."
    )
    table(
        ["Side", "Images G/T", "Eligible area", "Overlap range", "EER"],
        [
            [
                name(s),
                f"{s['genuine']['n']}/{s['tampered']['n']}",
                fmt(s["area"]),
                " - ".join(map(fmt, (s["overlap"] or {}).get("interval", []))) or "-",
                fmt(s.get("eer")),
            ]
            for s in gen
        ],
    )
    text(
        "Area is the mean eligible fraction of the 640 x 400 frame. Overlap is the intersection of class score ranges. Equal error rate (EER) interpolates the ROC curve."
    )
    page("Dataset integrity and exclusions")
    text(
        f"{len(rows)} files, {d['manifest_rows']} manifest observations and {d['identities']} distinct reference identities. The manifest contains {d['labels'].get('genuine', 0)} genuine and {d['labels'].get('tampered', 0)} tampered observations. The imbalance makes ordinary accuracy misleading."
    )
    table(
        ["Side", "Observed layout", "Refs", "G", "T", "G used", "T used"],
        [
            [
                name(s),
                s["layout"],
                *[
                    sum(r["kind"] == s["kind"] and r["label"] == l for r in rows)
                    for l in ("reference", "genuine", "tampered")
                ],
                s["genuine"]["n"],
                s["tampered"]["n"],
            ]
            for s in gen
        ],
    )
    decoded = [r for r in rows if "format" in r]
    text(
        f"Decoded {len(decoded)} images. {sum(r['format'] == 'JPEG' for r in decoded)} JPEG and {sum(r['format'] == 'PNG' for r in decoded)} PNG. {sum(r['extension_mismatch'] for r in decoded)} extension mismatches were read by content. {d['unmatched_rows']} manifest rows lacked files. The private inventory gives dimensions and quality per ID."
    )
    if decoded:
        text(
            f"After EXIF correction, widths range from {min(r['width'] for r in decoded)} to {max(r['width'] for r in decoded)} pixels and heights from {min(r['height'] for r in decoded)} to {max(r['height'] for r in decoded)} pixels. PAN has one bilingual QR design. Both Aadhaar sides use Kannada and English. Orientation and margins varied within layouts."
        )
    head("Source relationships")
    text(
        "The CSV links image_path to reference_path. Document and label identify the folder and class. Reference_person groups captures across sides. Filename_person is a consistency check. Photo IDs, source photo IDs and source files describe captures. Source batch and free-text reason provide provenance only. Rotation hints are recorded separately from automatic orientation."
    )
    text(
        f"{d['duplicates']} decoded duplicates. Genuine copies of references count once against other identities only. {d['near_pairs']} additional pairs had mean absolute difference at most 4 gray levels on oriented 160 x 100 thumbnails. {d['near_cross_source']} records had cross-source near matches. Related variants stay together."
    )
    text(
        f"{d['conflicts']} identity conflicts were quarantined even when the linked original was visually closest. {d['rotation_hints']} rows included a half-turn hint. Individual names, paths and free text are omitted."
    )
    head("Exclusions from generic evaluation")
    for s in gen:
        text(name(s) + "  /  " + (", ".join(s["excluded"]) or "None"))
    counts = Counter(r["reason"] for r in inv["rejections"])
    text(
        "Rejected comparisons across both modes include "
        + (", ".join(f"{n} for {reason}" for reason, n in counts.items()) or "none")
        + ". A rejected comparison does not remove a sample if other independent templates remain. Quality failures require review."
    )
    quality_ids = sorted(
        {r["id"] for r in inv["rejections"] if r["reason"] == "quality"}
    )
    if quality_ids:
        text("Failed the capture quality check  /  " + ", ".join(quality_ids))
    page("Threshold experiments")
    head("Candidate cutoffs on all eligible observations")
    table(
        ["Side", "A / P05", "B / Youden", "C / FAR 5%", "Active"],
        [
            [
                name(s),
                *[fmt(s["candidates"][k]) for k in ("p05", "youden", "far05")],
                "None",
            ]
            for s in gen
        ],
    )
    text(
        "Flag scores strictly below the unrounded candidate. A estimates the genuine lower tail. B maximizes sensitivity plus specificity minus one. C requires enough independent altered sources for a one-sided 95% bound of 5% with zero passes. The deployed threshold is unset."
    )
    head("Held-out predictions by method")
    table(
        ["Side", "Rule", "FAR", "FRR", "Sens", "Spec", "Prec", "F1", "J", "Bal acc"],
        [
            [
                name(s),
                k,
                *[
                    fmt(m[j])
                    for j in (
                        "far",
                        "frr",
                        "sensitivity",
                        "specificity",
                        "precision",
                        "f1",
                        "youden_j",
                        "balanced_accuracy",
                    )
                ],
            ]
            for s in gen
            for k, m in s["validation"].items()
        ],
    )
    chart("threshold_comparison")
    text(
        "Sensitivity equals recall. Prefer A as a baseline for future experiments because it does not fit the mix of alterations. Neither rule establishes adequate separation. No candidate is recommended for automatic screening."
    )
    text(
        "For each outer fold, remove one source from training images and training templates. Recompute training medians without each training image's own source. Fit the rule there, then evaluate on the omitted identity using only other sources' templates. Full-data cutoffs above are descriptive."
    )
    if all({"p05", "youden"} <= s["validation"].keys() for s in gen):
        text(
            "Held-out balanced accuracy difference (A minus B) in percentage points  /  "
            + ", ".join(
                f"{name(s)} {100 * (s['validation']['p05']['balanced_accuracy'] - s['validation']['youden']['balanced_accuracy']):+.1f}"
                for s in gen
            )
        )
    page("Discrimination and held-out errors")
    for title, graph in [
        ("ROC   /   dotted line shows random ranking", "roc_curves"),
        (
            "Precision and recall   /   dotted line shows class prevalence",
            "precision_recall_curves",
        ),
        (
            "P05 confusion counts   /   shading is normalized by row",
            "confusion_matrices",
        ),
    ]:
        head(title)
        chart(graph)
    text(
        "Curves use one independent-template median per image. Confusion matrices use the threshold fitted separately in each source fold. Paired comparisons are excluded from these curves."
    )
    page("Distributions and paired comparison")
    head("Generic masked scores")

    def dist(items):
        table(
            [
                "Side",
                "Class",
                "N",
                "Mean",
                "SD",
                "Min",
                "P05",
                "Median",
                "P95",
                "Max",
                "IQR",
            ],
            [
                [
                    name(s),
                    l[0].upper(),
                    s[l]["n"],
                    *[
                        fmt(s[l].get(k))
                        for k in (
                            "mean",
                            "std",
                            "min",
                            "p05",
                            "median",
                            "p95",
                            "max",
                            "iqr",
                        )
                    ],
                ]
                for s in items
                for l in ("genuine", "tampered")
            ],
        )

    dist(gen)
    head("Same-source paired scores")
    dist(pairs)
    text(
        "Only the manifest-linked original is used for a paired comparison, subject to a unique nearest match and a mean pixel difference below 30 on normalized geometry. These are dataset associations, without external authentication. Identical genuine copies cannot serve as recaptures."
    )
    chart("paired_distributions")
    text(
        "Paired scores cover the valid full document, including personalized changes. Their scale and use differ from generic header scores. SD is population standard deviation. IQR is the 75th minus the 25th percentile."
    )
    page("Uncertainty and reproducibility")
    head("Exploratory 95% intervals for the P05 rule")
    table(
        ["Side", "AUC", "FAR", "FRR", "Balanced acc."],
        [
            [
                name(s),
                *[
                    " - ".join(
                        map(
                            fmt,
                            (s["validation"].get("p05", {}).get("ci95") or {}).get(
                                j, []
                            ),
                        )
                    )
                    or "-"
                    for j in ("auc", "far", "frr", "balanced_accuracy")
                ],
            ]
            for s in gen
        ],
    )
    text(
        "2,000 seeded cluster bootstrap draws resample entire identities and their fixed held-out predictions. These conditional intervals omit refitting uncertainty. Four or five clusters give coarse and sometimes degenerate ranges. A zero-width interval does not imply certainty."
    )
    head("Evidence still required")
    text(
        "Obtain independent genuine recaptures and verified alterations across devices, lighting, print versions and regions. Reserve new sources for validation after freezing the rule. Even with zero errors, at least 59 independent trials per class and layout are needed for a one-sided 95% upper error bound below 5% (1 - 0.05^(1/n)). For 1% the minimum is 299. Observed errors require more."
    )
    head("Measurement protocol")
    text(
        "The local PAN-AADHAAR-Detection paper informed grayscale comparison, threshold localization and contour inspection. The printed cutoffs were not adopted. Layout masks were chosen after inspecting these references, so the evaluation remains exploratory even with source isolation."
    )
    text(
        "Bounded decoding and EXIF correction precede quadrilateral rectification or proportional padding, orientation, contrast adjustment and gentle Gaussian smoothing. SIFT landmarks and a RANSAC similarity transform align the header. Low texture, implausible transforms or low coverage trigger abstention."
    )
    text(
        "The generic template retains only fixed header elements. Each 11 x 11 Gaussian window must fit fully inside one valid region. The raw generic diagnostic includes neutral padding and is unsuitable for decisions. OCR, QR and portrait checks remain separate. Clipped whites can indicate glare or white paper."
    )
    err = max((a["max_abs_error"] for a in inv["agreement"]), default=None)
    text(
        "SSIM uses float64, sigma 1.5, range 255 and population covariance. The OpenCV map was checked against scikit-image on the first available example per side. Maximum absolute discrepancy "
        + (f"{err:.2e}" if err is not None else "unavailable")
        + ". Otsu separates local differences only."
    )
    page("Synthetic workflow   /   paired mode")
    text(
        "A fictional specimen shows how a body edit appears in paired mode. The generic header check would intentionally exclude the body. No dataset image appears in this report."
    )
    chart("synthetic_workflow", 526)
    text(
        "The heatmap and contours localize relative differences, including some resampling noise. A box is a prompt for inspection. It does not establish intent or authenticity."
    )
    report.finish()
