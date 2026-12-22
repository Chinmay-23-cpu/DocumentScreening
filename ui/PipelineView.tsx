import {
  TamperOverlay,
  boxesOverlap,
  edits,
  originalForChange,
  originalPrefix,
  truncateLabel,
  type CardMark,
  type CardMarkDetail,
  type Edit,
} from "./TamperOverlay";
import { PhotoComparison } from "./PhotoComparison";
import { DocumentComparison } from "./DocumentComparison";
import { useEffect, useMemo, useState, useRef, type ReactNode } from "react";
import {
  api,
  type Job,
  type Reading,
  type Layer,
  type Check,
  type ReviewValues,
  type DiscardReason,
} from "./api";
import { lazy, Suspense } from "react";
export const CardViewer = lazy(() =>
  import("./CardViewer").then((m) => ({ default: m.CardViewer })),
);
import { Icon } from "./Icon";
import { t } from "./Preferences";

const states: Record<string, string> = {
  PASS: "Passed",
  FAIL: "Failed",
  UNCERTAIN: "Inconclusive",
  UNAVAILABLE: "Unavailable",
  NOT_APPLICABLE: "Not applicable",
  waiting: "Waiting",
  processing: "Processing",
};
const preferred: Record<number, string> = {
  2: "blur_map",
  4: "denoised",
  5: "edges",
  12: "heatmap",
};
const titles: Record<string, string> = {
  reference: "Enrolled original",
  aligned: "Aligned upload",
  comparison: "Side-by-side comparison",
  normalized: "Normalized frame",
  similarity: "SSIM similarity map",
  heatmap: "Difference heatmap",
  binary: "Binary threshold",
  diff_mask: "Diff overlay mask",
  diff_black: "Difference map (dark = altered)",
  threshold_otsu: "Otsu threshold mask (white = altered)",
  contours: "Detected contours",
  reference_boxes: "Original with edit boxes",
  boxes: "Bounding boxes",
};
export const readable = (s: string) =>
  s
    .replaceAll("_", " ")
    .toLowerCase()
    .replace(/^./, (v) => v.toUpperCase())
    .replace(/\b(ocr|qr|ssim|pan|dob)\b/gi, (x) => x.toUpperCase());
function value(v: unknown): string {
  if (v == null) return "Unavailable";
  if (typeof v === "number") return String(+v.toFixed(5));
  if (Array.isArray(v)) return v.map(value).join(", ");
  if (typeof v === "object")
    return Object.entries(v)
      .map(([k, val]) => readable(k) + " " + value(val))
      .join(" · ");
  return String(v);
}
function Details({ check: c, select }: { check: Check; select: () => void }) {
  return (
    <article>
      <button onClick={select}>
        <Icon n={c.region ? "eye" : "inspect"} size={15} />
        {readable(c.id)} · {t(states[c.status])}
      </button>
      <small>
        {c.source} · {c.required ? "Required" : "Optional"} · {c.side}
      </small>
      <p>{c.explanation}</p>
      <dl>
        {Object.entries({
          ...c.measurement,
          ...(c.expected != null ? { expected: c.expected } : {}),
          ...(c.confidence != null ? { confidence: c.confidence } : {}),
        })
          .filter(([k]) => !["explanation", "regions", "changes", "status"].includes(k))
          .map(([k, v]) => (
            <div key={k}>
              <dt>{readable(k)}</dt>
              <dd>{value(v)}</dd>
            </div>
          ))}
      </dl>
      {c.status !== "PASS" && c.status !== "NOT_APPLICABLE" && (
        <p>{c.action}</p>
      )}
    </article>
  );
}
type Props = {
  reading?: Reading;
  job?: Job;
  caseId?: string;
  caseVersion?: number;
  caseStatus?: string;
  front?: string;
  back?: string;
  layers?: Layer[];
  values?: ReviewValues;
  originalSizes?: Record<string, { width: number; height: number }>;
  previewLoading?: boolean;
  cancel?: () => void;
  actions?: ReactNode;
};

const ssimViews = [
  { id: "", title: "Submitted image", description: "The submitted pixels in their original coordinates." },
  { id: "reference", title: "Enrolled original", description: "The local reference transformed into the upload frame where available." },
  { id: "aligned", title: "Aligned upload", description: "Switch between this layer and the reference to inspect registration." },
  { id: "similarity", title: "SSIM map", description: "Each pixel summarizes similarity in a local neighborhood. Darker regions have lower similarity." },
  { id: "heatmap", title: "Difference heatmap", description: "Brighter areas show stronger local structural differences." },
  { id: "threshold_otsu", title: "Otsu mask", description: "White marks pixels selected by automatic thresholding of the displayed similarity map." },
  { id: "binary", title: "Accepted mask", description: "White marks pixels retained by the local change detector after pixel difference and SSIM filtering." },
  { id: "boxes", title: "Final regions", description: "Select a red box to see the region, measurements and corresponding field evidence." },
];

export const verdictLabel = (verdict: string) => ({
  REFERENCE_MATCH: "Verified against local original",
  TAMPERED: "Tampered document",
  DISCREPANCY_DETECTED: "Rejected",
  CHECKS_PASSED: "Checks passed",
  MANUAL_REVIEW: "Manual review",
  REUPLOAD_REQUIRED: "Reupload required",
  VERIFICATION_UNAVAILABLE: "Verification unavailable",
  PROCESSING_FAILED: "Processing failed",
}[verdict] || readable(verdict));

function layoutNote(checks: Check[], side: string) {
  const check = checks.find((item) => item.stage === 12 && item.side === side);
  if (!check) return "No visual reference comparison is available for this side.";
  return typeof check.measurement.ssim === "number"
    ? `${check.explanation} Mean SSIM ${check.measurement.ssim.toFixed(5)}.`
    : check.explanation;
}

type MarkEntry = CardMark & {
  side: "front" | "back";
  number: number;
  label: string;
  edit: number;
  field?: string;
};

function isValidBox(box?: number[]): box is number[] {
  return (
    Array.isArray(box) &&
    box.length === 4 &&
    box.every((n) => typeof n === "number" && Number.isFinite(n)) &&
    box[2] > box[0] &&
    box[3] > box[1]
  );
}

function buildQrCardInfo(
  reading: Reading | undefined,
  checks: Check[],
  values: ReviewValues | undefined,
  change?: Edit,
): Pick<CardMark, "meta" | "details" | "tone"> & { label: string } {
  const kind = reading?.kind;
  const rows = reading?.assessment.comparison || [];
  const qrCheck = checks.find((check) => check.id === "qr");
  const sigCheck = checks.find((check) => check.id === "signature");
  const faceCheck = checks.find((check) => check.id === "face");
  const format = qrCheck?.measurement.format;
  const qrResult = qrCheck?.measurement.result;
  const formatLabel =
    format === "XML_QR"
      ? "XML QR"
      : format === "SECURE_QR"
        ? "Secure QR"
        : kind === "pan" && format
          ? `PAN QR ${String(format)}`
          : "QR code";
  const stateLabel =
    qrCheck?.status === "PASS"
      ? "Decoded"
      : qrResult === "QR_NOT_PRESENT"
        ? "Not detected"
        : qrResult === "QR_FORMAT_UNSUPPORTED" ||
            (typeof qrResult === "string" && qrResult.startsWith("QR_PARSE_ERROR"))
          ? "Unsupported"
          : qrResult === "QR_DECODE_FAILED"
            ? "Decode failed"
            : "Unavailable";
  const sigLabel =
    sigCheck?.status === "PASS"
      ? "Sig valid"
      : sigCheck?.status === "FAIL"
        ? "Sig failed"
        : kind === "pan" && format === "v2"
          ? "Sig unavailable"
          : undefined;
  const meta = [formatLabel, stateLabel, sigLabel].filter(Boolean).join(" · ");

  const mismatches = rows.filter((row) => row.outcome === "MISMATCH");
  const mismatchKeys = new Set(mismatches.map((row) => row.key));
  const matches = rows.filter((row) => row.outcome === "MATCH").length;

  const qrOrigFace = faceCheck?.measurement?.qr_original_face_match as
    | { status?: string }
    | undefined;
  const portraitConflict = Boolean(
    change?.portrait_conflict ||
      faceCheck?.status === "FAIL" ||
      qrOrigFace?.status === "DIFFERENT_PERSON_LIKELY",
  );

  const fieldDefs: readonly [string, string][] =
    kind === "pan"
      ? [
          ["pan", "PAN"],
          ["name", "Name"],
          ["parent_name", "Parent"],
          ["dob_or_doi", "DOB"],
        ]
      : [
          ["name", "Name"],
          ["dob", "DOB"],
          ["gender", "Gender"],
          ["last4", "ID"],
          ["pincode", "PIN"],
          ["name_other", "Name"],
          ["dob_other", "DOB"],
          ["gender_other", "Gender"],
          ["last4_other", "ID"],
        ];

  const qrFieldLines: CardMarkDetail[] = [];
  if (values) {
    const seen = new Set<string>();
    for (const [key, label] of fieldDefs) {
      if (key.endsWith("_other") && !mismatchKeys.has(key)) continue;
      const val = values[key]?.qr;
      if (!val) continue;
      const sig = `${label}:${val}`;
      if (seen.has(sig)) continue;
      seen.add(sig);
      qrFieldLines.push({
        label,
        value: truncateLabel(val, 24),
        alert: mismatchKeys.has(key),
      });
    }
  }
  qrFieldLines.sort((a, b) => Number(Boolean(b.alert)) - Number(Boolean(a.alert)));

  const details: CardMarkDetail[] = [];
  const maxLines = portraitConflict ? 2 : 3;
  if (qrFieldLines.length > 0) {
    details.push(...qrFieldLines.slice(0, maxLines));
    const extra = qrFieldLines.length - maxLines;
    if (extra > 0) {
      details.push({
        label: "More",
        value: `+${extra} field${extra === 1 ? "" : "s"}`,
      });
    }
  } else if (mismatches.length > 0) {
    details.push({
      label: "Mismatch",
      value: truncateLabel(mismatches.map((row) => row.label).join(", "), 28),
      alert: true,
    });
  } else if (qrCheck?.status === "PASS" && rows.length > 0) {
    details.push({
      label: "Fields",
      value: `${matches} of ${rows.length} matched`,
    });
  } else if (qrCheck?.explanation) {
    details.push({
      label: "Status",
      value: truncateLabel(qrCheck.explanation, 32),
    });
  }
  if (portraitConflict) {
    details.push({ label: "QR portrait", value: "Mismatch", alert: true });
  }

  const hasAlert = Boolean(
    change || mismatches.length > 0 || sigCheck?.status === "FAIL" || portraitConflict,
  );
  const allMatched =
    qrCheck?.status === "PASS" &&
    rows.length > 0 &&
    mismatches.length === 0 &&
    matches === rows.length;
  const tone: CardMark["tone"] = hasAlert
    ? "alert"
    : qrCheck?.status !== "PASS"
      ? "warn"
      : allMatched
        ? "good"
        : "info";

  const label = change
    ? change.label
    : mismatches.length > 0
      ? "QR code · Mismatch"
      : sigCheck?.status === "FAIL"
        ? "QR code · Sig failed"
        : qrCheck?.status === "PASS"
          ? "QR code"
          : "QR code · Unreadable";

  return { meta, details, tone, label };
}

export function useReadingPreview(caseId?: string, readingId?: string, enabled = true) {
  const [state, setState] = useState<{
    live: string;
    layers: Layer[];
    values?: ReviewValues;
    loading: boolean;
    error: string;
  }>({ live: "", layers: [], loading: false, error: "" });

  useEffect(() => {
    if (!enabled || !caseId || !readingId) {
      setState({ live: "", layers: [], loading: false, error: "" });
      return;
    }
    const controller = new AbortController();
    setState({ live: "", layers: [], loading: true, error: "" });
    const base = "/cases/" + encodeURIComponent(caseId) + "/jobs/" + encodeURIComponent(readingId);

    void (async () => {
      let nextLayers: Layer[] = [];
      let nextValues: ReviewValues = {};
      let error = "";
      try {
        const preview = await api<{ layers: Layer[]; values: ReviewValues }>(
          base + "/preview",
          "GET",
          undefined,
          controller.signal,
        );
        if (controller.signal.aborted) return;
        nextLayers = preview.layers || [];
        nextValues = preview.values || {};
      } catch (err) {
        if (controller.signal.aborted) return;
        error = err instanceof Error ? err.message : "Preview unavailable.";
      }
      if (!nextValues.portrait?.ocr && !nextValues.portrait?.qr) {
        try {
          const saved = await api<{ portrait: ReviewValues["portrait"] | null }>(
            base + "/portraits",
            "GET",
            undefined,
            controller.signal,
          );
          if (controller.signal.aborted) return;
          if (saved.portrait && (saved.portrait.ocr || saved.portrait.qr || saved.portrait.reference_qr)) {
            nextValues = { ...nextValues, portrait: saved.portrait };
            error = "";
          }
        } catch (err) {
          if (controller.signal.aborted) return;
          if (!error) error = err instanceof Error ? err.message : "Portrait unavailable.";
        }
      }
      if (controller.signal.aborted) return;
      setState({
        live: readingId,
        layers: nextLayers,
        values: Object.keys(nextValues).length ? nextValues : undefined,
        loading: false,
        error,
      });
    })();

    return () => controller.abort();
  }, [caseId, readingId, enabled]);

  const originals = useMemo(() => {
    const out: Record<string, Layer> = {};
    for (const item of state.layers) {
      if (item.id.startsWith("original_")) out[item.side] = item;
    }
    return out;
  }, [state.layers]);

  const originalSizes = useMemo(() => {
    const out: Record<string, { src: string; width: number; height: number }> = {};
    for (const side of ["front", "back"]) {
      const layer = originals[side];
      if (layer?.width && layer.height) {
        out[side] = { src: layer.src, width: layer.width, height: layer.height };
      }
    }
    return out;
  }, [originals]);

  const layers = useMemo(
    () => state.layers.filter((item) => !item.id.startsWith("original_")),
    [state.layers],
  );

  return {
    live: state.live,
    loading: state.loading,
    error: state.error,
    layers,
    allLayers: state.layers,
    values: state.values,
    front: originals.front?.src,
    back: originals.back?.src,
    originalSizes,
  };
}

export function PipelineView({
  reading, job, caseId, caseVersion, caseStatus, front, back,
  layers = [], values, originalSizes, previewLoading = false, cancel, actions,
}: Props) {
  const [side, setSide] = useState("front");
  const [layer, setLayer] = useState("");
  const [stage, setStage] = useState(0);
  const [focus, setFocus] = useState<Check>();
  const [selected, setSelected] = useState(0);
  const [field, setField] = useState<string>();
  const [judge, setJudge] = useState(false);
  const [names, setNames] = useState<string[]>([]);
  const detailRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!reading) {
      const controller = new AbortController();
      api<string[]>("/stages", "GET", undefined, controller.signal).then(setNames).catch(() => {});
      return () => controller.abort();
    }
  }, [reading]);
  const a = reading?.assessment;
  const checks = a?.checks || job?.checks || [];
  const changes = useMemo(() => edits(a?.checks || []), [a]);
  const comparison = !!a?.comparison?.length;
  const visible = layers.filter((l) => l.side === side && (judge ||
    ["blur_map", "grayscale", "denoised", "threshold", "edges"].includes(l.id)));
  const judgePair = checks.find((check) => check.id === "reference_pair");
  const judgeImage = judge && layers.find((item) => item.side === side && item.id === "comparison");
  const judgeNote = layoutNote(checks, side);
  const layout = checks.find((c) => c.stage === 12 && c.side === side);
  const workflow = a?.stages ?? names.map((title, i) => ({
    title, stage: i + 1,
    status: job?.stage === i + 1 ? "processing" : job?.outcomes?.[String(i + 1)] || "waiting",
  }));
  const tone = !a ? "neutral"
    : a.rejected || a.verdict === "TAMPERED" || a.verdict === "DISCREPANCY_DETECTED" ? "rejected"
    : ["REFERENCE_MATCH", "CHECKS_PASSED"].includes(a.verdict) ? "good"
    : a.verdict === "REUPLOAD_REQUIRED" ? "warn" : "neutral";
  const face = checks.find((check) => check.id === "face");
  const faceLimited = (face?.measurement.quality_flags as string[] | undefined)?.some((flag) =>
    ["LOW_QR_QUALITY", "LOW_CARD_QUALITY", "ALIGNMENT_FALLBACK"].includes(flag),
  );
  const photoRegion = face?.status === "FAIL" && !faceLimited ? face.region : undefined;
  const photoSide: "front" | "back" = face?.side === "back" ? "back" : "front";

  const qrCheck = checks.find((check) => check.id === "qr");
  const qrSide: "front" | "back" = qrCheck?.side === "back" ? "back" : "front";
  const qrBox = useMemo(() => {
    if (isValidBox(qrCheck?.region)) return qrCheck.region;
    const changeQr = changes.find(
      (change) => change.key === "qr" && change.side === qrSide && isValidBox(change.box),
    );
    return changeQr?.box;
  }, [qrCheck, changes, qrSide]);

  const marksBySide = useMemo<{ front: MarkEntry[]; back: MarkEntry[] }>(() => {
    const entries: MarkEntry[] = judge
      ? changes.map((change) => {
          const orig = originalForChange(change, values, a?.comparison);
          const qrInfo =
            change.key === "qr"
              ? buildQrCardInfo(reading, checks, values, change)
              : undefined;
          return {
            side: change.side === "back" ? "back" : "front",
            box: change.box,
            number: change.number,
            kind: change.key === "qr" ? "qr" : change.key === "portrait" ? "portrait" : "finding",
            badge: change.key === "qr" ? `#${change.number} QR` : undefined,
            label: qrInfo?.label || change.label,
            meta: qrInfo?.meta,
            details: qrInfo?.details,
            tone: qrInfo?.tone || "alert",
            originalValue: change.key === "qr" ? undefined : orig?.text,
            originalSource: change.key === "qr" ? undefined : orig?.source,
            edit: change.number - 1,
            field: undefined,
          };
        })
      : (a?.comparison || [])
          .flatMap<MarkEntry>((row) => {
            if (row.outcome !== "MISMATCH" || !row.region) return [];
            const pair = values?.[row.key];
            const origText = pair?.reference || pair?.qr || undefined;
            const origSource: "reference" | "qr" | undefined = pair?.reference
              ? "reference"
              : pair?.qr
                ? "qr"
                : undefined;
            return [{
              side: (row.side === "back" ? "back" : "front") as "front" | "back",
              box: row.region,
              number: 0,
              kind: "finding" as const,
              label: row.label + " · OCR and QR differ",
              originalValue: origText,
              originalSource: origSource,
              tone: "alert" as const,
              edit: -1,
              field: row.key,
            }];
          })
          .concat(
            photoRegion
              ? [{
                  side: photoSide,
                  box: photoRegion,
                  number: 0,
                  kind: "portrait" as const,
                  label: "Printed and QR portraits differ",
                  originalValue: undefined,
                  originalSource: undefined,
                  tone: "alert" as const,
                  edit: -1,
                  field: "portrait",
                }]
              : [],
          )
          .concat(
            reading && qrBox
              ? [{
                  side: qrSide,
                  box: qrBox,
                  number: 0,
                  kind: "qr" as const,
                  badge: "QR",
                  ...buildQrCardInfo(reading, checks, values),
                  originalValue: undefined,
                  originalSource: undefined,
                  edit: -1,
                  field: "qr",
                }]
              : [],
          );
    const frontList = entries
      .filter((entry) => entry.side === "front")
      .map((entry, idx) => (entry.edit >= 0 ? entry : { ...entry, number: idx + 1 }));
    const backList = entries
      .filter((entry) => entry.side === "back")
      .map((entry, idx) => (entry.edit >= 0 ? entry : { ...entry, number: frontList.length + idx + 1 }));
    return { front: frontList, back: backList };
  }, [a, changes, checks, judge, photoRegion, photoSide, qrBox, qrSide, reading, values]);

  const marked = layer === "findings" || (!layer && (!stage || stage === 10 || stage === 8));
  const hasAnyMarks = marksBySide.front.length > 0 || marksBySide.back.length > 0;
  const hasAlertMark =
    marksBySide.front.some((m) => m.tone === "alert" || (m.kind !== "qr" && !m.tone)) ||
    marksBySide.back.some((m) => m.tone === "alert" || (m.kind !== "qr" && !m.tone));
  const activeMarks = marked ? (side === "back" ? marksBySide.back : marksBySide.front) : [];
  const frontMarks = useMemo<CardMark[]>(
    () =>
      marked && marksBySide.front.length
        ? marksBySide.front
        : !layer && focus?.region && focus.side === "front"
          ? [{ box: focus.region, number: 1, label: readable(focus.id) }]
          : [],
    [marked, marksBySide.front, layer, focus],
  );
  const backMarks = useMemo<CardMark[]>(
    () =>
      marked && marksBySide.back.length
        ? marksBySide.back
        : !layer && focus?.region && focus.side === "back"
          ? [{ box: focus.region, number: 1, label: readable(focus.id) }]
          : [],
    [marked, marksBySide.back, layer, focus],
  );
  const regions = useMemo(
    () => (side === "back" ? backMarks : frontMarks).map((mark) => mark.box),
    [side, frontMarks, backMarks],
  );
  const regionNumbers = useMemo(
    () => activeMarks.map((mark) => mark.number),
    [activeMarks],
  );
  const reasons = (a?.discard_reasons || []).filter(
    (reason) =>
      reason.category === "ocr_qr_mismatch" ||
      reason.category === "standards" ||
      reason.category === "portrait",
  );
  const outstanding = checks.filter((c) => c.required && c.status !== "PASS" && c.status !== "NOT_APPLICABLE");

  function image(forSide: string) {
    return layers.find((l) => l.side === forSide && l.id === layer)?.src ||
      (forSide === "front" ? front : back);
  }

  function changeSide(next: string) {
    setSide(next);
    if (
      layer !== "findings" &&
      (next === "front" || back) &&
      !layers.some((l) => l.side === next && l.id === layer)
    ) {
      setLayer("");
    }
  }

  function pick(num: number, check?: Check) {
    const next = check?.side === "front" || check?.side === "back" ? check.side : side;
    const key = preferred[num];
    setStage(num);
    setJudge(num === 12);
    setFocus(check);
    setSide(next);
    setLayer((!check?.region || num === 12) && layers.some((l) => l.side === next && l.id === key) ? key : "");
  }

  function showField(key?: string, check?: Check) {
    pick(10, check);
    if (!check) {
      const row = a?.comparison?.find((row) => row.key === key);
      if (row?.side) setSide(row.side);
    }
    setLayer("");
    setField(key);
    detailRef.current?.scrollIntoView({ block: "nearest" });
  }

  function showEdit(index: number) {
    const change = changes[index];
    if (!change) return;
    setSelected(index);
    setSide(change.side);
    setLayer("findings");
    setStage(12);
    setFocus(undefined);
    setJudge(true);
  }

  function openSideMark(forSide: "front" | "back", index: number) {
    const mark = marked ? (forSide === "back" ? marksBySide.back : marksBySide.front)[index] : undefined;
    if (!mark) return;
    if (mark.edit >= 0) showEdit(mark.edit);
    else if (mark.kind === "qr") {
      pick(8, qrCheck);
      detailRef.current?.scrollIntoView({ block: "nearest" });
    } else if (mark.field === "portrait") pick(11, face);
    else showField(mark.field);
  }

  function openMark(index: number) {
    openSideMark(side === "back" ? "back" : "front", index);
  }

  function locate(check: Check) {
    pick(check.stage === 8 ? 8 : 10, check);
    setLayer("");
    viewerRef.current?.scrollIntoView({ block: "nearest" });
  }

  return (
    <section className="inspection inspection-workspace" aria-label={job ? "Verification in progress" : "Verification result"}>
      <div className="inspect-main">
        {reading && <div className="inspection-evidence" ref={detailRef} aria-label="OCR and QR analysis">
          <PhotoComparison reading={reading} values={values} loading={previewLoading} />
          <DocumentComparison reading={reading} values={values} selectedField={field}
            inspect={front ? locate : undefined} />
        </div>}
        <section ref={viewerRef} className="viewer-surface surface">
          <header>
            <h2><Icon n="cube" />{t("Document view")}</h2>
            {front && (
              <select aria-label="Image layer" value={layer === "findings" ? "boxes" : layer}
                onChange={(e) => setLayer(e.target.value === "boxes" && hasAnyMarks ? "findings" : e.target.value)}>
                <option value="">{t("Original")}</option>
                {visible.map((l) => <option value={l.id} key={l.id}>{titles[l.id] || l.label}</option>)}
              </select>
            )}
          </header>
          {front ? (
            <Suspense fallback={<p className="no-image">Loading viewer…</p>}>
              <CardViewer front={image("front")!} back={image("back")} side={side}
                regions={regions} regionNumbers={regionNumbers}
                frontMarks={frontMarks} backMarks={backMarks}
                altered={!judge && marked && hasAlertMark}
                originalSizes={originalSizes}
                running={!!job} onSide={changeSide} onRegion={openMark} onSideRegion={openSideMark} />
            </Suspense>
          ) : <p className="no-image">{t("The original image is no longer available. Reupload to inspect or retry.")}</p>}
          {!!activeMarks.length && !!front && (
            <div className="region-index" aria-label="Highlighted regions">
              {activeMarks.map((mark, i) => (
                <button type="button" key={i} className={mark.tone ? `tone-${mark.tone}` : undefined} onClick={() => openMark(i)}>
                  <b>{mark.badge || `#${mark.number}`}</b> {mark.label}
                  {mark.meta && <span> · {mark.meta}</span>}
                  {mark.originalValue && (
                    <span> · {originalPrefix(mark.originalSource)}: {mark.originalValue}</span>
                  )}
                  {!mark.originalValue && mark.kind === "qr" && mark.details?.find((d) => d.alert) && (
                    <span>
                      {" · "}
                      {mark.details
                        .filter((d) => d.alert)
                        .map((d) => `${d.label}: ${d.value}`)
                        .join(" · ")}
                    </span>
                  )}
                </button>
              ))}
            </div>
          )}
        </section>

        {judge && reading && <section className="inspection-evidence surface judge-evidence" aria-label="Judge SSIM comparison">
          <header>
            <h2>Judge view · SSIM</h2>
            <button className="btn" onClick={() => pick(0)}>Close judge view</button>
          </header>
          <p>{judgeNote}</p>
          {judgePair && <p>{judgePair.explanation}</p>}
          {layout && (
            <div className="judge-replay">
              {typeof layout.measurement.ssim === "number" && (
                <p className="ssim-score">Mean SSIM <b>{layout.measurement.ssim.toFixed(5)}</b></p>
              )}
              {!!front && (
                <div className="ssim-replay" role="group" aria-label="SSIM replay layers">
                  {ssimViews.filter((view) => !view.id || visible.some((l) => l.id === view.id)).map((view) => (
                    <button type="button" key={view.id} aria-pressed={(layer === "findings" ? "boxes" : layer) === view.id}
                      onClick={() => { setFocus(undefined); setLayer(view.id === "boxes" && hasAnyMarks ? "findings" : view.id); }}>
                      {view.title}
                    </button>
                  ))}
                  <p>{ssimViews.find((view) => view.id === (layer === "findings" ? "boxes" : layer))?.description}</p>
                </div>
              )}
            </div>
          )}
          {judgeImage && <figure>
            <figcaption><span>Aligned upload · {side}</span><span>Enrolled reference · {side}</span></figcaption>
            <img src={judgeImage.src} alt={`Side-by-side alignment of the uploaded and enrolled ${side}`} />
          </figure>}
          {!!changes.length && <TamperOverlay items={changes} selected={selected}
            front={front} back={back} layers={layers} select={showEdit}
            values={values} comparison={a?.comparison} />}
        </section>}
      </div>

      <aside className="inspection-rail" aria-label="Verification workflow and result">
        <section className={"conclusion surface " + tone} aria-live="polite">
          {a ? <>
            <div className="verdict-top">
              <div>
                <small>{reading?.kind.toUpperCase()} · {a.masked_reference || "No readable identifier"} · v{reading?.version}
                  {caseStatus && <> · {t(caseStatus)}</>}
                </small>
                <h2>{t(verdictLabel(a.verdict))}</h2>
              </div>
            </div>
            <p>{a.explanation}</p>
            {a.verdict === "MANUAL_REVIEW" && a.auto_decision_reason &&
              (a.auto_decision === "VALID" || a.auto_decision === "TAMPERED") &&
              <p>{a.auto_decision === "VALID" ? "Automated checks passed." : "Flagged by automated checks."} {a.auto_decision_reason}</p>}
            <p className="result-coverage">{a.coverage}{a.duration_ms != null ? " · " + (a.duration_ms / 1000).toFixed(1) + " s" : ""}</p>
            {!!reasons.length && (
              <div className="discard-panel" aria-label={t(tone === "rejected" ? "Why this document was discarded" : "Findings to review")}>
                <h3>{t(tone === "rejected" ? "Why this document was discarded" : "Findings to review")}</h3>
                <ul className="discard-list">
                  {reasons.map((reason: DiscardReason, i) => {
                    const index = changes.findIndex((c) => c.side === reason.side &&
                      c.key === reason.field && (!reason.region || boxesOverlap(c.box, reason.region)));
                    return <li className={"discard-item sev-" + reason.severity} key={i}>
                      <p>{reason.message}</p>
                      <small>{reason.remediation}</small>
                      {index >= 0 && <button className="link" onClick={() => showEdit(index)}>Inspect region</button>}
                      {reason.category === "portrait" && (
                        <button className="link" onClick={() => {
                          pick(11, face);
                          detailRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
                        }}>{t("Inspect portrait")}</button>
                      )}
                      {reason.category === "ocr_qr_mismatch" && comparison &&
                        <button className="link" onClick={() => showField(reason.field || undefined)}>Compare field</button>}
                    </li>;
                  })}
                </ul>
              </div>
            )}
            {!!outstanding.length && (
              <details className="outstanding-checks">
                <summary>{outstanding.length} {outstanding.length === 1 ? "check needs" : "checks need"} attention</summary>
                <ul>{outstanding.map((check) => <li key={check.id}>
                  <b>{readable(check.id)} · {t(states[check.status])}</b>
                  <p>{check.explanation}</p>
                </li>)}</ul>
              </details>
            )}
            <div className="verdict-actions">
              <button className="btn" onClick={() => showField()}>Comparison</button>
              <button className="btn" aria-pressed={judge} onClick={() => pick(judge ? 0 : 12, layout)}>Judge SSIM</button>
              {caseId && <a className="btn" target="_blank" rel="noreferrer"
                href={`/api/cases/${encodeURIComponent(caseId)}/report${caseVersion ? "?version=" + caseVersion : ""}`}>Report</a>}
            </div>
            {actions}
          </> : <>
            <h2>{t(names[(job?.stage || 1) - 1] || "Processing")}</h2>
            <p>{t("Local verification in progress")}</p>
            <button className="btn" onClick={cancel}>{t("Cancel Verification")}</button>
          </>}
        </section>

        <section className="surface timeline">
          <header><h2><Icon n="activity" />{t("Verification stages")}</h2></header>
          <ol className="workflow-steps">
            {workflow.filter(({ stage: n }) => n !== 12).map(({ stage: n, title, status }) => {
              const entries = checks.filter((c) => c.stage === n);
              return (
                <li key={n} className={"step " + status}>
                  <button className="step-title" aria-expanded={stage === n} aria-current={status === "processing" ? "step" : undefined}
                    onClick={() => pick(stage === n ? 0 : n, stage === n ? undefined : entries.find((c) => c.region) || entries[0])}>
                    <span className="workflow-node">
                      <Icon size={13} n={status === "PASS" ? "check" : status === "FAIL" ? "alert" : status === "processing" ? "activity" : "minus"} />
                    </span>
                    <span>{t(title)}<small>{t(states[status])}</small></span>
                    <Icon n="chevronDown" size={14} />
                  </button>
                  {stage === n && <div className="step-details">
                    {n === 13 && a && <p>{a.explanation}</p>}
                    {n === 10 && comparison && <button className="link" onClick={() => showField()}>Show field comparison</button>}
                    {entries.map((c) => <Details key={c.id} check={c} select={() => pick(n, c)} />)}
                    {!entries.length && <p>{job ? "Evidence is pending." : "No measurements returned."}</p>}
                  </div>}
                </li>
              );
            })}
          </ol>
        </section>
      </aside>
    </section>
  );
}
