import { TamperOverlay, edits } from "./TamperOverlay";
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

function overlaps(a: number[], b: number[]) {
  return a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
}

export function PipelineView({
  reading, job, caseId, caseVersion, caseStatus, front, back,
  layers = [], values, originalSizes, cancel, actions,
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
  const photoRegion = face?.status === "FAIL" && !faceLimited && face.side === side ? face.region : undefined;
  const marks = useMemo(() => judge
    ? changes.filter((change) => change.side === side).map((change) => ({
      box: change.box, label: change.label, edit: change.number - 1, field: undefined,
    }))
    : (a?.comparison || []).flatMap((row) =>
      row.outcome === "MISMATCH" && row.side === side && row.region
        ? [{ box: row.region, label: row.label + " · OCR and QR differ", edit: -1, field: row.key }]
        : [],
    ).concat(photoRegion ? [{ box: photoRegion, label: "Printed and QR portraits differ", edit: -1, field: "portrait" }] : []), [a, changes, judge, side, photoRegion]);

  const marked = layer === "findings" || (!layer && (!stage || stage === 10));
  const activeMarks = marked ? marks : [];
  const regions = useMemo(
    () => marked && marks.length ? marks.map((mark) => mark.box) : !layer && focus?.region && focus.side === side ? [focus.region] : [],
    [marked, marks, layer, focus, side],
  );
  const regionNumbers = useMemo(
    () => marked ? marks.map((mark, i) => mark.edit >= 0 ? mark.edit + 1 : i + 1) : [],
    [marked, marks],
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
    setFocus(undefined);
    if (layer !== "findings" && !layers.some((l) => l.side === next && l.id === layer)) setLayer("");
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

  function openMark(index: number) {
    const mark = activeMarks[index];
    if (!mark) return;
    if (mark.edit >= 0) showEdit(mark.edit);
    else if (mark.field === "portrait") pick(11, face);
    else showField(mark.field);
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
          <PhotoComparison reading={reading} values={values} />
          <DocumentComparison reading={reading} values={values} selectedField={field}
            inspect={front ? locate : undefined} />
        </div>}
        <section ref={viewerRef} className="viewer-surface surface">
          <header>
            <h2><Icon n="cube" />{t("Document view")}</h2>
            {front && (
              <select aria-label="Image layer" value={layer === "findings" ? "boxes" : layer}
                onChange={(e) => setLayer(e.target.value === "boxes" && marks.length ? "findings" : e.target.value)}>
                <option value="">{t("Original")}</option>
                {visible.map((l) => <option value={l.id} key={l.id}>{titles[l.id] || l.label}</option>)}
              </select>
            )}
          </header>
          {front ? (
            <Suspense fallback={<p className="no-image">Loading viewer…</p>}>
              <CardViewer front={image("front")!} back={image("back")} side={side}
                regions={regions} regionNumbers={regionNumbers} altered={!judge && activeMarks.length > 0}
                originalSizes={originalSizes}
                running={!!job} onSide={changeSide} onRegion={openMark} />
            </Suspense>
          ) : <p className="no-image">{t("The original image is no longer available. Reupload to inspect or retry.")}</p>}
          {!!activeMarks.length && !!front && (
            <div className="region-index" aria-label="Highlighted regions">
              {activeMarks.map((mark, i) => (
                <button type="button" key={i} onClick={() => openMark(i)}>
                  <b>#{regionNumbers[i]}</b> {mark.label}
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
          {judgeImage && <figure>
            <figcaption><span>Aligned upload · {side}</span><span>Enrolled reference · {side}</span></figcaption>
            <img src={judgeImage.src} alt={`Side-by-side alignment of the uploaded and enrolled ${side}`} />
          </figure>}
          {!!changes.length && <TamperOverlay items={changes} selected={selected}
            front={front} back={back} layers={layers} select={showEdit} />}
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
                      c.key === reason.field && (!reason.region || overlaps(c.box, reason.region)));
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
            {workflow.map(({ stage: n, title, status }) => {
              const entries = checks.filter((c) => c.stage === n);
              return (
                <li key={n} className={"step " + status}>
                  <button className="step-title" aria-expanded={stage === n} aria-current={status === "processing" ? "step" : undefined}
                    onClick={() => pick(stage === n ? 0 : n, stage === n ? undefined : entries.find((c) => c.region) || entries[0])}>
                    <span className="workflow-node">
                      <Icon size={13} n={status === "PASS" ? "check" : status === "FAIL" ? "alert" : status === "processing" ? "activity" : "minus"} />
                    </span>
                    <span>{t(title)}<small>{t(states[status])}{n === 12 && " · Judge view"}</small></span>
                    <Icon n="chevronDown" size={14} />
                  </button>
                  {stage === n && <div className="step-details">
                    {n === 12 && layout && <>
                      {typeof layout.measurement.ssim === "number" && <p className="ssim-score">Mean SSIM <b>{layout.measurement.ssim.toFixed(5)}</b></p>}
                      {!!front && <div className="ssim-replay" role="group" aria-label="SSIM replay layers">
                        {ssimViews.filter((view) => !view.id || visible.some((l) => l.id === view.id)).map((view) => (
                          <button type="button" key={view.id} aria-pressed={(layer === "findings" ? "boxes" : layer) === view.id}
                            onClick={() => { setFocus(undefined); setLayer(view.id === "boxes" && marks.length ? "findings" : view.id); }}>
                            {view.title}
                          </button>
                        ))}
                        <p>{ssimViews.find((view) => view.id === (layer === "findings" ? "boxes" : layer))?.description}</p>
                      </div>}
                    </>}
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
