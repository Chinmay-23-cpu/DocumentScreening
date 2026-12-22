import {TamperOverlay,PhotoComparison,edits} from "./TamperOverlay";
import { DocumentComparison } from "./DocumentComparison";
import { useEffect, useMemo, useState, useRef } from "react";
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
const CardViewer = lazy(() =>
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
  3: "aligned",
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
  cancel?: () => void;
};
export function PipelineView({
  reading,
  job,
  caseId,
  caseVersion,
  caseStatus,
  front,
  back,
  layers = [],
  values,
  cancel,
}: Props) {
  const [side, setSide] = useState("front"),
    [layer, setLayer] = useState(""),
    [stage, setStage] = useState(0),
    [focus, setFocus] = useState<Check>();
  const [names, setNames] = useState<string[]>([]);
  useEffect(() => {
    if (!reading)
      api<string[]>("/stages")
        .then(setNames)
        .catch(() => {});
  }, [reading]);
  const a = reading?.assessment;
  const changes = useMemo(() => edits(a?.checks || []), [a]);
  const [selected, setSelected] = useState(0);
  const viewer = useRef<HTMLElement>(null);
  const tamperRef = useRef<HTMLDivElement>(null);
  const photoRef = useRef<HTMLDivElement>(null);
  const comparison = !!a?.comparison?.length;
  const table = useRef<HTMLDivElement>(null);
  const timeline =
    a?.stages ??
    names.map((title, i) => ({
      stage: i + 1,
      title,
      status:
        job?.stage === i + 1
          ? "processing"
          : job?.outcomes?.[String(i + 1)] || "waiting",
    }));
  const currentSide =
    !stage && !layer && changes[selected] ? changes[selected].side : side;
  const visible = layers.filter((l) => l.side === currentSide);
  const photo = (s: string) =>
    layers.find((l) => l.side === s && l.id === layer)?.src ||
    (s === "front" ? front : back);
  function pick(num: number, c?: Check) {
    const key = preferred[num];
    const next = c?.side || "front";
    setStage(num);
    setFocus(c);
    setSide(next);
    setLayer(
      (!c?.region || num === 12) &&
        layers.some((l) => l.side === next && l.id === key)
        ? key
        : "",
    );
  }
  const activeChanges = useMemo(
    () =>
      !stage && !layer && changes.length
        ? changes.filter((c) => c.side === currentSide)
        : [],
    [stage, layer, changes, currentSide],
  );
  const regions = useMemo(
    () =>
      layer
        ? []
        : activeChanges.length
          ? activeChanges.map((c) => c.box)
          : (focus
              ? [focus]
              : a?.checks.filter((c) => c.stage === stage) || []
            ).flatMap((c) => {
              if (c.side !== side) return [];
              if (c.stage === 12 && Array.isArray(c.measurement.regions))
                return c.measurement.regions as number[][];
              return c.region ? [c.region] : [];
            }),
    [focus, side, a, stage, layer, activeChanges],
  );
  const regionNumbers = useMemo(
    () => activeChanges.map((c) => c.number),
    [activeChanges],
  );
  const portraitAltered = changes.some((c) => c.key === "portrait");
  const keyChecklist = a
    ? [
        { label: "Document Classification", stage: 5 },
        { label: "Image Alignment", stage: 3 },
        { label: "QR Extraction", stage: 8 },
        { label: "Field Comparison", stage: 10 },
        { label: "Photograph Comparison", stage: 11 },
        { label: "Reference Image Comparison", stage: 12 },
      ].map((entry) => ({
        label: entry.label,
        status: a.stages[entry.stage - 1]?.status || "UNAVAILABLE",
      }))
    : [];
  const verdictTone =
    a?.auto_decision === "VALID" ||
    a?.verdict === "REFERENCE_MATCH" ||
    a?.verdict === "CHECKS_PASSED"
      ? "good"
      : a?.auto_decision === "TAMPERED" ||
          a?.rejected ||
          a?.verdict === "TAMPERED" ||
          a?.verdict === "DISCREPANCY_DETECTED"
        ? "rejected"
        : a?.auto_decision === "REUPLOAD" || a?.verdict === "REUPLOAD_REQUIRED"
          ? "warn"
          : "neutral";
  const decisionChip =
    a?.auto_decision === "VALID"
      ? "Valid"
      : a?.auto_decision === "TAMPERED"
        ? "Tampered"
        : a?.auto_decision === "REUPLOAD"
          ? "Reupload"
          : a?.auto_decision === "INCONCLUSIVE"
            ? "Inconclusive"
            : caseStatus || (a ? "Inconclusive" : "Processing");
  const verdictHeading = a
    ? a.verdict === "REFERENCE_MATCH"
      ? "Verified against local original"
      : a.verdict === "TAMPERED"
        ? "Tampered document"
        : a.rejected
          ? "Rejected"
          : a.auto_decision === "VALID"
            ? "Valid"
            : a.auto_decision === "TAMPERED"
              ? "Tampered"
              : a.auto_decision === "REUPLOAD"
                ? "Reupload required"
                : readable(a.verdict)
    : "";
  const verdictMessage = a
    ? a.auto_decision_reason || a.explanation
    : "";

  return (
    <section
      className="inspection"
      aria-label={job ? "Verification in progress" : "Verification result"}
    >
      <div className={"inspect-main" + (comparison ? " with-comparison" : "")}>
        {changes.length > 0 && (
          <div ref={tamperRef}>
            <TamperOverlay
              items={changes}
              selected={selected}
              front={front}
              back={back}
              layers={layers}
              select={(i) => {
                setSelected(i);
                setSide(changes[i].side);
                setLayer("");
                setStage(0);
                setFocus(undefined);
              }}
            />
          </div>
        )}
        {comparison && reading && (
          <div ref={table}>
            <DocumentComparison
              reading={reading}
              values={values}
              portraitAltered={portraitAltered}
              onJumpPortrait={() =>
                photoRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" })
              }
              inspect={
                front
                  ? (c) => {
                      const normKey =
                        c.id === "pan"
                          ? "pan"
                          : c.id === "dob_or_doi"
                            ? "dob"
                            : c.id === "pincode"
                              ? "address"
                              : c.id.replace("field_", "").replace("_other", "");
                      const matchIdx = changes.findIndex(
                        (ch) =>
                          ch.side === c.side &&
                          (ch.key === normKey ||
                            (c.region &&
                              ch.box[0] === c.region[0] &&
                              ch.box[1] === c.region[1] &&
                              ch.box[2] === c.region[2] &&
                              ch.box[3] === c.region[3])),
                      );
                      if (matchIdx >= 0) {
                        setSelected(matchIdx);
                        setSide(changes[matchIdx].side);
                        setLayer("");
                        setStage(0);
                        setFocus(undefined);
                        tamperRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
                        return;
                      }
                      pick(10, c);
                      viewer.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
                    }
                  : undefined
              }
            />
          </div>
        )}
        {reading && (
          <div ref={photoRef}>
            <PhotoComparison
              reading={reading}
              values={values}
              alteredPortrait={portraitAltered}
            />
          </div>
        )}
        <section ref={viewer} className="surface">
          <header>
            <h2>
              <Icon n="cube" />
              {t("Document view")}
            </h2>
            {front && (
              <select
                aria-label="Image layer"
                value={layer}
                onChange={(e) => {
                  setSide(currentSide);
                  setLayer(e.target.value);
                }}
              >
                <option value="">{t("Original")}</option>
                {visible.map((l) => (
                  <option value={l.id} key={l.id}>
                    {titles[l.id] || l.label}
                  </option>
                ))}
              </select>
            )}
          </header>
          {front ? (
            <Suspense fallback={<p className="no-image">Loading viewer…</p>}>
              <CardViewer
                front={photo("front")!}
                back={photo("back")}
                regions={regions}
                regionNumbers={regionNumbers}
                side={currentSide}
                altered={!stage && changes.length > 0 && !layer}
                running={!!job}
                onSide={(s) => {
                  setSide(s);
                  if (!stage && changes.length) {
                    const idx = changes.findIndex((c) => c.side === s);
                    if (idx >= 0) setSelected(idx);
                    else setStage(-1);
                  }
                  if (!layers.some((l) => l.side === s && l.id === layer))
                    setLayer("");
                }}
              />
            </Suspense>
          ) : (
            <p className="no-image">
              {t(
                "The original image is no longer available. Reupload to inspect or retry.",
              )}
            </p>
          )}
        </section>
        <section
          className={
            "conclusion surface " +
            verdictTone +
            (a?.rejected ? " rejected" : "")
          }
          aria-live="polite"
        >
          {a ? (
            <>
              <div className="verdict-top">
                <div>
                  <small>
                    {reading?.kind.toUpperCase()} ·{" "}
                    {a.masked_reference || "No readable identifier"} · v
                    {reading?.version}
                  </small>
                  <h2>{t(verdictHeading)}</h2>
                </div>
                <span className={"verdict-chip " + verdictTone}>
                  <Icon
                    n={
                      verdictTone === "good"
                        ? "check"
                        : verdictTone === "rejected"
                          ? "alert"
                          : "inspect"
                    }
                    size={15}
                  />
                  {decisionChip}
                </span>
              </div>
              <p>{verdictMessage}</p>
              {a.discard_reasons && a.discard_reasons.length > 0 && (
                <div className="discard-panel" aria-label={t("Why this document was discarded")}>
                  <h3>
                    <Icon n="alert" size={14} />
                    {t("Why this document was discarded")}
                  </h3>
                  <ul className="discard-list">
                    {a.discard_reasons.map((r: DiscardReason, idx: number) => {
                      const changeIdx = changes.findIndex(
                        (ch) =>
                          ch.side === r.side &&
                          ((r.field && ch.key === r.field) ||
                            (r.region &&
                              ch.box[0] === r.region[0] &&
                              ch.box[1] === r.region[1])),
                      );
                      return (
                        <li key={`${r.code}-${r.side}-${r.field || idx}`} className={"discard-item sev-" + r.severity}>
                          <div className="discard-item-head">
                            <span className="reason-code-tag">{r.code}</span>
                            <span>
                              {t(r.side === "both" ? "Front & Back" : r.side === "back" ? "Back" : "Front")}
                              {r.field ? ` · ${readable(r.field)}` : ""}
                              <em className={"sev-pill " + r.severity}>{r.severity}</em>
                            </span>
                          </div>
                          <p>{r.message}</p>
                          <small>
                            <strong>{t("Next step:")}</strong> {r.remediation}
                          </small>
                          {changeIdx >= 0 ? (
                            <button
                              type="button"
                              className="link"
                              onClick={() => {
                                setSelected(changeIdx);
                                setSide(changes[changeIdx].side);
                                setLayer("");
                                setStage(0);
                                setFocus(undefined);
                                tamperRef.current?.scrollIntoView({
                                  block: "nearest",
                                  behavior: "smooth",
                                });
                              }}
                            >
                              <Icon n="eye" size={13} /> {t("Inspect region")}
                            </button>
                          ) : r.category === "portrait" ? (
                            <button
                              type="button"
                              className="link"
                              onClick={() =>
                                photoRef.current?.scrollIntoView({
                                  block: "nearest",
                                  behavior: "smooth",
                                })
                              }
                            >
                              <Icon n="eye" size={13} /> {t("Inspect portrait")}
                            </button>
                          ) : r.category === "ocr_qr_mismatch" && comparison ? (
                            <button
                              type="button"
                              className="link"
                              onClick={() =>
                                table.current?.scrollIntoView({
                                  block: "nearest",
                                  behavior: "smooth",
                                })
                              }
                            >
                              <Icon n="eye" size={13} /> {t("Show field comparison")}
                            </button>
                          ) : null}
                        </li>
                      );
                    })}
                  </ul>
                </div>
              )}
              <dl className="verdict-stats">
                <div>
                  <dt>Document</dt>
                  <dd>{reading?.kind === "pan" ? "PAN Card" : "Aadhaar Card"}</dd>
                </div>
                <div>
                  <dt>Altered regions</dt>
                  <dd>{a.altered_count ?? changes.length}</dd>
                </div>
                <div>
                  <dt>Evidence strength</dt>
                  <dd>{a.evidence_strength || (changes.length ? "Strong" : "Moderate")}</dd>
                </div>
                <div>
                  <dt>Duration</dt>
                  <dd>{a.duration_ms != null ? (a.duration_ms / 1000).toFixed(1) + " s" : "—"}</dd>
                </div>
              </dl>
              <ul className="verdict-checklist">
                {keyChecklist.map((entry) => (
                  <li key={entry.label} className={"chk-" + entry.status}>
                    <Icon
                      size={14}
                      n={
                        entry.status === "PASS"
                          ? "check"
                          : entry.status === "FAIL"
                            ? "alert"
                            : "minus"
                      }
                    />
                    <span>{entry.label}</span>
                  </li>
                ))}
              </ul>
              <div className="verdict-actions">
                {changes.length > 0 && (
                  <button
                    type="button"
                    className="btn"
                    onClick={() =>
                      tamperRef.current?.scrollIntoView({
                        block: "nearest",
                        behavior: "smooth",
                      })
                    }
                  >
                    <Icon n="inspect" size={15} /> View Tampering
                  </button>
                )}
                {comparison && (
                  <button
                    type="button"
                    className="btn"
                    onClick={() =>
                      table.current?.scrollIntoView({
                        block: "nearest",
                        behavior: "smooth",
                      })
                    }
                  >
                    <Icon n="layers" size={15} /> Comparison
                  </button>
                )}
                {caseId && (
                  <a
                    className="btn"
                    target="_blank"
                    rel="noreferrer"
                    href={
                      "/api/cases/" +
                      encodeURIComponent(caseId) +
                      "/report" +
                      (caseVersion ? "?version=" + caseVersion : "")
                    }
                  >
                    <Icon n="print" size={15} /> Report
                  </a>
                )}
              </div>
              <strong>
                {a.coverage}
                {a.duration_ms != null
                  ? " · " + (a.duration_ms / 1000).toFixed(1) + " s"
                  : ""}
              </strong>
            </>
          ) : (
            <>
              <h2>{t(names[(job?.stage || 1) - 1] || "Processing")}</h2>
              <p>{t("Local verification in progress")}</p>
              <button className="btn" onClick={cancel}>
                {t("Cancel Verification")}
              </button>
            </>
          )}
        </section>
      </div>
      <section className="surface timeline">
        <header>
          <h2>
            <Icon n="activity" />
            {t("Verification stages")}
          </h2>
        </header>
        {timeline.map(({ stage: n, title, status }) => {
          const checks = (a?.checks || job?.checks || []).filter(
            (c) => c.stage === n,
          );
          return (
            <div key={n} className={"step " + status}>
              <button
                className="step-title"
                aria-expanded={stage === n}
                onClick={() =>
                  stage === n
                    ? pick(0)
                    : pick(n, checks.find((c) => !!c.region) || checks[0])
                }
              >
                <span>{String(n).padStart(2, "0")}</span>
                <span>
                  {t(title)}
                  <small>
                    <Icon
                      size={13}
                      n={
                        status === "PASS"
                          ? "check"
                          : status === "processing"
                            ? "activity"
                            : status === "waiting"
                              ? "clock"
                              : status === "UNAVAILABLE"
                                ? "minus"
                                : "alert"
                      }
                    />
                    {t(states[status])}
                  </small>
                </span>
                <Icon n="chevronDown" size={15} />
              </button>
              {stage === n && (
                <div className="step-details">
                  {n === 13 && a && <p>{a.explanation}</p>}
                  {n === 10 && comparison && (
                    <button
                      className="link"
                      onClick={() =>
                        table.current?.scrollIntoView({ block: "nearest" })
                      }
                    >
                      {t("Show field comparison")}
                    </button>
                  )}
                  {checks.map((c) => (
                    <Details key={c.id} check={c} select={() => pick(n, c)} />
                  ))}
                  {!checks.length && (
                    <p>
                      {job
                        ? "Evidence is pending."
                        : "No measurements returned."}
                    </p>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </section>
    </section>
  );
}
