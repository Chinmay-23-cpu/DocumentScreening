import { useState } from "react";
import type { Check, Layer } from "./api";
import { Icon } from "./Icon";
import { t as tr } from "./Preferences";
export { PhotoComparison } from "./PhotoComparison";

export type Change = {
  label: string;
  key: string;
  action?: string;
  reason_code?: string;
  box: number[];
  pixels?: number;
  explanation: string;
  ssim: number;
  severity?: string;
  methods?: string[];
  edge_delta?: number;
  stroke_delta?: number;
  noise_delta?: number;
  repeated_patch?: boolean;
  shift?: { dx: number; dy: number; match: number };
  ocr_qr_conflict?: boolean;
  portrait_conflict?: boolean;
  before: { edges: number; stroke_px: number; noise?: number };
  after: { edges: number; stroke_px: number; noise?: number };
};
type Side = { width: number; height: number; changes: Change[] };
export function edits(checks: Check[]) {
  return checks
    .filter((c) => c.stage === 12 && c.measurement.mode === "local_original")
    .flatMap((c) => {
      const m = c.measurement as unknown as Side;
      return (m.changes || []).map((item) => ({
        ...item,
        side: c.side,
        width: m.width,
        height: m.height,
      }));
    })
    .map((item, index) => ({ ...item, number: index + 1 }));
}
export type Edit = ReturnType<typeof edits>[number];

type ViewMode =
  | "annotated"
  | "compare"
  | "heatmap"
  | "diff_mask"
  | "contours"
  | "reference_boxes"
  | "diff_black"
  | "threshold_otsu";

export function TamperOverlay({
  items,
  front,
  back,
  layers,
  select,
  selected,
}: {
  items: Edit[];
  front?: string;
  back?: string;
  layers: Layer[];
  select: (i: number) => void;
  selected: number;
}) {
  const [zoom, setZoom] = useState(false);
  const [mode, setMode] = useState<ViewMode>("annotated");
  const item = items[selected] || items[0];
  if (!item) return null;

  const {
    width: w,
    height: h,
    side,
    box: [l, t, r, b],
  } = item;
  const sideCounts = {
    front: items.filter((x) => x.side === "front").length,
    back: items.filter((x) => x.side === "back").length,
  };
  const uploadedSrc = side === "front" ? front : back;
  const findLayer = (id: string) =>
    layers.find((x) => x.side === side && x.id === id)?.src;
  const refSrc = findLayer("reference");
  const heatSrc = findLayer("heatmap");
  const maskSrc = findLayer("diff_mask");
  const contourSrc = findLayer("contours");
  const refBoxesSrc = findLayer("reference_boxes");
  const diffBlackSrc = findLayer("diff_black");
  const otsuSrc = findLayer("threshold_otsu");
  const activeSrc =
    mode === "heatmap" && heatSrc
      ? heatSrc
      : mode === "diff_mask" && maskSrc
        ? maskSrc
        : mode === "contours" && contourSrc
          ? contourSrc
          : mode === "reference_boxes" && refBoxesSrc
            ? refBoxesSrc
            : mode === "diff_black" && diffBlackSrc
              ? diffBlackSrc
              : mode === "threshold_otsu" && otsuSrc
                ? otsuSrc
                : uploadedSrc;
  const rasterMode =
    mode === "contours" ||
    mode === "reference_boxes" ||
    mode === "diff_black" ||
    mode === "threshold_otsu";

  const pad = Math.max(w * 0.02, (b - t) * 0.14);
  const crop = [
    Math.max(0, l - pad),
    Math.max(0, t - pad),
    Math.min(w, r - l + 2 * pad),
    Math.min(h, b - t + 2 * pad),
  ].join(" ");
  const u = w / 640;
  const mid = (l + r) / 2;
  const centerY = (t + b) / 2;
  const fromAbove = centerY < h * 0.56;
  const target = fromAbove ? t : b;
  const start = fromAbove ? -16 * u : h + 16 * u;
  const dy = fromAbove ? 1 : -1;
  const severity = (item.severity || "high").toLowerCase();

  const headingAction =
    item.action === "Removed"
      ? "MISSING / REMOVED"
      : item.action === "Moved"
        ? "MOVED"
        : item.action === "Relocated element"
          ? "RELOCATED"
          : item.action === "Shifted"
            ? "SHIFTED"
            : "ALTERED";

  function switchSide(next: "front" | "back") {
    const idx = items.findIndex((x) => x.side === next);
    if (idx >= 0) select(idx);
  }

  return (
    <section className="surface alteration" aria-label={tr("Tampering locations")}>
      <header>
        <h2>
          <Icon n="inspect" />
          {tr("Detected tampering")}
        </h2>
        <div className="tamper-toolbar">
          {sideCounts.front > 0 && sideCounts.back > 0 && (
            <div className="seg-group" role="group" aria-label="Document side">
              {(["front", "back"] as const).map((s) => (
                <button
                  key={s}
                  type="button"
                  aria-pressed={side === s}
                  onClick={() => switchSide(s)}
                >
                  {tr(s === "front" ? "Front" : "Back")} ({sideCounts[s]})
                </button>
              ))}
            </div>
          )}
          <div className="seg-group" role="group" aria-label="Overlay mode">
            <button
              type="button"
              aria-pressed={mode === "annotated"}
              onClick={() => setMode("annotated")}
            >
              {tr("Boxes")}
            </button>
            {refSrc && uploadedSrc && (
              <button
                type="button"
                aria-pressed={mode === "compare"}
                onClick={() => setMode("compare")}
              >
                {tr("Original vs Upload")}
              </button>
            )}
            {heatSrc && (
              <button
                type="button"
                aria-pressed={mode === "heatmap"}
                onClick={() => setMode("heatmap")}
              >
                {tr("Heatmap")}
              </button>
            )}
            {maskSrc && (
              <button
                type="button"
                aria-pressed={mode === "diff_mask"}
                onClick={() => setMode("diff_mask")}
              >
                {tr("Diff mask")}
              </button>
            )}
            {contourSrc && (
              <button
                type="button"
                aria-pressed={mode === "contours"}
                onClick={() => setMode("contours")}
              >
                {tr("Contours")}
              </button>
            )}
            {refBoxesSrc && (
              <button
                type="button"
                aria-pressed={mode === "reference_boxes"}
                onClick={() => setMode("reference_boxes")}
              >
                {tr("Ref boxes")}
              </button>
            )}
            {diffBlackSrc && (
              <button
                type="button"
                aria-pressed={mode === "diff_black"}
                onClick={() => setMode("diff_black")}
              >
                {tr("Diff (black)")}
              </button>
            )}
            {otsuSrc && (
              <button
                type="button"
                aria-pressed={mode === "threshold_otsu"}
                onClick={() => setMode("threshold_otsu")}
              >
                {tr("Otsu mask")}
              </button>
            )}
          </div>
          <span>
            {tr(side === "back" ? "Back" : "Front")} · {selected + 1} of {items.length}
          </span>
        </div>
      </header>
      <div className="forensic-map">
        {mode === "compare" && refSrc && uploadedSrc ? (
          <div className="split-compare">
            <figure>
              <figcaption>{tr("Local original")}</figcaption>
              <svg viewBox={`0 0 ${w} ${h}`}>
                <image href={refSrc} width={w} height={h} preserveAspectRatio="none" />
                <rect
                  x={l}
                  y={t}
                  width={r - l}
                  height={b - t}
                  fill="none"
                  stroke="#38bdf8"
                  strokeWidth={u * 3}
                  strokeDasharray={`${8 * u} ${4 * u}`}
                />
              </svg>
            </figure>
            <figure>
              <figcaption>{tr("Uploaded document")}</figcaption>
              <svg viewBox={`0 0 ${w} ${h}`}>
                <image href={uploadedSrc} width={w} height={h} preserveAspectRatio="none" />
                <rect
                  x={l}
                  y={t}
                  width={r - l}
                  height={b - t}
                  fill="#ff4747"
                  fillOpacity={0.22}
                  stroke="#ff4343"
                  strokeWidth={u * 3.5}
                  strokeDasharray={`${8 * u} ${4 * u}`}
                />
              </svg>
            </figure>
          </div>
        ) : (
          <>
            <div
              className={"edit-callout severity-" + severity}
              style={{ order: fromAbove ? 0 : 2 }}
            >
              <div className="callout-head">
                <b>
                  ⚠ #{item.number} {headingAction} {item.label.toUpperCase()}
                </b>
                <div className="callout-pills">
                  {item.reason_code && (
                    <span className="reason-code-tag">{item.reason_code}</span>
                  )}
                  <span className={"sev-pill " + severity}>{severity}</span>
                </div>
              </div>
              <span>{item.explanation}</span>
              {item.methods && item.methods.length > 0 && (
                <div className="method-tags">
                  {item.methods.map((m) => (
                    <span key={m}>{m}</span>
                  ))}
                </div>
              )}
            </div>
            <svg
              viewBox={[-28 * u, -30 * u, w + 56 * u, h + 60 * u].join(" ")}
              role="img"
              aria-label={"Highlighted " + side + " document"}
              style={{ order: 1 }}
            >
              <rect
                width={w}
                height={h}
                fill="#19344a"
                stroke="#56738a"
                rx={6 * u}
              />
              {activeSrc ? (
                <image
                  href={activeSrc}
                  width={w}
                  height={h}
                  preserveAspectRatio="none"
                />
              ) : (
                <text
                  x={w / 2}
                  y={h / 2}
                  fill="#90afc3"
                  textAnchor="middle"
                  fontSize={15 * u}
                >
                  Saved location map
                </text>
              )}
              {!rasterMode &&
                items
                  .filter((x) => x.side === side)
                  .map((x) => {
                    const [a, b0, c, d] = x.box;
                    const active = item.number === x.number;
                    // Place badge pill above box (or below if near top edge), clamped horizontally.
                    const bw = 28 * u;
                    const bh = 20 * u;
                    const bx = Math.max(bw / 2, Math.min(w - bw / 2, a + bw / 2));
                    const by =
                      b0 > bh + 4 * u
                        ? b0 - bh / 2 - 2 * u
                        : d + bh + 4 * u < h
                          ? d + bh / 2 + 2 * u
                          : b0 + bh / 2 + 2 * u;
                    return (
                      <g
                        key={x.number}
                        onClick={() => {
                          select(x.number - 1);
                          setZoom(true);
                        }}
                        className={"annotation" + (active ? " active" : "")}
                      >
                        <rect
                          x={a}
                          y={b0}
                          width={c - a}
                          height={d - b0}
                          fill="#ff3b3b"
                          fillOpacity={active ? 0.28 : 0.14}
                          stroke={active ? "#ff3b3b" : "#ff8080"}
                          strokeWidth={u * (active ? 4 : 2.2)}
                          strokeDasharray={9 * u + " " + 5 * u}
                        />
                        <rect
                          x={bx - bw / 2}
                          y={by - bh / 2}
                          width={bw}
                          height={bh}
                          rx={4 * u}
                          fill={active ? "#c81e2f" : "#ffd1cd"}
                          stroke={active ? "#fff" : "#a71c28"}
                          strokeWidth={u * 1}
                        />
                        <text
                          x={bx}
                          y={by + 4 * u}
                          fill={active ? "#fff" : "#4a0a12"}
                          textAnchor="middle"
                          fontSize={12 * u}
                          fontWeight="bold"
                        >
                          #{x.number}
                        </text>
                      </g>
                    );
                  })}
              {!rasterMode && (
                <path
                  d={`M ${w / 2} ${fromAbove ? -30 * u : h + 30 * u} L ${mid} ${start} V ${target - dy * 4 * u} m ${-8 * u} ${-dy * 10 * u} l ${8 * u} ${dy * 10 * u} l ${8 * u} ${-dy * 10 * u}`}
                  fill="none"
                  stroke="#ff5c57"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={3.2 * u}
                />
              )}
            </svg>
          </>
        )}
      </div>
      <div className="change-list">
        {items.map((e, i) => (
          <button
            key={e.number}
            aria-pressed={item.number === e.number}
            onClick={() => {
              select(i);
              setZoom(true);
            }}
          >
            #{e.number} {e.label} · {e.side}
          </button>
        ))}
      </div>
      <div className="region-summary">
        <span>
          Regional SSIM {item.ssim.toFixed(3)} · Edge pixels {item.before.edges}{" "}
          → {item.after.edges}
          {item.before.noise != null && item.after.noise != null
            ? ` · Noise ${item.before.noise} → ${item.after.noise}`
            : ""}
          {item.before.stroke_px != null && item.after.stroke_px != null
            ? ` · Stroke ${item.before.stroke_px} → ${item.after.stroke_px} px`
            : ""}
        </span>
        {uploadedSrc && refSrc && (
          <button
            type="button"
            className="link"
            aria-expanded={zoom}
            onClick={() => setZoom(!zoom)}
          >
            {zoom ? "Hide close-up" : "Compare close-up"}
          </button>
        )}
      </div>
      {zoom && uploadedSrc && refSrc && (
        <div className="close-up">
          {[refSrc, uploadedSrc].map((url, i) => (
            <figure key={i}>
              <figcaption>
                {i ? "Uploaded region" : "Local original"}
              </figcaption>
              <svg viewBox={crop}>
                <image href={url} width={w} height={h} preserveAspectRatio="none" />
              </svg>
            </figure>
          ))}
        </div>
      )}
    </section>
  );
}
