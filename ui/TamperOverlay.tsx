import { useState } from "react";
import type { Check, Comparison, Layer, ReviewValues } from "./api";
import { Icon } from "./Icon";
import { t as tr } from "./Preferences";

export type Change = {
  label: string;
  key: string;
  action?: string;
  reason_code?: string;
  box: number[];
  pixels?: number;
  explanation: string;
  ssim: number;
  ssim_min?: number;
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

export type CardMarkDetail = {
  label: string;
  value: string;
  alert?: boolean;
};

export type CardMark = {
  box: number[];
  number?: number;
  kind?: "finding" | "qr" | "portrait";
  badge?: string;
  label?: string;
  meta?: string;
  originalValue?: string;
  originalSource?: "reference" | "qr";
  details?: CardMarkDetail[];
  tone?: "alert" | "warn" | "good" | "info";
};

export type OriginalInfo = {
  text: string;
  source: "reference" | "qr";
};

export type RectBox = { x: number; y: number; w: number; h: number };

export type CalloutLayout = {
  callout: RectBox;
  sx: number;
  sy: number;
  tx: number;
  ty: number;
  headPoints: [number, number][];
  lineEndX: number;
  lineEndY: number;
};

export function arrowHeadPoints(
  sx: number,
  sy: number,
  tx: number,
  ty: number,
  headLen: number,
  headHalfW: number,
): { headPoints: [number, number][]; lineEndX: number; lineEndY: number } {
  const dx = tx - sx;
  const dy = ty - sy;
  const dist = Math.hypot(dx, dy);
  const ux = dist > 0.001 ? dx / dist : 0;
  const uy = dist > 0.001 ? dy / dist : 1;
  const nx = -uy;
  const ny = ux;
  return {
    lineEndX: tx - ux * headLen * 0.78,
    lineEndY: ty - uy * headLen * 0.78,
    headPoints: [
      [tx, ty],
      [tx - ux * headLen + nx * headHalfW, ty - uy * headLen + ny * headHalfW],
      [tx - ux * headLen - nx * headHalfW, ty - uy * headLen - ny * headHalfW],
    ],
  };
}

export function boxesOverlap(a: number[], b: number[]) {
  return a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
}

export function truncateLabel(text: string, max = 28) {
  const clean = text.trim();
  return clean.length > max ? clean.slice(0, max - 1).trimEnd() + "…" : clean;
}

export function originalPrefix(source?: "reference" | "qr") {
  return source === "qr" ? "QR" : "Original";
}

export function originalForChange(
  change: Edit,
  values?: ReviewValues,
  comparison?: Comparison[],
): OriginalInfo | undefined {
  if (change.key === "qr") {
    const mismatches = (comparison || []).filter((row) => row.outcome === "MISMATCH");
    const parts: string[] = [];
    if (mismatches.length) {
      parts.push(`Mismatch: ${mismatches.map((row) => row.label).join(", ")}`);
    } else if (values) {
      for (const [key, label] of [
        ["name", "Name"],
        ["dob", "DOB"],
        ["dob_or_doi", "DOB"],
        ["pan", "PAN"],
        ["last4", "ID"],
      ] as const) {
        const q = values[key]?.qr;
        if (q) {
          parts.push(`${label} ${q}`);
          if (parts.length >= 2) break;
        }
      }
    }
    if (change.portrait_conflict) {
      parts.push("QR portrait mismatch");
    }
    if (parts.length) {
      return { text: parts.join(" · "), source: "qr" };
    }
    return undefined;
  }
  if (!values) return undefined;
  const keysByField: Record<string, string[]> = {
    name: ["name", "name_other"],
    dob: ["dob", "dob_or_doi", "dob_other"],
    gender: ["gender", "gender_other"],
    last4: ["last4", "last4_other"],
    pan: ["pan"],
    parent_name: ["parent_name"],
    address: ["pincode"],
  };
  if (change.key === "details") {
    const overlapping = (comparison || []).filter(
      (row) => row.side === change.side && row.region && boxesOverlap(change.box, row.region),
    );
    const candidates = overlapping.length
      ? overlapping.map((row) => row.key)
      : ["name", "dob", "gender"];
    const parts: string[] = [];
    let usedRef = false;
    let usedQr = false;
    for (const key of candidates) {
      const pair = values[key];
      if (pair?.reference && (overlapping.length || pair.reference !== pair.ocr)) {
        parts.push(pair.reference);
        usedRef = true;
      } else if (pair?.qr && (overlapping.length || pair.qr !== pair.ocr)) {
        parts.push(pair.qr);
        usedQr = true;
      }
    }
    if (parts.length) {
      return {
        text: [...new Set(parts)].join(" · "),
        source: usedQr && !usedRef ? "qr" : "reference",
      };
    }
    return undefined;
  }
  const candidates = keysByField[change.key] || [];
  for (const key of candidates) {
    const pair = values[key];
    if (pair?.reference) {
      return {
        text: change.key === "address" ? `PIN ${pair.reference}` : pair.reference,
        source: "reference",
      };
    }
  }
  for (const key of candidates) {
    const pair = values[key];
    if (pair?.qr) {
      return {
        text: change.key === "address" ? `PIN ${pair.qr}` : pair.qr,
        source: "qr",
      };
    }
  }
  return undefined;
}

function overlapArea(a: RectBox, b: RectBox) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  return ix * iy;
}

const clampVal = (v: number, lo: number, hi: number) =>
  hi < lo ? lo : Math.max(lo, Math.min(hi, v));

export function placeCallout(
  box: number[],
  cw: number,
  ch: number,
  bounds: RectBox,
  u: number,
  avoidBoxes: RectBox[],
  avoidCallouts: RectBox[],
): CalloutLayout {
  const [l, t, r, b] = box;
  const bcx = (l + r) / 2;
  const bcy = (t + b) / 2;
  const minX = bounds.x;
  const minY = bounds.y;
  const maxX = bounds.x + bounds.w - cw;
  const maxY = bounds.y + bounds.h - ch;
  const cornerPad = Math.min(10 * u, cw * 0.25);
  const cornerPadY = Math.min(6 * u, ch * 0.25);

  const computeArrow = (rect: RectBox): CalloutLayout => {
    let sx = rect.x + rect.w / 2;
    let sy = rect.y + rect.h / 2;
    let tx = bcx;
    let ty = bcy;
    if (rect.y + rect.h <= t) {
      sy = rect.y + rect.h;
      sx = clampVal(bcx, rect.x + cornerPad, rect.x + rect.w - cornerPad);
      tx = clampVal(sx, l, r);
      ty = t - 1.5 * u;
    } else if (rect.y >= b) {
      sy = rect.y;
      sx = clampVal(bcx, rect.x + cornerPad, rect.x + rect.w - cornerPad);
      tx = clampVal(sx, l, r);
      ty = b + 1.5 * u;
    } else if (rect.x >= r) {
      sx = rect.x;
      sy = clampVal(bcy, rect.y + cornerPadY, rect.y + rect.h - cornerPadY);
      tx = r + 1.5 * u;
      ty = clampVal(sy, t, b);
    } else if (rect.x + rect.w <= l) {
      sx = rect.x + rect.w;
      sy = clampVal(bcy, rect.y + cornerPadY, rect.y + rect.h - cornerPadY);
      tx = l - 1.5 * u;
      ty = clampVal(sy, t, b);
    } else {
      sy = rect.y + rect.h;
      tx = clampVal(sx, l, r);
      ty = t;
    }
    const dx = tx - sx;
    const dy = ty - sy;
    const dist = Math.hypot(dx, dy);
    const headLen = Math.min(11 * u, Math.max(4 * u, dist * 0.6));
    const headHalfW = Math.min(3.2 * u, headLen * 0.34);
    const { lineEndX, lineEndY, headPoints } = arrowHeadPoints(
      sx,
      sy,
      tx,
      ty,
      headLen,
      headHalfW,
    );
    return {
      callout: rect,
      sx,
      sy,
      tx,
      ty,
      lineEndX,
      lineEndY,
      headPoints,
    };
  };

  let best: CalloutLayout | undefined;
  let bestScore = Infinity;
  for (const gap of [22 * u, 13 * u]) {
    const candidates: { x: number; y: number; bias: number }[] = [
      { x: bcx - cw / 2, y: t - ch - gap, bias: 0 },
      { x: l, y: t - ch - gap, bias: 2 },
      { x: r - cw, y: t - ch - gap, bias: 2 },
      { x: bcx - cw / 2, y: b + gap, bias: 4 },
      { x: l, y: b + gap, bias: 6 },
      { x: r - cw, y: b + gap, bias: 6 },
      { x: r + gap, y: bcy - ch / 2, bias: 8 },
      { x: l - cw - gap, y: bcy - ch / 2, bias: 8 },
      { x: r + gap, y: t, bias: 10 },
      { x: l - cw - gap, y: t, bias: 10 },
      { x: r + gap, y: b - ch, bias: 10 },
      { x: l - cw - gap, y: b - ch, bias: 10 },
    ];
    for (const c of candidates) {
      const rect: RectBox = {
        x: clampVal(c.x, minX, maxX),
        y: clampVal(c.y, minY, maxY),
        w: cw,
        h: ch,
      };
      const boxOverlap = avoidBoxes.reduce((sum, other) => sum + overlapArea(rect, other), 0);
      const calloutOverlap = avoidCallouts.reduce((sum, other) => sum + overlapArea(rect, other), 0);
      const layout = computeArrow(rect);
      const dist = Math.hypot(layout.tx - layout.sx, layout.ty - layout.sy);
      const shortPenalty = dist < 11 * u ? (11 * u - dist) * 60 : 0;
      const score =
        boxOverlap * 100 +
        calloutOverlap * 80 +
        shortPenalty +
        c.bias * u +
        dist * 0.12;
      if (score < bestScore) {
        bestScore = score;
        best = layout;
      }
    }
  }
  return best || computeArrow({ x: clampVal(l, minX, maxX), y: clampVal(t - ch - 18 * u, minY, maxY), w: cw, h: ch });
}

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
  values,
  comparison,
}: {
  items: Edit[];
  front?: string;
  back?: string;
  layers: Layer[];
  select: (i: number) => void;
  selected: number;
  values?: ReviewValues;
  comparison?: Comparison[];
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
  const centerY = (t + b) / 2;
  const fromAbove = centerY < h * 0.56;
  const severity = (item.severity || "high").toLowerCase();
  const activeOriginal = originalForChange(item, values, comparison);
  const sideItems = items.filter((x) => x.side === side);
  const placedAnnotations = (() => {
    const avoidBoxes: RectBox[] = sideItems.map((x) => ({
      x: x.box[0],
      y: x.box[1],
      w: x.box[2] - x.box[0],
      h: x.box[3] - x.box[1],
    }));
    const avoidCallouts: RectBox[] = [];
    const bounds: RectBox = { x: -22 * u, y: -24 * u, w: w + 44 * u, h: h + 48 * u };
    return sideItems.map((x) => {
      const orig = originalForChange(x, values, comparison);
      const badgeText = `#${x.number}`;
      const bodyText = orig
        ? `${originalPrefix(orig.source)}: ${truncateLabel(orig.text, 26)}`
        : x.label;
      const badgeW = Math.max(22 * u, (badgeText.length * 6.5 + 9) * u);
      const bodyW = Math.max(36 * u, (bodyText.length * 6.2 + 14) * u);
      const cw = Math.min(w * 0.78, badgeW + bodyW + 6 * u);
      const ch = 20 * u;
      const layout = placeCallout(x.box, cw, ch, bounds, u, avoidBoxes, avoidCallouts);
      avoidCallouts.push(layout.callout);
      return { item: x, orig, badgeText, bodyText, badgeW, layout };
    });
  })();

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
    <section className="surface alteration" aria-label={"SSIM review regions"}>
      <header>
        <h2>
          <Icon n="inspect" />
          Visual differences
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
                  fill="#ffc067"
                  fillOpacity={0.22}
                  stroke="#ffc067"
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

                </div>
              </div>
              {activeOriginal && (
                <div className="callout-original">
                  <small>{originalPrefix(activeOriginal.source)} value:</small>{" "}
                  <strong>{activeOriginal.text}</strong>
                </div>
              )}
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
                placedAnnotations.map(({ item: x }) => {
                  const [a, b0, c, d] = x.box;
                  const active = item.number === x.number;
                  return (
                    <g
                      key={"box-" + x.number}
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
                        fill="#ffc067"
                        fillOpacity={active ? 0.28 : 0.14}
                        stroke={active ? "#ffc067" : "#f6cf94"}
                        strokeWidth={u * (active ? 3.8 : 2.2)}
                        strokeDasharray={9 * u + " " + 5 * u}
                      />
                    </g>
                  );
                })}
              {!rasterMode &&
                placedAnnotations.map(({ item: x, badgeText, bodyText, badgeW, layout }) => {
                  const active = item.number === x.number;
                  const { callout, sx, sy, lineEndX, lineEndY, headPoints } = layout;
                  const accent = active ? "#ffc067" : "#f6cf94";
                  const pointsStr = headPoints.map((pt) => pt.join(",")).join(" ");
                  const textX = callout.x + badgeW + 6 * u;
                  const textY = callout.y + callout.h / 2 + 3.4 * u;
                  return (
                    <g
                      key={"callout-" + x.number}
                      onClick={() => {
                        select(x.number - 1);
                        setZoom(true);
                      }}
                      className={"annotation" + (active ? " active" : "")}
                    >
                      <line
                        x1={sx}
                        y1={sy}
                        x2={lineEndX}
                        y2={lineEndY}
                        stroke="#041321"
                        strokeWidth={u * 4.2}
                        strokeLinecap="round"
                      />
                      <line
                        x1={sx}
                        y1={sy}
                        x2={lineEndX}
                        y2={lineEndY}
                        stroke={accent}
                        strokeWidth={u * (active ? 2.4 : 1.8)}
                        strokeLinecap="round"
                      />
                      <polygon
                        points={pointsStr}
                        fill={accent}
                        stroke="#041321"
                        strokeWidth={u * 0.9}
                        strokeLinejoin="round"
                      />
                      <rect
                        x={callout.x}
                        y={callout.y}
                        width={callout.w}
                        height={callout.h}
                        rx={4 * u}
                        fill={active ? "#071628" : "#0b2236"}
                        fillOpacity={0.94}
                        stroke={accent}
                        strokeWidth={u * (active ? 1.8 : 1.2)}
                      />
                      <rect
                        x={callout.x + 1.5 * u}
                        y={callout.y + 1.5 * u}
                        width={badgeW}
                        height={callout.h - 3 * u}
                        rx={3 * u}
                        fill={active ? "#c81e2f" : "#905410"}
                      />
                      <text
                        x={callout.x + 1.5 * u + badgeW / 2}
                        y={textY}
                        fill="#fff"
                        textAnchor="middle"
                        fontSize={10 * u}
                        fontWeight="bold"
                      >
                        {badgeText}
                      </text>
                      <text
                        x={textX}
                        y={textY}
                        fill="#fff"
                        textAnchor="start"
                        fontSize={9.6 * u}
                        fontWeight={active ? "600" : "500"}
                      >
                        {bodyText}
                      </text>
                    </g>
                  );
                })}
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
          {item.ssim_min != null ? ` · Minimum SSIM ${item.ssim_min.toFixed(3)}` : ""}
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
