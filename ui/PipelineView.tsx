import { useEffect, useMemo, useState } from "react";
import { Icon } from "./Icon";

export type ExtractedField = {
  value?: string | number | boolean | null;
  conf?: number | null;
  reason_code?: string | null;
};

export type BlurImageCheck = {
  label: string;
  laplacian_var: number;
  threshold: number;
  is_blurry: boolean;
  status: "BLURRY" | "SHARP" | string;
  message: string;
};

export type BlurCheckSummary = {
  is_blurry: boolean;
  prompt_reupload: boolean;
  threshold: number;
  images: BlurImageCheck[];
  message: string;
};

export type ProcessingLayer = {
  id: string;
  stage: "ocr" | "ssim" | string;
  label: string;
  description: string;
  src: string;
};

export type PanQrInfo = {
  status?: string | null;
  version?: string | null;
  overall?: string | null;
  summary?: string | null;
  signature_verified?: boolean | null;
  decoder?: string | null;
  variant?: string | null;
  fields?: Record<string, string | null>;
  field_comparison?: Record<
    string,
    { ocr?: string | null; qr?: string | null; status?: string; score?: number | null; ocr_bbox?: number[] | null }
  >;
  mismatched_fields?: Array<{
    field: string;
    ocr?: string | null;
    qr?: string | null;
    score?: number | null;
    ocr_bbox?: number[] | null;
  }>;
};

export type PanPhotoInfo = {
  card_photo_bbox?: number[] | null;
  qr_photo_available?: boolean;
  qr_photo_size?: number[] | null;
  face_match?: {
    status?: string;
    combined?: number | null;
    score_adaface?: number | null;
    score_arcface?: number | null;
    quality_flags?: string[];
    card_photo?: string | null;
    qr_photo?: string | null;
    qr_photo_size?: number[] | null;
  } | null;
  face_match_reason?: string | null;
};

export type ScreenStageResult = {
  pipeline: string[];
  doc_type: string;
  stage_1_ocr: {
    source?: string;
    duration_ms?: number;
    ocr?: Record<string, string | null> | null;
    qr?: Record<string, string | null> | PanQrInfo | null;
    photo?: PanPhotoInfo | null;
    signature_bbox?: number[] | null;
    fields?: Record<string, ExtractedField>;
    validation?: Record<string, unknown>;
    blur_check?: BlurCheckSummary;
    match?: {
      overall?: string;
      qr_decoded?: boolean;
      qr_format?: string | null;
      qr_source?: string | null;
      reason?: string | null;
      fields?: Record<
        string,
        { ocr?: string | null; qr?: string | null; status?: string; score?: number | null }
      >;
    };
    photo_match?: {
      status?: string;
      combined?: number | null;
      score_adaface?: number | null;
      score_arcface?: number | null;
      quality_flags?: string[];
      card_photo?: string | null;
      qr_photo?: string | null;
    };
    warnings?: string[];
  };
  stage_2_ssim: {
    mode: string;
    duration_ms?: number;
    mean_ssim?: number | null;
    diff_regions?: number[][];
    diff_preview?: string | null;
    boxes_preview?: string | null;
    reference_preview?: string | null;
    note?: string;
  };
  layers?: ProcessingLayer[];
};

type Props = {
  result: ScreenStageResult;
  onUploadAnother: () => void;
};

const VALIDATION_LABELS: Record<string, string> = {
  uid_format_ok: "Aadhaar 12-Digit Format",
  uid_first_digit_ok: "First Digit (2–9 Rule)",
  uid_verhoeff_ok: "Verhoeff Checksum",
  last4_ok: "Last 4 Digits",
  dob_valid: "DOB / Year Valid",
  gender_valid: "Gender Value Valid",
  pan_format_ok: "PAN Format (AAAAA9999A)",
  entity_type_valid: "Entity Code (4th Char)",
  name_initial_match: "Surname Initial (5th Char)",
};

function formatFieldLabel(key: string): string {
  return (
    VALIDATION_LABELS[key] ??
    key.replaceAll("_", " ").replace(/\b\w/g, (ch) => ch.toUpperCase())
  );
}

function statusBadgeClass(status?: string | null): string {
  const s = (status || "").toUpperCase();
  if (
    s === "MATCH" ||
    s === "ALL_MATCH" ||
    s === "SHARP" ||
    s === "PASS" ||
    s === "SAME_PERSON_LIKELY"
  ) {
    return "good";
  }
  if (s === "MISMATCH" || s === "BLURRY" || s === "FAIL" || s === "DIFFERENT_PERSON_LIKELY") {
    return "danger";
  }
  return "warn";
}

function buildFallbackLayers(result: ScreenStageResult): ProcessingLayer[] {
  const out: ProcessingLayer[] = [];
  if (result.stage_1_ocr.photo_match?.card_photo) {
    out.push({
      id: "card_photo",
      stage: "ocr",
      label: "Card Portrait",
      description: "Face portrait cropped from the printed identity card.",
      src: result.stage_1_ocr.photo_match.card_photo,
    });
  }
  if (result.stage_1_ocr.photo_match?.qr_photo) {
    out.push({
      id: "qr_photo",
      stage: "ocr",
      label: "QR Portrait",
      description: "Embedded portrait extracted from the Aadhaar Secure QR payload.",
      src: result.stage_1_ocr.photo_match.qr_photo,
    });
  }
  if (result.stage_2_ssim.reference_preview) {
    out.push({
      id: "ssim_reference",
      stage: "ssim",
      label: "SSIM Clean Reference",
      description: "Clean layout reference used by Stage 2 SSIM.",
      src: result.stage_2_ssim.reference_preview,
    });
  }
  if (result.stage_2_ssim.diff_preview) {
    out.push({
      id: "ssim_diff",
      stage: "ssim",
      label: "SSIM Difference Map",
      description: "Stage 2 SSIM similarity map (white = matching, dark = difference).",
      src: result.stage_2_ssim.diff_preview,
    });
  }
  if (result.stage_2_ssim.boxes_preview) {
    out.push({
      id: "ssim_boxes",
      stage: "ssim",
      label: "SSIM Diff Boxes",
      description: "Stage 2 detected difference bounding boxes overlaid on the card.",
      src: result.stage_2_ssim.boxes_preview,
    });
  }
  return out;
}

export function PipelineView({ result, onUploadAnother }: Props) {
  const layers = useMemo<ProcessingLayer[]>(() => {
    if (result.layers && result.layers.length > 0) return result.layers;
    return buildFallbackLayers(result);
  }, [result]);

  const blurCheck = result.stage_1_ocr.blur_check;
  const isBlurry = Boolean(blurCheck?.is_blurry);

  const defaultLayerId = useMemo(() => {
    if (isBlurry) {
      const blurLayer = layers.find((l) => l.id === "blur_map");
      if (blurLayer) return blurLayer.id;
    }
    return layers[0]?.id ?? "";
  }, [isBlurry, layers]);

  const [activeStage, setActiveStage] = useState<"ocr" | "ssim">("ocr");
  const [selectedLayerId, setSelectedLayerId] = useState<string>(defaultLayerId);
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    setSelectedLayerId(defaultLayerId);
    setActiveStage("ocr");
    setZoom(1);
  }, [defaultLayerId]);

  const selectedLayer = useMemo(
    () => layers.find((l) => l.id === selectedLayerId) ?? layers[0] ?? null,
    [layers, selectedLayerId]
  );

  const ocrLayers = layers.filter((l) => l.stage !== "ssim");
  const ssimLayers = layers.filter((l) => l.stage === "ssim");

  const validationEntries = result.stage_1_ocr.validation
    ? Object.entries(result.stage_1_ocr.validation).filter(
        ([, v]) => typeof v === "boolean" || (typeof v === "string" && v.length > 0)
      )
    : [];
  const boolValidations = validationEntries.filter(([, v]) => typeof v === "boolean");
  const SOFT_SIGNALS = new Set(["pan_char5_matches_name"]);
  const failedStandards = boolValidations.filter(
    ([k, v]) => v === false && !SOFT_SIGNALS.has(k)
  ).length;

  const isAadhaar =
    result.doc_type.toUpperCase() === "AADHAAR" || Boolean(result.stage_1_ocr.ocr);
  const isPan = result.doc_type.toUpperCase() === "PAN";
  const ocrFieldsMap = result.stage_1_ocr.ocr ?? null;
  const qrFieldsMap = isAadhaar ? ((result.stage_1_ocr.qr as Record<string, string | null> | null) ?? null) : null;
  const panQr = !isAadhaar ? ((result.stage_1_ocr.qr as PanQrInfo | null) ?? null) : null;
  const matchFields = result.stage_1_ocr.match?.fields ?? {};
  const panFields = result.stage_1_ocr.fields
    ? Object.entries(result.stage_1_ocr.fields)
    : [];

  const qrRows = ["name", "dob", "gender", "last4"].map((key) => {
    const m = matchFields[key];
    return {
      key,
      ocr: m?.ocr ?? ocrFieldsMap?.[key] ?? null,
      qr: m?.qr ?? qrFieldsMap?.[key] ?? null,
      status: m?.status ?? (qrFieldsMap ? (ocrFieldsMap?.[key] === qrFieldsMap?.[key] ? "MATCH" : "MISMATCH") : "QR_UNAVAILABLE"),
      score: typeof m?.score === "number" ? m.score : null,
    };
  });

  const panQrFields = panQr?.fields ?? {};
  const panQrComp = panQr?.field_comparison ?? {};
  const panQrRows = [
    { key: "pan", label: "PAN", ocrKey: "pan_number" },
    { key: "name", label: "NAME", ocrKey: "name" },
    { key: "parent_name", label: "PARENT NAME", ocrKey: "parent_name" },
    { key: "dob_or_doi", label: "DOB / DOI", ocrKey: "dob" },
  ].map(({ key, label, ocrKey }) => {
    const comp = panQrComp[key];
    const ocrFieldVal =
      result.stage_1_ocr.fields?.[ocrKey]?.value ??
      (ocrKey === "parent_name" ? result.stage_1_ocr.fields?.father_name?.value : undefined);
    return {
      key,
      label,
      ocr: comp?.ocr ?? (ocrFieldVal != null && ocrFieldVal !== "" ? String(ocrFieldVal) : null),
      qr: comp?.qr ?? panQrFields[key] ?? null,
      status: comp?.status ?? (panQrFields[key] ? "QR_ONLY" : "MISSING"),
      score: typeof comp?.score === "number" ? comp.score : null,
    };
  });

  const mismatchedQrFields = isAadhaar
    ? qrRows
        .filter((r) => (r.status || "").toUpperCase() === "MISMATCH")
        .map((r) => r.key.toUpperCase())
    : panQrRows
        .filter((r) => (r.status || "").toUpperCase() === "MISMATCH")
        .map((r) => r.label);
  const failedStandardLabels = boolValidations
    .filter(([k, v]) => v === false && !SOFT_SIGNALS.has(k))
    .map(([k]) => formatFieldLabel(k));
  const activePhotoMatch = result.stage_1_ocr.photo_match ?? result.stage_1_ocr.photo?.face_match ?? null;
  const faceStatus = (activePhotoMatch?.status || "").toUpperCase();
  const faceMismatch = faceStatus === "DIFFERENT_PERSON_LIKELY";
  const qrOverall = isAadhaar
    ? (result.stage_1_ocr.match?.overall || "").toUpperCase()
    : (panQr?.overall || panQr?.status || "").toUpperCase();
  const qrHasMismatch = qrOverall === "MISMATCH" || mismatchedQrFields.length > 0;
  const panSigInvalid = isPan && panQr?.signature_verified === false;

  const tamperReasons: string[] = [];
  if (panSigInvalid) {
    tamperReasons.push("SIGNATURE_INVALID: PAN QR cryptographic signature verification failed.");
  }
  if (qrHasMismatch) {
    tamperReasons.push(
      mismatchedQrFields.length > 0
        ? `QR code data does not match the printed card (${mismatchedQrFields.join(", ")}).`
        : "QR code data does not match the printed card."
    );
  }
  if (faceMismatch) {
    tamperReasons.push("Face portrait on the card does not match the portrait inside the QR code.");
  }
  if (failedStandardLabels.length > 0) {
    tamperReasons.push(`Failed ${result.doc_type || "document"} standards: ${failedStandardLabels.join(", ")}.`);
  }

  let verdict: {
    kind: "valid" | "tampered" | "blurry" | "unverified";
    pill: string;
    title: string;
    summary: string;
    reasons: string[];
  };
  if (isBlurry) {
    verdict = {
      kind: "blurry",
      pill: "BLURRY PHOTO",
      title: "REUPLOAD REQUIRED — BLURRY PHOTO",
      summary: blurCheck?.message || "Image sharpness is too low for reliable OCR verification.",
      reasons: [],
    };
  } else if (tamperReasons.length > 0) {
    verdict = {
      kind: "tampered",
      pill: "TAMPERED",
      title: "TAMPERED DOCUMENT DETECTED",
      summary:
        "This document failed identity authenticity checks. Do not accept this document without manual investigation.",
      reasons: tamperReasons,
    };
  } else if (
    (isAadhaar && (qrOverall === "ALL_MATCH" || qrOverall === "MATCH")) ||
    (!isAadhaar && boolValidations.length > 0 && failedStandards === 0)
  ) {
    verdict = {
      kind: "valid",
      pill: "VALID",
      title: "VALID DOCUMENT",
      summary: isAadhaar
        ? "All Aadhaar standards passed and the QR code content matches the printed card."
        : `All ${result.doc_type || "PAN"} format and standards checks passed.`,
      reasons: [],
    };
  } else {
    verdict = {
      kind: "unverified",
      pill: "UNVERIFIED",
      title: "UNVERIFIED — CHECK REQUIRED",
      summary: isAadhaar
        ? "QR code could not be decoded to cross-check the printed card content."
        : "Not enough standards validation checks were returned to confirm authenticity.",
      reasons: result.stage_1_ocr.match?.reason ? [`Reason: ${result.stage_1_ocr.match.reason}`] : [],
    };
  }

  const ocrStagePill = verdict.pill;
  const ocrStageClass =
    verdict.kind === "valid"
      ? "good"
      : verdict.kind === "tampered" || verdict.kind === "blurry"
        ? "danger"
        : "warn";

  function selectLayer(layer: ProcessingLayer) {
    setSelectedLayerId(layer.id);
    setZoom(1);
    if (layer.stage === "ssim") setActiveStage("ssim");
    else setActiveStage("ocr");
  }

  function selectStage(stage: "ocr" | "ssim") {
    setActiveStage(stage);
    if (stage === "ssim" && ssimLayers.length > 0) {
      setSelectedLayerId(ssimLayers[0].id);
      setZoom(1);
    } else if (stage === "ocr" && ocrLayers.length > 0 && selectedLayer?.stage === "ssim") {
      setSelectedLayerId(ocrLayers[0].id);
      setZoom(1);
    }
  }

  return (
    <section className="pipeline-view" aria-label="OCR to SSIM screening pipeline">
      <header className="pipeline-topbar">
        <div className="pipeline-title-group">
          <div className="pipeline-eyebrow">
            <span className="badge good">{result.doc_type || "DOCUMENT"}</span>
            {result.stage_1_ocr.source && (
              <span className="pipeline-meta">Engine: {result.stage_1_ocr.source}</span>
            )}
          </div>
          <h2>Document Verification Pipeline</h2>
        </div>
        <button
          type="button"
          className={isBlurry ? "btn primary" : "btn"}
          onClick={onUploadAnother}
        >
          <Icon n="cloudUp" size={16} />
          {isBlurry ? "Upload Clear Photo" : "New Upload"}
        </button>
      </header>

      {!isBlurry && (
        <div className={`verdict-banner verdict-${verdict.kind}`} role="alert">
          <div className="verdict-copy">
            <div className="verdict-headline">
              <span className={`verdict-tag ${verdict.kind}`}>{verdict.pill}</span>
              <strong>{verdict.title}</strong>
            </div>
            <p>{verdict.summary}</p>
            {verdict.reasons.length > 0 && (
              <ul className="verdict-reasons">
                {verdict.reasons.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            )}
          </div>
          <div className="verdict-actions">
            <button type="button" className="btn" onClick={onUploadAnother}>
              Screen Another Document
            </button>
          </div>
        </div>
      )}

      {isBlurry && blurCheck && (
        <div className="blur-alert" role="alert">
          <div className="blur-alert-copy">
            <strong>Photo is too blurry — please upload another clear photo</strong>
            <p>{blurCheck.message}</p>
            <div className="blur-score-pills">
              {blurCheck.images.map((img) => (
                <span
                  key={img.label}
                  className={"badge " + (img.is_blurry ? "danger" : "good")}
                >
                  {img.label.toUpperCase()}: sharpness {img.laplacian_var} (min{" "}
                  {img.threshold})
                </span>
              ))}
            </div>
          </div>
          <div className="blur-alert-actions">
            <button type="button" className="btn primary" onClick={onUploadAnother}>
              Upload Another Clear Photo
            </button>
            {layers.some((l) => l.id === "blur_map") && (
              <button
                type="button"
                className="btn"
                onClick={() => {
                  const blurLayer = layers.find((l) => l.id === "blur_map");
                  if (blurLayer) selectLayer(blurLayer);
                }}
              >
                Inspect Blur Map
              </button>
            )}
          </div>
        </div>
      )}

      <nav className="pipeline-stepper" aria-label="Pipeline stages">
        <button
          type="button"
          className="pipeline-stage-node"
          aria-current={activeStage === "ocr" ? "step" : undefined}
          onClick={() => selectStage("ocr")}
        >
          <span className="stage-index">1</span>
          <span className="stage-copy">
            <strong>OCR · Standards &amp; QR</strong>
            <small>
              {isAadhaar
                ? "Blur → Standards → QR Match → Face"
                : "Blur → PAN Standards Check"}
            </small>
          </span>
          <span className={"badge " + ocrStageClass}>
            {ocrStagePill}
          </span>
          {typeof result.stage_1_ocr.duration_ms === "number" && (
            <span className="stage-time">{result.stage_1_ocr.duration_ms} ms</span>
          )}
        </button>

        <span className="pipeline-arrow" aria-hidden="true">
          →
        </span>

        <button
          type="button"
          className="pipeline-stage-node ssim-node"
          aria-current={activeStage === "ssim" ? "step" : undefined}
          onClick={() => selectStage("ssim")}
        >
          <span className="stage-index">2</span>
          <span className="stage-copy">
            <strong>SSIM Verification</strong>
            <small>Kept as-is · {result.stage_2_ssim.mode}</small>
          </span>
          <span className="badge">
            {typeof result.stage_2_ssim.mean_ssim === "number"
              ? result.stage_2_ssim.mean_ssim.toFixed(3)
              : result.stage_2_ssim.mode}
          </span>
          {typeof result.stage_2_ssim.duration_ms === "number" && (
            <span className="stage-time">{result.stage_2_ssim.duration_ms} ms</span>
          )}
        </button>
      </nav>

      <div className="pipeline-workbench">
        <div className="pipeline-main">
          {selectedLayer && (
            <section className="layer-inspector-card" aria-label="Selected processing layer">
              <div className="layer-inspector-head">
                <div>
                  <div className="layer-inspector-eyebrow">
                    <span className={"badge " + (selectedLayer.stage === "ssim" ? "" : "good")}>
                      {selectedLayer.stage.toUpperCase()} LAYER
                    </span>
                    <strong>{selectedLayer.label}</strong>
                  </div>
                  <p>{selectedLayer.description}</p>
                </div>
                <div className="layer-zoom-controls">
                  <button
                    type="button"
                    className="iconbtn"
                    disabled={zoom <= 0.5}
                    aria-label="Zoom out layer"
                    onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))}
                  >
                    <Icon n="minus" size={16} />
                  </button>
                  <output aria-label="Layer zoom">{Math.round(zoom * 100)}%</output>
                  <button
                    type="button"
                    className="iconbtn"
                    disabled={zoom >= 3}
                    aria-label="Zoom in layer"
                    onClick={() => setZoom((z) => Math.min(3, +(z + 0.25).toFixed(2)))}
                  >
                    <Icon n="add" size={16} />
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={zoom === 1}
                    onClick={() => setZoom(1)}
                  >
                    Reset
                  </button>
                </div>
              </div>
              <div className="layer-inspector-stage">
                <img
                  src={selectedLayer.src}
                  alt={selectedLayer.label}
                  style={{ transform: `scale(${zoom})` }}
                />
              </div>
            </section>
          )}

          {activeStage === "ocr" ? (
            <div className="stage-detail-stack">
              {/* Step 1.1: Clarity / Blur Check */}
              {blurCheck && (
                <section className="detail-card">
                  <div className="detail-card-head">
                    <h3>1.1 Image Clarity &amp; Blur Check</h3>
                    <span
                      className={"badge " + (blurCheck.is_blurry ? "danger" : "good")}
                    >
                      {blurCheck.is_blurry ? "BLURRY — REUPLOAD" : "SHARP"}
                    </span>
                  </div>
                  <div className="clarity-grid">
                    {blurCheck.images.map((item) => {
                      const pct = Math.min(
                        100,
                        Math.round((item.laplacian_var / (item.threshold * 2)) * 100)
                      );
                      return (
                        <div key={item.label} className="clarity-item">
                          <div className="clarity-row">
                            <strong>{item.label.toUpperCase()} Image</strong>
                            <span
                              className={
                                "badge " + (item.is_blurry ? "danger" : "good")
                              }
                            >
                              {item.status} · {item.laplacian_var}
                            </span>
                          </div>
                          <div className="clarity-meter" aria-hidden="true">
                            <i
                              className={item.is_blurry ? "bad" : "ok"}
                              style={{ width: `${Math.max(4, pct)}%` }}
                            />
                          </div>
                          <small>{item.message}</small>
                        </div>
                      );
                    })}
                  </div>
                </section>
              )}

              {/* Step 1.2: Standards Validation */}
              <section className="detail-card">
                <div className="detail-card-head">
                  <h3>
                    1.2 {isAadhaar ? "Aadhaar" : "PAN"} Standards Validation
                  </h3>
                  <span
                    className={
                      "badge " + (failedStandards === 0 && boolValidations.length > 0 ? "good" : "warn")
                    }
                  >
                    {boolValidations.length > 0
                      ? `${boolValidations.length - failedStandards}/${boolValidations.length} PASSED`
                      : "PENDING"}
                  </span>
                </div>
                {validationEntries.length > 0 ? (
                  <div className="standards-grid">
                    {validationEntries.map(([key, val]) => (
                      <div key={key} className="standard-row">
                        <span>{formatFieldLabel(key)}</span>
                        {typeof val === "boolean" ? (
                          <span className={"badge " + (val ? "good" : "danger")}>
                            {val ? "PASS" : "FAIL"}
                          </span>
                        ) : (
                          <span className="badge">{String(val)}</span>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="detail-muted">No standards validation flags returned for this image.</p>
                )}
              </section>

              {/* Step 1.3: Extracted Fields */}
              <section className="detail-card">
                <div className="detail-card-head">
                  <h3>1.3 Extracted OCR Fields</h3>
                  <span className="pipeline-meta">{result.doc_type}</span>
                </div>
                {ocrFieldsMap ? (
                  <div className="external-kv-grid">
                    {Object.entries(ocrFieldsMap).map(([key, val]) => (
                      <div className="external-kv-item" key={key}>
                        <small>{formatFieldLabel(key)}</small>
                        <div>
                          <strong>{val && String(val).trim() ? String(val) : "—"}</strong>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : panFields.length > 0 ? (
                  <div className="external-kv-grid">
                    {panFields.map(([key, f]) => (
                      <div className="external-kv-item" key={key}>
                        <small>{formatFieldLabel(key)}</small>
                        <div>
                          <strong>
                            {f.value !== null && f.value !== undefined && f.value !== ""
                              ? String(f.value)
                              : "—"}
                          </strong>
                          {typeof f.conf === "number" && (
                            <span className="field-conf"> {Math.round(f.conf * 100)}%</span>
                          )}
                          {!f.value && f.reason_code && (
                            <span className="field-reason"> · {f.reason_code}</span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="detail-muted">No text fields were extracted from this document.</p>
                )}
              </section>

              {/* Step 1.4: QR Content Match (Aadhaar) */}
              {isAadhaar && (
                <section className="detail-card">
                  <div className="detail-card-head">
                    <h3>1.4 QR Code vs Image Content Match</h3>
                    <span
                      className={"badge " + statusBadgeClass(result.stage_1_ocr.match?.overall)}
                    >
                      {result.stage_1_ocr.match?.overall ?? "QR_UNAVAILABLE"}
                    </span>
                  </div>
                  <div className="qr-meta-row">
                    <span>
                      <strong>QR Format:</strong>{" "}
                      {result.stage_1_ocr.match?.qr_format ?? "—"}
                    </span>
                    <span>
                      <strong>QR Source:</strong>{" "}
                      {result.stage_1_ocr.match?.qr_source ?? "—"}
                    </span>
                    {result.stage_1_ocr.match?.reason && (
                      <span>
                        <strong>Reason:</strong> {result.stage_1_ocr.match.reason}
                      </span>
                    )}
                  </div>
                  {result.stage_1_ocr.match?.reason === "QR_NOT_FOUND" && (
                    <p className="screener-warn">
                      QR code could not be decoded from the uploaded images. Make sure the Aadhaar
                      back side with the full QR code is in slot 2, well-lit, uncropped, and free of
                      glare, then try uploading a clearer photo.
                    </p>
                  )}
                  <div className="qr-compare-wrap">
                    <table className="qr-compare-table">
                      <thead>
                        <tr>
                          <th>Field</th>
                          <th>OCR (Image)</th>
                          <th>QR Content</th>
                          <th>Match</th>
                        </tr>
                      </thead>
                      <tbody>
                        {qrRows.map((row) => (
                          <tr key={row.key}>
                            <td className="qr-field-name">{row.key.toUpperCase()}</td>
                            <td>{row.ocr ?? "—"}</td>
                            <td>{row.qr ?? "—"}</td>
                            <td>
                              <span className={"badge " + statusBadgeClass(row.status)}>
                                {row.status}
                                {row.score !== null ? ` (${Math.round(row.score)}%)` : ""}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {/* Step 1.4: QR Content Match (PAN) */}
              {isPan && (
                <section className="detail-card">
                  <div className="detail-card-head">
                    <h3>1.4 PAN QR Code Content &amp; Match</h3>
                    <span
                      className={
                        "badge " +
                        (panQr?.signature_verified === false
                          ? "danger"
                          : statusBadgeClass(panQr?.overall || panQr?.status))
                      }
                    >
                      {panQr?.overall || panQr?.status || "QR_UNAVAILABLE"}
                    </span>
                  </div>
                  <div className="qr-meta-row">
                    <span>
                      <strong>QR Status:</strong> {panQr?.status ?? "—"}
                    </span>
                    <span>
                      <strong>Version:</strong> {panQr?.version ?? "—"}
                    </span>
                    <span>
                      <strong>Signature:</strong>{" "}
                      {panQr?.signature_verified === true
                        ? "VERIFIED"
                        : panQr?.signature_verified === false
                        ? "SIGNATURE_INVALID"
                        : "SIGNATURE_NOT_CHECKED"}
                    </span>
                    {panQr?.decoder && (
                      <span>
                        <strong>Decoder:</strong> {panQr.decoder}
                        {panQr.variant ? ` (${panQr.variant})` : ""}
                      </span>
                    )}
                  </div>
                  {panQr?.summary && (
                    <p className={panQr.signature_verified === false ? "screener-warn" : "detail-muted"}>
                      {panQr.summary}
                    </p>
                  )}
                  <div className="qr-compare-wrap">
                    <table className="qr-compare-table">
                      <thead>
                        <tr>
                          <th>Field</th>
                          <th>OCR (Image)</th>
                          <th>QR Content</th>
                          <th>Match</th>
                        </tr>
                      </thead>
                      <tbody>
                        {panQrRows.map((row) => (
                          <tr key={row.key}>
                            <td className="qr-field-name">{row.label}</td>
                            <td>{row.ocr ?? "—"}</td>
                            <td>{row.qr ?? "—"}</td>
                            <td>
                              <span className={"badge " + statusBadgeClass(row.status)}>
                                {row.status}
                                {row.score !== null ? ` (${Math.round(row.score)}%)` : ""}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {/* Step 1.5: Face Portrait Match */}
              {activePhotoMatch && (
                <section className="detail-card">
                  <div className="detail-card-head">
                    <h3>1.5 Portrait Comparison (Card vs QR)</h3>
                    <span
                      className={
                        "badge " + statusBadgeClass(activePhotoMatch.status)
                      }
                    >
                      {activePhotoMatch.status ?? "—"}
                    </span>
                  </div>
                  <div className="external-photo-row">
                    {activePhotoMatch.card_photo && (
                      <figure className="portrait-figure">
                        <img
                          src={activePhotoMatch.card_photo}
                          alt="Card portrait"
                        />
                        <figcaption>Card Portrait</figcaption>
                      </figure>
                    )}
                    {activePhotoMatch.qr_photo && (
                      <figure className="portrait-figure">
                        <img
                          src={activePhotoMatch.qr_photo}
                          alt="QR portrait"
                        />
                        <figcaption>QR Portrait</figcaption>
                      </figure>
                    )}
                    <div className="portrait-metrics">
                      <div>
                        <strong>Combined Score:</strong>{" "}
                        {activePhotoMatch.combined ?? "—"}
                      </div>
                      <div>
                        <strong>ArcFace:</strong>{" "}
                        {activePhotoMatch.score_arcface ?? "—"} ·{" "}
                        <strong>AdaFace:</strong>{" "}
                        {activePhotoMatch.score_adaface ?? "—"}
                      </div>
                      {result.stage_1_ocr.photo?.qr_photo_size?.length === 2 && (
                        <div className="detail-muted">
                          QR photo size: {result.stage_1_ocr.photo.qr_photo_size[0]}×
                          {result.stage_1_ocr.photo.qr_photo_size[1]}px
                        </div>
                      )}
                      {activePhotoMatch.quality_flags?.length ? (
                        <div className="detail-muted">
                          Flags: {activePhotoMatch.quality_flags.join(", ")}
                        </div>
                      ) : null}
                    </div>
                  </div>
                </section>
              )}

              {result.stage_1_ocr.warnings?.length ? (
                <div className="screener-warn">
                  <strong>Warnings:</strong> {result.stage_1_ocr.warnings.join(" · ")}
                </div>
              ) : null}
            </div>
          ) : (
            <div className="stage-detail-stack">
              <section className="detail-card">
                <div className="detail-card-head">
                  <h3>Stage 2 · SSIM Structural Similarity (Kept As-Is)</h3>
                  <span className="badge">{result.stage_2_ssim.mode}</span>
                </div>
                <div className="external-kv-grid">
                  <div className="external-kv-item">
                    <small>Mode</small>
                    <div>
                      <strong>{result.stage_2_ssim.mode}</strong>
                    </div>
                  </div>
                  <div className="external-kv-item">
                    <small>Mean SSIM</small>
                    <div>
                      <strong>
                        {typeof result.stage_2_ssim.mean_ssim === "number"
                          ? result.stage_2_ssim.mean_ssim.toFixed(4)
                          : "—"}
                      </strong>
                    </div>
                  </div>
                  <div className="external-kv-item">
                    <small>Duration</small>
                    <div>
                      <strong>
                        {result.stage_2_ssim.duration_ms !== undefined
                          ? `${result.stage_2_ssim.duration_ms} ms`
                          : "—"}
                      </strong>
                    </div>
                  </div>
                  <div className="external-kv-item">
                    <small>Diff Regions</small>
                    <div>
                      <strong>{result.stage_2_ssim.diff_regions?.length ?? 0}</strong>
                    </div>
                  </div>
                </div>
                {result.stage_2_ssim.note && (
                  <p className="detail-muted">{result.stage_2_ssim.note}</p>
                )}
                {(result.stage_2_ssim.reference_preview ||
                  result.stage_2_ssim.diff_preview ||
                  result.stage_2_ssim.boxes_preview) && (
                  <div className="external-ssim-previews">
                    {result.stage_2_ssim.reference_preview && (
                      <figure className="ssim-thumb">
                        <img
                          src={result.stage_2_ssim.reference_preview}
                          alt="SSIM reference"
                        />
                        <figcaption>Clean Reference</figcaption>
                      </figure>
                    )}
                    {result.stage_2_ssim.diff_preview && (
                      <figure className="ssim-thumb">
                        <img
                          src={result.stage_2_ssim.diff_preview}
                          alt="SSIM difference map"
                        />
                        <figcaption>SSIM Map</figcaption>
                      </figure>
                    )}
                    {result.stage_2_ssim.boxes_preview && (
                      <figure className="ssim-thumb">
                        <img
                          src={result.stage_2_ssim.boxes_preview}
                          alt="SSIM diff boxes"
                        />
                        <figcaption>Diff Boxes</figcaption>
                      </figure>
                    )}
                  </div>
                )}
              </section>
            </div>
          )}
        </div>

        <aside className="layer-steps pipeline-layers" aria-label="Processing layers">
          <h3>Processing Layers</h3>
          {ocrLayers.length > 0 && (
            <div className="layer-group">
              <div className="layer-group-label">Stage 1 · OCR</div>
              <ol>
                {ocrLayers.map((layer, i) => (
                  <li key={layer.id}>
                    <button
                      type="button"
                      aria-current={selectedLayer?.id === layer.id ? "step" : undefined}
                      onClick={() => selectLayer(layer)}
                    >
                      <span className="layer-number" aria-hidden="true">
                        {i + 1}
                      </span>
                      <span className="layer-name">
                        {layer.label}
                        {layer.id === "blur_map" && isBlurry && (
                          <em className="layer-flag">BLUR</em>
                        )}
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            </div>
          )}
          {ssimLayers.length > 0 && (
            <div className="layer-group">
              <div className="layer-group-label">Stage 2 · SSIM</div>
              <ol>
                {ssimLayers.map((layer, i) => (
                  <li key={layer.id}>
                    <button
                      type="button"
                      aria-current={selectedLayer?.id === layer.id ? "step" : undefined}
                      onClick={() => selectLayer(layer)}
                    >
                      <span className="layer-number" aria-hidden="true">
                        {ocrLayers.length + i + 1}
                      </span>
                      <span className="layer-name">{layer.label}</span>
                    </button>
                  </li>
                ))}
              </ol>
            </div>
          )}
          {layers.length === 0 && (
            <p className="detail-muted">No processing layers available.</p>
          )}
        </aside>
      </div>
    </section>
  );
}
