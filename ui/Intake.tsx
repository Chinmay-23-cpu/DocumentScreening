import { t as tr } from "./Preferences";
import { useEffect, useRef, useState } from "react";
import { api, type Case } from "./api";
import { DocumentPreview } from "./DocumentPreview";
import { Icon } from "./Icon";
import { PipelineView, type ScreenStageResult } from "./PipelineView";

type Props = {
  c: Case | null;
  ensureCase: (signal: AbortSignal) => Promise<Case>;
  update: (c: Case) => void;
  run: (work: () => Promise<void>, message?: string) => Promise<void>;
  busy: boolean;
};

type ExternalDocType = "aadhaar" | "pan";

const EXTERNAL_MAX_BYTES = 10 * 1024 * 1024;
const ALLOWED_IMAGE_EXT = /\.(png|jpe?g)$/i;
const ALLOWED_IMAGE_MIME = new Set(["image/png", "image/jpeg"]);
const ALLOWED_IMAGE_ACCEPT = ".png,.jpg,.jpeg,image/png,image/jpeg";

function isAllowedImage(file: File): boolean {
  const dot = file.name.lastIndexOf(".");
  if (dot >= 0 && dot < file.name.length - 1) {
    return ALLOWED_IMAGE_EXT.test(file.name);
  }
  return ALLOWED_IMAGE_MIME.has(file.type.toLowerCase());
}

function validateExternalFile(file: File, label: string): string | null {
  if (!isAllowedImage(file)) {
    return `Unsupported file for ${label}. Upload a PNG, JPG, or JPEG image.`;
  }
  if (!file.size) {
    return `The ${label} image is empty.`;
  }
  if (file.size > EXTERNAL_MAX_BYTES) {
    return `The ${label} image exceeds the 10 MiB limit.`;
  }
  return null;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function useObjectUrl(file: File | null): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    if (!file) {
      setUrl(null);
      return;
    }
    const created = URL.createObjectURL(file);
    setUrl(created);
    return () => URL.revokeObjectURL(created);
  }, [file]);
  return url;
}

export function Intake({ c, busy }: Props) {
  const frontInput = useRef<HTMLInputElement>(null);
  const backInput = useRef<HTMLInputElement>(null);
  const [slotDrag, setSlotDrag] = useState<"front" | "back" | null>(null);
  const [adding, setAdding] = useState(false);
  const [realDocType, setRealDocType] = useState<ExternalDocType>("aadhaar");
  const [realFront, setRealFront] = useState<File | null>(null);
  const [realBack, setRealBack] = useState<File | null>(null);
  const [realLoading, setRealLoading] = useState(false);
  const [realErr, setRealErr] = useState("");
  const [realInfo, setRealInfo] = useState("");
  const [realResult, setRealResult] = useState<ScreenStageResult | null>(null);
  const frontPreview = useObjectUrl(realFront);
  const backPreview = useObjectUrl(realBack);
  const latest = c?.documents.at(-1);
  const attempt = latest?.attempts.at(-1);

  const sameFileWarn = Boolean(
    realDocType === "aadhaar" &&
      realFront &&
      realBack &&
      realFront.name === realBack.name &&
      realFront.size === realBack.size &&
      realFront.lastModified === realBack.lastModified
  );
  const canRunExternal =
    !realLoading && Boolean(realFront) && (realDocType === "pan" || Boolean(realBack));

  function clearInputRef(ref: React.RefObject<HTMLInputElement | null>) {
    if (ref.current) ref.current.value = "";
  }

  function switchDocType(next: ExternalDocType) {
    if (next === realDocType) return;
    setRealDocType(next);
    setRealResult(null);
    setRealErr("");
    setRealInfo("");
    if (next === "pan") {
      setRealBack(null);
      clearInputRef(backInput);
    }
  }

  function assignExternalFile(side: "front" | "back", file: File | null) {
    setRealErr("");
    setRealInfo("");
    setRealResult(null);
    if (!file) {
      if (side === "front") {
        setRealFront(null);
        clearInputRef(frontInput);
      } else {
        setRealBack(null);
        clearInputRef(backInput);
      }
      return;
    }
    const label =
      realDocType === "pan"
        ? "PAN card"
        : side === "front"
          ? "Aadhaar front"
          : "Aadhaar back";
    const err = validateExternalFile(file, label);
    if (err) {
      setRealErr(err);
      if (side === "front") clearInputRef(frontInput);
      else clearInputRef(backInput);
      return;
    }
    if (side === "front") setRealFront(file);
    else setRealBack(file);
  }

  function handleSlotDrop(side: "front" | "back", files: FileList) {
    setSlotDrag(null);
    if (!files.length) return;
    if (realDocType === "pan") {
      if (files.length > 1) {
        setRealErr("PAN requires only one image.");
        return;
      }
      assignExternalFile("front", files[0]);
      return;
    }
    if (files.length === 2) {
      const err1 = validateExternalFile(files[0], "Aadhaar front");
      const err2 = validateExternalFile(files[1], "Aadhaar back");
      if (err1 || err2) {
        setRealErr(err1 || err2 || "Upload valid PNG, JPG, or JPEG images.");
        return;
      }
      setRealErr("");
      setRealInfo("");
      setRealResult(null);
      setRealFront(files[0]);
      setRealBack(files[1]);
      return;
    }
    if (files.length > 2) {
      setRealErr("Aadhaar requires exactly two images (front and back).");
      return;
    }
    assignExternalFile(side, files[0]);
  }

  function resetToUpload(clearFiles = false) {
    setRealResult(null);
    setRealErr("");
    setRealInfo("");
    if (clearFiles) {
      setRealFront(null);
      setRealBack(null);
      clearInputRef(frontInput);
      clearInputRef(backInput);
    }
  }

  async function runOcrThenSsim(e: React.FormEvent) {
    e.preventDefault();
    if (realLoading) return;
    setRealErr("");
    setRealInfo("");
    setRealResult(null);
    if (!realFront) {
      setRealErr(
        realDocType === "aadhaar"
          ? "Aadhaar requires two images (front and back)."
          : "Upload one PAN card image."
      );
      return;
    }
    if (realDocType === "aadhaar" && !realBack) {
      setRealErr("Aadhaar requires two images. Please upload the back image too.");
      return;
    }
    const frontErr = validateExternalFile(
      realFront,
      realDocType === "pan" ? "PAN card" : "Aadhaar front"
    );
    if (frontErr) {
      setRealErr(frontErr);
      return;
    }
    if (realDocType === "aadhaar" && realBack) {
      const backErr = validateExternalFile(realBack, "Aadhaar back");
      if (backErr) {
        setRealErr(backErr);
        return;
      }
    }
    setRealLoading(true);
    try {
      const body = new FormData();
      body.append("doc_type", realDocType);
      body.append("front", realFront);
      if (realDocType === "aadhaar" && realBack) {
        body.append("back", realBack);
      }
      const data = await api<ScreenStageResult>("/screen", "POST", body);
      setRealResult(data);
    } catch (err) {
      setRealErr(err instanceof Error ? err.message : "OCR → SSIM screening failed.");
    } finally {
      setRealLoading(false);
    }
  }

  if (realLoading) {
    return (
      <div className="intake-stage">
        <section className="verification-card" aria-labelledby="verification-title">
          <div className="scan-emblem" aria-hidden="true">
            <span>
              <Icon n="shield" size={24} />
            </span>
          </div>
          <h2 id="verification-title">Running OCR → SSIM Pipeline…</h2>
          <p>
            Checking image clarity, validating{" "}
            {realDocType === "aadhaar" ? "Aadhaar standards & QR match" : "PAN standards"},
            then running SSIM.
          </p>
          <div className="scan-readout">
            <div className="scan-caption">
              <strong>Stage 1: OCR · Clarity · Standards · QR</strong>
              <span>Running</span>
            </div>
            <div className="scan-track" role="progressbar" aria-label="Pipeline in progress">
              <i />
            </div>
            <div className="scan-caption">
              <span>
                <Icon n="activity" size={13} /> Stage 2: SSIM follows automatically
              </span>
              <span>Queued</span>
            </div>
          </div>
        </section>
      </div>
    );
  }

  if (realResult) {
    return (
      <div className="result-area pipeline-result-area">
        <PipelineView
          result={realResult}
          onUploadAnother={() => resetToUpload(Boolean(realResult.stage_1_ocr.blur_check?.is_blurry))}
        />
      </div>
    );
  }

  if (latest && !adding) {
    return (
      <div className="result-area">
        <section className="result-card" aria-label={tr("Screening result")}>
          <DocumentPreview key={latest.id + "-" + latest.version} caseId={c!.id} doc={latest}>
            <p className="result-status" role="status">
              {attempt?.state === "Failed"
                ? attempt.detail
                : tr(latest.type) + " · " + tr("Screening complete")}
            </p>
            <button
              className="btn"
              disabled={busy}
              onClick={() => {
                setAdding(true);
              }}
            >
              {tr("Add document to case")}
            </button>
          </DocumentPreview>
        </section>
      </div>
    );
  }

  return (
    <div className="intake-stage">
      <section className="external-screener" aria-labelledby="external-screener-title">
        <div className="screener-head">
          <div className="screener-pipeline-pills" aria-hidden="true">
            <span className="pill active">1 · OCR &amp; Standards</span>
            <span className="pill-arrow">→</span>
            <span className="pill">2 · SSIM</span>
          </div>
          <h2 id="external-screener-title">Screen Identity Document</h2>
          <p>
            Upload clear PNG, JPG, or JPEG images (up to 10 MiB each). Blur is checked
            automatically before validation.
          </p>
        </div>

        <form className="screener-form" onSubmit={(e) => void runOcrThenSsim(e)} noValidate>
          <div className="doc-type-switch" role="group" aria-label="Document type">
            <button
              type="button"
              className="doc-type-option"
              aria-pressed={realDocType === "aadhaar"}
              disabled={realLoading}
              onClick={() => switchDocType("aadhaar")}
            >
              <strong>Aadhaar Card</strong>
              <small>2 images (Front &amp; Back QR)</small>
            </button>
            <button
              type="button"
              className="doc-type-option"
              aria-pressed={realDocType === "pan"}
              disabled={realLoading}
              onClick={() => switchDocType("pan")}
            >
              <strong>PAN Card</strong>
              <small>1 image only</small>
            </button>
          </div>

          <div className={"screener-slots" + (realDocType === "aadhaar" ? " two-col" : "")}>
            <div
              className={
                "slot-card" +
                (slotDrag === "front" ? " dragging" : "") +
                (realFront ? " filled" : "")
              }
              onDragOver={(e) => {
                e.preventDefault();
                if (!realLoading) setSlotDrag("front");
              }}
              onDragLeave={(e) => {
                if (!e.currentTarget.contains(e.relatedTarget as Node)) setSlotDrag(null);
              }}
              onDrop={(e) => {
                e.preventDefault();
                handleSlotDrop("front", e.dataTransfer.files);
              }}
            >
              <div className="slot-head">
                <strong>{realDocType === "aadhaar" ? "1. Aadhaar Front" : "PAN Card Image"}</strong>
                <span>Required</span>
              </div>
              <div className="slot-hint">
                {realDocType === "aadhaar"
                  ? "Drop or choose front side · Name, DOB, gender, photo"
                  : "Drop or choose one clear PAN card image"}
              </div>
              <input
                ref={frontInput}
                id="external-front-input"
                className="sr-only"
                type="file"
                accept={ALLOWED_IMAGE_ACCEPT}
                disabled={realLoading}
                aria-label={realDocType === "aadhaar" ? "Aadhaar front image" : "PAN card image"}
                onChange={(e) => {
                  const file = e.target.files?.[0] ?? null;
                  if (file) assignExternalFile("front", file);
                }}
              />
              <label htmlFor="external-front-input" className="slot-picker">
                <Icon n="cloudUp" size={14} />
                {realFront ? "Replace image" : "Choose image"}
              </label>
              {realFront && (
                <div className="slot-file-meta">
                  <span className="slot-file-name" title={realFront.name}>
                    {realFront.name} ({formatBytes(realFront.size)})
                  </span>
                  <button
                    type="button"
                    className="slot-remove"
                    disabled={realLoading}
                    onClick={() => assignExternalFile("front", null)}
                  >
                    Remove
                  </button>
                </div>
              )}
              {frontPreview && (
                <img
                  className="slot-preview"
                  src={frontPreview}
                  alt={realDocType === "aadhaar" ? "Aadhaar front preview" : "PAN card preview"}
                />
              )}
            </div>

            {realDocType === "aadhaar" && (
              <div
                className={
                  "slot-card" +
                  (slotDrag === "back" ? " dragging" : "") +
                  (realBack ? " filled" : "")
                }
                onDragOver={(e) => {
                  e.preventDefault();
                  if (!realLoading) setSlotDrag("back");
                }}
                onDragLeave={(e) => {
                  if (!e.currentTarget.contains(e.relatedTarget as Node)) setSlotDrag(null);
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  handleSlotDrop("back", e.dataTransfer.files);
                }}
              >
                <div className="slot-head">
                  <strong>2. Aadhaar Back (QR)</strong>
                  <span>Required</span>
                </div>
                <div className="slot-hint">Drop or choose back side · Address &amp; QR code</div>
                <input
                  ref={backInput}
                  id="external-back-input"
                  className="sr-only"
                  type="file"
                  accept={ALLOWED_IMAGE_ACCEPT}
                  disabled={realLoading}
                  aria-label="Aadhaar back image"
                  onChange={(e) => {
                    const file = e.target.files?.[0] ?? null;
                    if (file) assignExternalFile("back", file);
                  }}
                />
                <label htmlFor="external-back-input" className="slot-picker">
                  <Icon n="cloudUp" size={14} />
                  {realBack ? "Replace image" : "Choose image"}
                </label>
                {realBack && (
                  <div className="slot-file-meta">
                    <span className="slot-file-name" title={realBack.name}>
                      {realBack.name} ({formatBytes(realBack.size)})
                    </span>
                    <button
                      type="button"
                      className="slot-remove"
                      disabled={realLoading}
                      onClick={() => assignExternalFile("back", null)}
                    >
                      Remove
                    </button>
                  </div>
                )}
                {backPreview && (
                  <img className="slot-preview" src={backPreview} alt="Aadhaar back preview" />
                )}
              </div>
            )}
          </div>

          {realInfo && (
            <p className="screener-note" role="status">
              {realInfo}
            </p>
          )}
          {sameFileWarn && (
            <p className="screener-warn" role="status">
              Front and back look like the same file. Upload the back side containing the QR code in
              slot 2.
            </p>
          )}
          {realErr && (
            <p className="screener-error" role="alert">
              {realErr}
            </p>
          )}

          <div className="screener-actions">
            <button type="submit" className="btn primary" disabled={!canRunExternal}>
              Run Pipeline (OCR → SSIM)
            </button>
            {!realLoading && realDocType === "aadhaar" && (!realFront || !realBack) && (
              <span className="screener-status">
                {!realFront && !realBack
                  ? "Upload both front and back images to continue."
                  : !realFront
                    ? "Upload the front image to continue."
                    : "Upload the back image to continue."}
              </span>
            )}
            {!realLoading && realDocType === "pan" && !realFront && (
              <span className="screener-status">Upload one PAN card image to continue.</span>
            )}
          </div>
          {adding && (
            <button
              type="button"
              className="sample-link return-result"
              onClick={() => setAdding(false)}
            >
              {tr("Return to result")}
            </button>
          )}
        </form>
      </section>
    </div>
  );
}
