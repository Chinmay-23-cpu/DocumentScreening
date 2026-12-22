import type { FacePair, Reading, ReviewValues } from "./api";
import { Icon } from "./Icon";
import { t as tr } from "./Preferences";

function pairLabel(pair?: FacePair | null): { text: string; tone: string } {
  if (!pair) return { text: "Unavailable", tone: "neutral" };
  if (pair.exact) return { text: "Pixel-identical", tone: "good" };
  if (pair.combined != null) {
    if (pair.status === "SAME_PERSON_LIKELY") {
      return { text: `${pair.combined.toFixed(3)} cosine · Match`, tone: "good" };
    }
    if (pair.status === "DIFFERENT_PERSON_LIKELY") {
      return { text: `${pair.combined.toFixed(3)} cosine · Differ`, tone: "danger" };
    }
    const lowWarn = pair.combined < 0.3;
    return {
      text: `${pair.combined.toFixed(3)} cosine · ${lowWarn ? "Low similarity (review)" : "Inconclusive"}`,
      tone: "warn",
    };
  }
  const reason = pair.abstention_reason
    ? pair.abstention_reason.replaceAll("_", " ").toLowerCase()
    : "Not computed";
  return { text: reason, tone: "neutral" };
}

export function PhotoComparison({
  reading,
  values,
  alteredPortrait = false,
}: {
  reading: Reading;
  values?: ReviewValues;
  alteredPortrait?: boolean;
}) {
  const check = reading.assessment.checks.find((c) => c.id === "face");
  if (!check || check.status === "NOT_APPLICABLE") return null;

  const face = check.measurement as FacePair & {
    calibrated?: boolean;
    qr_size?: number[];
    quality?: {
      card?: { face_px?: number; det_conf?: number };
      qr?: { face_px?: number; det_conf?: number };
    };
    scale?: number;
    original_face_match?: FacePair;
    qr_original_face_match?: FacePair;
  };
  const photos = values?.portrait;
  const exact = reading.assessment.checks.some(
    (c) => c.id === "structure" && c.measurement.exact,
  );
  const hasScore = face.combined != null;
  const usedFallback = !!face.quality_flags?.includes("ALIGNMENT_FALLBACK");
  const lowQrQuality = !!face.quality_flags?.includes("LOW_QR_QUALITY");
  const lowUncertain = hasScore && face.status === "UNCERTAIN" && face.combined! < 0.3;

  let verdictText = "Portrait check unavailable";
  let verdictTone: "good" | "danger" | "warn" | "neutral" = "neutral";
  if (alteredPortrait || face.original_face_match?.status === "DIFFERENT_PERSON_LIKELY") {
    verdictText = "Photograph changed vs original";
    verdictTone = "danger";
  } else if (face.qr_original_face_match?.status === "DIFFERENT_PERSON_LIKELY") {
    verdictText = "QR portrait differs from original";
    verdictTone = "danger";
  } else if (hasScore && face.status === "SAME_PERSON_LIKELY") {
    verdictText = "Portraits match";
    verdictTone = "good";
  } else if (hasScore && face.status === "DIFFERENT_PERSON_LIKELY") {
    verdictText = "Portraits differ";
    verdictTone = "danger";
  } else if (hasScore) {
    verdictText = lowUncertain ? "Low similarity — review manually" : "Inconclusive similarity";
    verdictTone = "warn";
  } else if (exact) {
    verdictText = "Matches local original portrait";
    verdictTone = "good";
  }

  const matrix = [
    { label: "Printed photo vs QR photo", data: pairLabel(face) },
    ...(reading.assessment.local_reference || face.original_face_match
      ? [
          {
            label: "Printed photo vs Enrolled original",
            data: pairLabel(face.original_face_match),
          },
          {
            label: "QR photo vs Enrolled original QR",
            data: pairLabel(face.qr_original_face_match),
          },
        ]
      : []),
  ];

  const stripItems = [
    { key: "ocr" as const, label: "Printed photo" },
    { key: "qr" as const, label: "QR photo" },
    ...(photos?.reference ? [{ key: "reference" as const, label: "Original photo" }] : []),
    ...(photos?.reference_qr ? [{ key: "reference_qr" as const, label: "Original QR photo" }] : []),
  ];

  const stripClass =
    stripItems.length === 2
      ? "photo-strip two-up"
      : stripItems.length === 4
        ? "photo-strip four-up"
        : "photo-strip";

  return (
    <section
      className="surface portrait-compare"
      aria-label={tr("Photograph verification")}
    >
      <header>
        <h2>
          <Icon n="user" />
          {tr("Photograph verification")}
        </h2>
        <span className={"portrait-badge " + verdictTone}>
          <Icon
            n={
              verdictTone === "good"
                ? "check"
                : verdictTone === "danger"
                  ? "alert"
                  : "inspect"
            }
            size={14}
          />
          {tr(verdictText)}
        </span>
      </header>
      {photos && (
        <div className={stripClass}>
          {stripItems.map((entry) => (
            <figure key={entry.key}>
              {photos[entry.key] ? (
                <img src={photos[entry.key]!} alt={tr(entry.label)} />
              ) : (
                <span className="photo-placeholder">{tr("Unavailable")}</span>
              )}
              <figcaption>{tr(entry.label)}</figcaption>
            </figure>
          ))}
        </div>
      )}
      <div className="portrait-matrix" role="table" aria-label={tr("Pairwise portrait comparisons")}>
        {matrix.map((row) => (
          <div className="portrait-matrix-row" role="row" key={row.label}>
            <span role="rowheader">{tr(row.label)}</span>
            <span role="cell" className={"pair-pill " + row.data.tone}>
              {row.data.text}
            </span>
          </div>
        ))}
      </div>
      <dl className="portrait-metrics">
        <div>
          <dt>{tr("Native QR resolution")}</dt>
          <dd>{face.qr_size?.length === 2 ? face.qr_size.join(" × ") + " px" : tr("Unavailable")}</dd>
        </div>
        <div>
          <dt>{tr("Detected face sizes")}</dt>
          <dd>
            {face.quality?.card?.face_px != null
              ? `${face.quality.card.face_px} px printed`
              : "—"}
            {face.quality?.qr?.face_px != null
              ? ` · ${face.quality.qr.face_px} px QR`
              : ""}
          </dd>
        </div>
        <div>
          <dt>{tr("Aligned resolution")}</dt>
          <dd>
            {face.aligned_size
              ? `${face.aligned_size} × ${face.aligned_size} px`
              : tr("Unavailable")}
          </dd>
        </div>
        <div>
          <dt>{tr("Face alignment")}</dt>
          <dd>
            {!hasScore
              ? tr("Unavailable")
              : usedFallback
                ? tr("Centered fallback")
                : tr("Successful (5-landmark)")}
          </dd>
        </div>
        <div>
          <dt>{tr("Similarity score")}</dt>
          <dd>
            {hasScore
              ? `${face.combined!.toFixed(3)} cosine`
              : face.abstention_reason
                ? face.abstention_reason.replaceAll("_", " ").toLowerCase()
                : tr("Not computed")}
          </dd>
        </div>
        {face.score_arcface != null && (
          <div>
            <dt>{tr("ArcFace score")}</dt>
            <dd>{face.score_arcface.toFixed(3)}</dd>
          </div>
        )}
        {face.score_adaface != null && (
          <div>
            <dt>{tr("AdaFace score")}</dt>
            <dd>{face.score_adaface.toFixed(3)}</dd>
          </div>
        )}
      </dl>
      <p className="portrait-note">
        {hasScore
          ? face.status === "SAME_PERSON_LIKELY"
            ? `Card and QR portraits match (cosine ${face.combined!.toFixed(3)}). No face embeddings are stored.`
            : face.status === "DIFFERENT_PERSON_LIKELY"
              ? `Card and QR portraits do not match (cosine ${face.combined!.toFixed(3)}). No face embeddings are stored.`
              : `${lowQrQuality ? "Low QR portrait quality detected. " : ""}${lowUncertain ? "Low similarity (< 0.30). " : ""}Score ${face.combined!.toFixed(3)} cosine. No face embeddings are stored.`
          : check.explanation}
      </p>
    </section>
  );
}
