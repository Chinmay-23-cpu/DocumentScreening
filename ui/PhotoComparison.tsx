import type { FacePair, Reading, ReviewValues } from "./api";
import { Icon } from "./Icon";
import { t } from "./Preferences";

const abstentions: Record<string, string> = {
  QR_PHOTO_MISSING: "The selected QR did not yield an embedded portrait.",
  DETECTOR_UNAVAILABLE: "The local face detector is unavailable.",
  CARD_FACE_NOT_FOUND: "The model could not locate a usable face on the printed card.",
  QR_FACE_NOT_FOUND: "The model could not locate a usable face in the QR portrait.",
  NO_RECOGNITION_MODEL: "Portraits were located, but the local recognition model is unavailable.",
  FACE_COMPARE_ERROR: "The face model could not finish. The available portraits can still be compared visually.",
};

export function PhotoComparison({ reading, values, loading = false }: { reading: Reading; values?: ReviewValues; loading?: boolean }) {
  const check = reading.assessment.checks.find((item) => item.id === "face");
  const qr = reading.assessment.checks.find((item) => item.id === "qr");
  const face = (check?.measurement || {}) as FacePair & { calibrated?: boolean; qr_size?: number[] };
  const photos = values?.portrait;
  const applicable = check?.status !== "NOT_APPLICABLE";
  const score = face.combined;
  const compared = score != null && applicable;
  const same = face.status === "SAME_PERSON_LIKELY";
  const usedFallback = !!face.quality_flags?.includes("ALIGNMENT_FALLBACK");
  const limited = !!face.quality_flags?.some((flag) =>
    ["LOW_QR_QUALITY", "LOW_CARD_QUALITY", "ALIGNMENT_FALLBACK"].includes(flag),
  );
  const diff = compared && !limited && (face.status === "DIFFERENT_PERSON_LIKELY" || check?.status === "FAIL");
  const lowUncertain = compared && !diff && !same && score < 0.3;

  const outcome = !applicable ? "Not applicable"
    : !compared ? "Comparison unavailable"
    : diff ? "Portraits differ"
    : limited ? "Limited by image quality"
    : same ? (face.calibrated ? "Portraits match" : "Portraits match (provisional)")
    : lowUncertain ? "Low similarity — review manually"
    : "Borderline similarity — review manually";
  const tone = outcome === "Portraits differ" ? "danger"
    : outcome === "Portraits match" || outcome === "Portraits match (provisional)" ? "good"
    : outcome === "Limited by image quality" || outcome === "Low similarity — review manually" || outcome === "Borderline similarity — review manually" ? "warn"
    : "neutral";
  const badgeIcon = tone === "good" ? "check" : tone === "danger" ? "alert" : "inspect";

  const calNote = !face.calibrated ? "; provisional uncalibrated threshold" : "";
  const reason = !applicable ? "This PAN is for a non-individual holder."
    : diff ? `Card and QR portraits do not match (cosine ${score.toFixed(3)}). Document is flagged as tampered; inspect both portraits manually. No face embeddings are stored.`
    : compared ? (
      limited ? `Image quality or alignment limits this score (${score.toFixed(3)} cosine). Compare both portraits visually. No face embeddings are stored.`
      : same ? `Card and QR portraits match (cosine ${score.toFixed(3)}${calNote}). No face embeddings are stored.`
      : lowUncertain ? `Card and QR portraits show low similarity (cosine ${score.toFixed(3)}${calNote}). Compare both portraits visually. No face embeddings are stored.`
      : `Card and QR portrait similarity is borderline (cosine ${score.toFixed(3)}${calNote}). Compare both portraits visually. No face embeddings are stored.`
    )
    : qr?.measurement.format === "XML_QR" ? "The decoded legacy XML contains text fields only."
    : (face.abstention_reason && abstentions[face.abstention_reason]) || check?.explanation || "No face comparison was returned.";

  const quality = (face as { quality?: { card?: { face_px?: number }; qr?: { face_px?: number } } }).quality;

  return (
    <section className="surface portrait-compare" aria-label={t("Photograph verification")}>
      <header>
        <h2><Icon n="user" />{t("Photograph verification")}</h2>
        <span className={`portrait-badge ${tone}`}>
          <Icon n={badgeIcon} size={14} />
          {t(outcome)}
        </span>
      </header>
      <div className="photo-strip two-up">
        {(["ocr", "qr"] as const).map((source) => {
          const label = source === "ocr" ? "Printed photo" : "QR photo";
          return <figure key={source}>
            {photos?.[source] ? <img src={photos[source]!} alt={t(label)} />
              : <span className="photo-placeholder">{photos ? t("Unavailable") : loading ? t("Loading portrait…") : t("Portrait unavailable")}</span>}
            <figcaption>{t(label)}
              {source === "ocr" && photos?.ocr_source === "Expected portrait area" && <small> · Expected portrait area</small>}
            </figcaption>
          </figure>;
        })}
      </div>
      {applicable && (
        <dl className="portrait-metrics">
          <div>
            <dt>{t("Native QR resolution")}</dt>
            <dd>{face.qr_size?.length === 2 ? face.qr_size.join(" × ") + " px" : t("Unavailable")}</dd>
          </div>
          <div>
            <dt>{t("Detected face sizes")}</dt>
            <dd>
              {quality?.card?.face_px != null ? `${quality.card.face_px} px printed` : "—"}
              {quality?.qr?.face_px != null ? ` · ${quality.qr.face_px} px QR` : ""}
            </dd>
          </div>
          <div>
            <dt>{t("Aligned resolution")}</dt>
            <dd>{face.aligned_size ? `${face.aligned_size} × ${face.aligned_size} px` : t("Unavailable")}</dd>
          </div>
          <div>
            <dt>{t("Face alignment")}</dt>
            <dd>
              {!compared ? t("Unavailable") : usedFallback ? t("Centered fallback") : t("Successful (5-landmark)")}
            </dd>
          </div>
          <div>
            <dt>{t("Similarity score")}</dt>
            <dd>
              {compared
                ? `${score.toFixed(3)} cosine`
                : face.abstention_reason
                  ? face.abstention_reason.replaceAll("_", " ").toLowerCase()
                  : t("Not computed")}
            </dd>
          </div>
          {face.score_arcface != null && (
            <div>
              <dt>{t("ArcFace score")}</dt>
              <dd>{face.score_arcface.toFixed(3)}</dd>
            </div>
          )}
          {face.score_adaface != null && (
            <div>
              <dt>{t("AdaFace score")}</dt>
              <dd>{face.score_adaface.toFixed(3)}</dd>
            </div>
          )}
          {compared && (
            <div>
              <dt>{t("Threshold calibration")}</dt>
              <dd>{face.calibrated ? t("Calibrated") : t("Provisional")}</dd>
            </div>
          )}
        </dl>
      )}
      <p className="portrait-note">
        {reason}
        {face.qr_size?.length === 2 && ` Native QR portrait ${face.qr_size.join(" × ")} px.`}
      </p>
    </section>
  );
}
