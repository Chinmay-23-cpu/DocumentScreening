import type { Check, Reading, ReviewValues } from "./api";
import { Icon } from "./Icon";
import { t } from "./Preferences";

export function DocumentComparison({
  reading,
  values,
  inspect,
  portraitAltered = false,
  onJumpPortrait,
}: {
  reading: Reading;
  values?: ReviewValues;
  inspect?: (check: Check) => void;
  portraitAltered?: boolean;
  onJumpPortrait?: () => void;
}) {
  const a = reading.assessment;
  const pan = reading.kind === "pan";
  const local = a.local_reference;
  const rows = a.comparison || [];
  const qr = a.checks.find((c) => c.id === "qr");
  const signature = a.checks.find((c) => c.id === "signature");
  const faceCheck = a.checks.find((c) => c.id === "face");
  const format = qr?.measurement.format;
  const source =
    format === "XML_QR"
      ? "Unsigned XML"
      : format === "SECURE_QR"
        ? "Secure QR"
        : pan && format
          ? "PAN QR " + String(format)
          : qr?.measurement.result === "QR_NOT_PRESENT"
            ? "No QR on layout"
            : qr?.measurement.result === "QR_DECODE_FAILED"
              ? "QR unreadable"
              : "QR unavailable";

  const count = rows.filter(
    (r) => r.outcome === "MISMATCH" || r.reference === "Changed",
  ).length;
  const matches = rows.filter((r) => r.outcome === "MATCH").length;

  function cell(text: string, check?: Check) {
    if (!inspect || !check?.region) return text;
    return (
      <button
        type="button"
        title={t("Locate on document")}
        onClick={() => inspect(check)}
      >
        {text} <Icon n="eye" size={13} />
      </button>
    );
  }

  return (
    <section
      className="surface aadhaar-fields"
      aria-label={pan ? "PAN OCR and QR comparison" : "Aadhaar OCR and QR comparison"}
    >
      <header>
        <h2>
          <Icon n="inspect" />
          {pan ? "PAN field comparison" : t("Aadhaar field comparison")}
        </h2>
        <span className={count ? "conflict-count" : ""}>
          {count
            ? count + " " + t(count === 1 ? "issue" : "issues")
            : matches + " / " + rows.length + " " + t("matched")}
        </span>
      </header>
      <table>
        <thead>
          <tr>
            <th>{t("Field")}</th>
            <th>{t("Printed text (OCR)")}</th>
            <th>{t("Decoded QR")}</th>
            {local && <th>Local original</th>}
            <th>{local ? "Result" : t("Result")}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const pair = values?.[r.key];
            const printed = a.checks.find(
              (c) =>
                c.id ===
                "field_" +
                  (r.key === "pan"
                    ? "pan_number"
                    : r.key === "dob_or_doi"
                      ? "dob"
                      : r.key.replace("_other", "").replace("pincode", "address")),
            );
            const regionCheck: Check | undefined = r.region
              ? printed
                ? { ...printed, side: r.side || printed.side, region: r.region }
                : {
                    id: r.key,
                    stage: 10,
                    status: r.outcome === "MISMATCH" ? "FAIL" : "UNCERTAIN",
                    source: "Field comparison",
                    required: false,
                    action: "",
                    side: r.side || "front",
                    explanation: r.label,
                    measurement: {},
                    region: r.region,
                  }
              : undefined;
            const changed = r.reference === "Changed";
            const label = r.note
              ? r.note
              : r.outcome === "MATCH"
                ? "Match"
                : r.outcome === "MISMATCH"
                  ? "Mismatch"
                  : r.outcome === "INVALID"
                    ? "Invalid format"
                    : r.outcome === "FUZZY_MATCH"
                      ? "Needs review"
                      : "Incomplete";
            const rowClass =
              r.outcome === "MISMATCH" || changed
                ? "compare-MISMATCH"
                : r.outcome === "MATCH" || r.reference === "Identical"
                  ? "compare-MATCH"
                  : "compare-" + r.outcome;
            return (
              <tr key={r.key} className={rowClass}>
                <th scope="row">
                  {t(r.label)}
                  <small>{t(r.basis)}</small>
                </th>
                <td>
                  <span className="source-label">
                    {t("Printed text (OCR)")}
                  </span>
                  {cell(
                    pair?.ocr || t(r.printed ? "Withheld" : "Unreadable"),
                    regionCheck,
                  )}
                  <small>
                    {r.side && t(r.side === "back" ? "Back" : "Front")}
                    {r.confidence != null &&
                      " · " + (100 * r.confidence).toFixed(1) + "% OCR"}
                  </small>
                </td>
                <td>
                  <span className="source-label">{t("Decoded QR")}</span>
                  {cell(
                    pair?.qr || t(r.decoded ? "Withheld" : "Unavailable"),
                    r.decoded ? qr : undefined,
                  )}
                </td>
                {local && (
                  <td>
                    <span className="source-label">Local original</span>
                    {pair?.reference || (r.reference === "Identical" ? "Matches upload" : "—")}
                    <small className={changed ? "conflict-count" : ""}>
                      {r.reference || "Unavailable"}
                    </small>
                  </td>
                )}
                <td>
                  {local && <span className="source-label">Result</span>}
                  <strong>
                    <Icon
                      n={
                        r.outcome === "MISMATCH" || changed
                          ? "alert"
                          : r.outcome === "MATCH" || r.reference === "Identical"
                            ? "check"
                            : "minus"
                      }
                      size={14}
                    />
                    {t(label)}
                  </strong>
                  {r.similarity != null && (
                    <small>
                      {r.similarity}% {t("name similarity")}
                    </small>
                  )}
                </td>
              </tr>
            );
          })}
          {faceCheck && faceCheck.status !== "NOT_APPLICABLE" && (() => {
            const fm = faceCheck.measurement as {
              combined?: number | null;
              status?: string | null;
              abstention_reason?: string | null;
              original_face_match?: { status?: string; exact?: boolean; combined?: number | null };
            };
            const origFm = fm.original_face_match;
            const origChanged = portraitAltered || origFm?.status === "DIFFERENT_PERSON_LIKELY";
            const faceDiff = fm.status === "DIFFERENT_PERSON_LIKELY";
            const faceSame = fm.status === "SAME_PERSON_LIKELY";
            const rowTone =
              origChanged || faceDiff
                ? "compare-MISMATCH"
                : faceSame || origFm?.exact
                  ? "compare-MATCH"
                  : "compare-MISSING";
            const scoreLabel =
              fm.combined != null
                ? `${fm.combined.toFixed(3)} cosine`
                : fm.abstention_reason
                  ? fm.abstention_reason.replaceAll("_", " ").toLowerCase()
                  : t("Unavailable");
            return (
              <tr className={rowTone}>
                <th scope="row">
                  {t("Photograph")}
                  <small>{t("Portrait match")}</small>
                </th>
                <td>
                  <span className="source-label">{t("Printed photo")}</span>
                  {onJumpPortrait ? (
                    <button type="button" onClick={onJumpPortrait}>
                      {values?.portrait?.ocr ? t("Available") : t("Inspect")}{" "}
                      <Icon n="eye" size={13} />
                    </button>
                  ) : (
                    t(values?.portrait?.ocr ? "Available" : "See section")
                  )}
                  <small>{scoreLabel}</small>
                </td>
                <td>
                  <span className="source-label">{t("QR photo")}</span>
                  {t(values?.portrait?.qr ? "Available" : "Unavailable")}
                </td>
                {local && (
                  <td>
                    <span className="source-label">{t("Local original")}</span>
                    {origFm?.exact
                      ? t("Pixel-identical")
                      : origFm?.combined != null
                        ? `${origFm.combined.toFixed(3)} cosine`
                        : values?.portrait?.reference
                          ? t("Available")
                          : portraitAltered
                            ? t("Changed")
                            : t("Identical")}
                    <small className={origChanged ? "conflict-count" : ""}>
                      {t(origChanged ? "Changed" : "Enrolled")}
                    </small>
                  </td>
                )}
                <td>
                  <span className="source-label">{t("Result")}</span>
                  <strong>
                    <Icon
                      n={
                        origChanged || faceDiff
                          ? "alert"
                          : faceSame || origFm?.exact
                            ? "check"
                            : "minus"
                      }
                      size={14}
                    />
                    {t(
                      portraitAltered
                        ? "Altered"
                        : faceDiff || origFm?.status === "DIFFERENT_PERSON_LIKELY"
                          ? "Mismatch"
                          : faceSame
                            ? "Match"
                            : origFm?.exact
                              ? "Original match"
                              : "See details",
                    )}
                  </strong>
                </td>
              </tr>
            );
          })()}
        </tbody>
      </table>
      <footer>
        <span>
          {t(source)}
          {!!format &&
            qr &&
            " · " + t(qr.side === "back" ? "Back" : "Front")}{" "}
          · {t("Signature")}{" "}
          {signature?.status === "PASS"
            ? t("Passed")
            : signature?.status === "FAIL"
              ? t("Failed")
              : t("Unavailable")}
        </span>
        <span>
          {t(
            values
              ? "Values are visible only during this inspection."
              : "Values were discarded. Reupload to compare the text again.",
          )}
        </span>
      </footer>
    </section>
  );
}
