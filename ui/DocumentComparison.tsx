import type { Check, Reading, ReviewValues } from "./api";
import { Icon } from "./Icon";
import { t } from "./Preferences";

const outcomes: Record<string, string> = {
  MATCH: "Match",
  MISMATCH: "Mismatch",
  MISSING: "Incomplete",
  INVALID: "Invalid format",
  FUZZY_MATCH: "Needs review",
};

export function DocumentComparison({
  reading, values, inspect, selectedField,
}: {
  reading: Reading;
  values?: ReviewValues;
  inspect?: (check: Check) => void;
  selectedField?: string;
}) {
  const { comparison: rows = [], checks } = reading.assessment;
  const pan = reading.kind === "pan";
  const qr = checks.find((check) => check.id === "qr");
  const signature = checks.find((check) => check.id === "signature");
  const format = qr?.measurement.format;
  const qrSource = format === "XML_QR" ? "Legacy XML QR"
    : format === "SECURE_QR" ? "Secure QR"
    : pan && format ? "PAN QR " + String(format) : "QR format unavailable";
  const conflicts = rows.filter((row) => row.outcome === "MISMATCH").length;
  const matches = rows.filter((row) => row.outcome === "MATCH").length;

  function locate(text: string, check?: Check) {
    if (!check?.region || !inspect) return text;
    return <button type="button" title={t("Locate on document")} onClick={() => inspect(check)}>
      {text} <Icon n="eye" size={13} />
    </button>;
  }

  const hasFieldValues = rows.some((row) => Boolean(values?.[row.key]?.ocr || values?.[row.key]?.qr));
  return (
    <section className="surface aadhaar-fields" aria-label={pan ? "PAN OCR and QR comparison" : "Aadhaar OCR and QR comparison"}>
      <header>
        <h2><Icon n="inspect" />{t(pan ? "PAN field comparison" : "Aadhaar field comparison")}</h2>
        <span className={conflicts ? "conflict-count" : ""}>
          {conflicts ? `${conflicts} ${conflicts === 1 ? "mismatch" : "mismatches"}` : `${matches} of ${rows.length} fields matched`}
        </span>
      </header>
      {rows.length ? <table>
        <thead><tr>
          <th scope="col">{t("Field")}</th>
          <th scope="col">{t("Printed text (OCR)")}</th>
          <th scope="col">{t("Decoded QR")}</th>
          <th scope="col">{t("Result")}</th>
        </tr></thead>
        <tbody>
          {rows.map((row) => {
            const pair = values?.[row.key];
            const printed: Check | undefined = row.region ? {
              id: row.key, stage: 10, status: row.outcome === "MISMATCH" ? "FAIL" : "PASS",
              side: row.side || "front", region: row.region, required: false,
              source: "OCR", action: "", explanation: row.label, measurement: {},
            } : undefined;
            return (
              <tr key={row.key} className={`compare-${row.outcome}${selectedField === row.key ? " selected-field" : ""}`}
                aria-current={selectedField === row.key ? "true" : undefined}>
                <th scope="row">{t(row.label)}<small>{t(row.basis)}</small></th>
                <td>
                  <span className="source-label">{t("Printed text (OCR)")}</span>
                  {locate(pair?.ocr || t(row.printed ? "Withheld" : "Unreadable"), printed)}
                  <small>{row.side && t(row.side === "back" ? "Back" : "Front")}
                    {row.confidence != null && ` · ${(100 * row.confidence).toFixed(1)}% OCR`}
                  </small>
                </td>
                <td>
                  <span className="source-label">{t("Decoded QR")}</span>
                  {locate(pair?.qr || t(row.decoded ? "Withheld" : "Unavailable"), row.decoded ? qr : undefined)}
                </td>
                <td>
                  <span className="source-label">{t("Result")}</span>
                  <strong>{t(outcomes[row.outcome] || "Unavailable")}</strong>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table> : <p className="comparison-empty">No comparable fields were returned.</p>}
      <footer>
        <span>{qrSource}{qr?.side && ` · ${qr.side === "back" ? "Back" : "Front"}`}
          {" · "}{t("Signature")} {t(signature?.status === "PASS" ? "Passed" : signature?.status === "FAIL" ? "Failed" : "Unavailable")}
        </span>
        <span>{t(hasFieldValues ? "Values are visible only during this inspection." : "Values were discarded. Reupload to compare the text again.")}</span>
      </footer>
    </section>
  );
}
