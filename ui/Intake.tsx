import { useState, useRef, useEffect, useMemo, Suspense } from "react";
import { Demo, type Props } from "./Demo";
import { Icon } from "./Icon";
import {
  api,
  type Case,
  type Job,
  type Layer,
  type ReviewValues,
  type Reading,
} from "./api";
import { CardViewer, PipelineView } from "./PipelineView";
import { t } from "./Preferences";
import "./inspection.css";

function usePreview(file?: File) {
  const [url, set] = useState<string>();
  useEffect(() => {
    const next = file && URL.createObjectURL(file);
    set(next);
    return () => {
      if (next) URL.revokeObjectURL(next);
    };
  }, [file]);
  return url;
}
type PrecheckItem = {
  label: string;
  passed: boolean;
  status: "PASS" | "WARNING" | "BLURRY" | "FAILED" | "INVALID";
  is_blurry: boolean;
  laplacian_var?: number;
  threshold?: number;
  resolution?: string;
  message: string;
  view?: { src: string; width: number; height: number };
};
type PrecheckResult = {
  ok: boolean;
  blocked: boolean;
  duplicate: boolean;
  checks: PrecheckItem[];
  message: string;
};

function Slot({
  label,
  url,
  choose,
  check,
  checking,
  compact,
}: {
  label: string;
  url?: string;
  choose: (f?: FileList) => void;
  check?: PrecheckItem;
  checking?: boolean;
  compact?: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <div className="file-slot">
      <h3>{label}</h3>
      <div
        className={
          "dropzone" +
          (over ? " over" : "") +
          (check && !check.passed ? " bad" : "")
        }
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          choose(e.dataTransfer.files);
        }}
      >
        <input
          type="file"
          ref={input}
          hidden
          accept=".png,.jpg,.jpeg,.jfif,.webp,.bmp,.gif,.avif,.jp2,.j2k,.jpx,.ppm,.pgm,.pbm,.pnm,.qoi,.tga,.ico,image/png,image/jpeg,image/webp,image/bmp,image/gif,image/avif,image/jp2,image/x-icon"
          aria-label={label}
          onChange={(e) => {
            if (e.target.files?.length) choose(e.target.files);
            e.target.value = "";
          }}
        />
        {url ? (
          <>
            {!compact && <img src={url} alt={label + " preview"} />}
            {checking ? (
              <span className="precheck-pill pending">
                {t("Checking image quality…")}
              </span>
            ) : check ? (
              <span
                className={
                  "precheck-pill " +
                  (check.passed
                    ? check.status === "WARNING"
                      ? "warn"
                      : "good"
                    : "bad")
                }
              >
                {check.passed
                  ? `${check.status === "WARNING" ? "Clear · glare warning" : "Clear"}${check.resolution ? ` · ${check.resolution}` : ""}${check.laplacian_var != null ? ` · sharpness ${Math.round(check.laplacian_var)}` : ""}`
                  : check.is_blurry
                    ? `Blurry (${check.laplacian_var?.toFixed(1) ?? "?"} / min ${check.threshold ?? 45}) — upload a clear photo`
                    : check.message}
              </span>
            ) : null}
            <div className="row">
              <button className="link" onClick={() => input.current?.click()}>
                {t("Replace")}
              </button>
              <button className="link" onClick={() => choose()}>
                {t("Remove")}
              </button>
            </div>
          </>
        ) : (
          <button className="choose" onClick={() => input.current?.click()}>
            <Icon n="cloudUp" size={32} />
            <b>{t("Choose image")}</b>
            <span>{t("or drag and drop here")}</span>
          </button>
        )}
      </div>
    </div>
  );
}

export function Intake(props: Props) {
  const { c, run, ensureCase, update, busy } = props;
  const [demo, setDemo] = useState(
    !!c?.documents.length &&
      !c.screenings?.length &&
      !c.jobs?.some((j) => j.state === "running"),
  );
  const [kind, setKind] = useState("aadhaar"),
    [files, setFiles] = useState<File[]>([]);
  const [problem, setProblem] = useState(""),
    [retry, setRetry] = useState<string>();
  const [reading, setReading] = useState<Reading | undefined>(
    c?.screenings?.at(-1),
  );
  const [job, setJob] = useState<Job | undefined>(
    c?.jobs?.find((j) => j.state === "running"),
  );
  const [layers, setLayers] = useState<Layer[]>([]);
  const [values, setValues] = useState<ReviewValues>();
  const [live, setLive] = useState("");
  const [precheck, setPrecheck] = useState<PrecheckResult | null>(null);
  const [checking, setChecking] = useState(false);
  const [previewSide, setPreviewSide] = useState("front");
  const frontUrl = usePreview(files[0]);
  const backUrl = usePreview(files[1]);
  const views = useMemo(() => Object.fromEntries(
    (precheck?.checks || []).flatMap((check) => check.view ? [[check.label, check.view]] : []),
  ), [precheck]);
  const front = views.front?.src || frontUrl;
  const back = views.back?.src || backUrl;
  const base = job && "/cases/" + job.case_id + "/jobs/" + job.id;
  useEffect(() => {
    const f0 = files[0],
      f1 = kind === "aadhaar" ? files[1] : undefined;
    if (!f0 && !f1) {
      setPrecheck(null);
      setChecking(false);
      return;
    }
    const ctrl = new AbortController();
    setChecking(true);
    setPrecheck(null);
    const form = new FormData();
    form.append("doc_type", kind);
    if (f0) form.append("front", f0);
    if (f1) form.append("back", f1);
    api<PrecheckResult>("/precheck", "POST", form, ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setPrecheck(res);
        setProblem(res.blocked || res.duplicate ? res.message : "");
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setPrecheck(null);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setChecking(false);
      });
    return () => ctrl.abort();
  }, [files, kind]);
  useEffect(() => {
    if (!base) return;
    let disposed = false,
      finished = false,
      timer = 0;
    const source = window.EventSource
      ? new EventSource("/api" + base + "/events")
      : null;
    const receive = async (next: Job) => {
      if (disposed || finished) return;
      if (next.state === "running") {
        setProblem("");
        setJob(next);
        return;
      }
      finished = true;
      source?.close();
      try {
        const fresh = await api<Case>("/cases/" + next.case_id);
        if (disposed) return;
        update(fresh);
        const result = fresh.screenings?.find((r) => r.id === next.id);
        if (result) {
          setReading(result);
          setProblem("");

        } else
          setProblem(
            next.state === "cancelled"
              ? "Verification cancelled."
              : "Verification stopped. Check the case and retry.",
          );
      } catch {
        setProblem("Reload the case to recover the latest evidence.");
      } finally {
        setJob(undefined);
      }
    };
    const poll = async () => {
      if (disposed || finished) return;
      try {
        await receive(await api<Job>(base));
      } catch {
        setProblem("Progress unavailable. Reconnecting…");
      }
      if (!disposed && !finished) timer = window.setTimeout(poll, 1200);
    };
    if (!source) void poll();
    else {
      source.onmessage = (e) => void receive(JSON.parse(e.data));
      source.onerror = () => {
        source?.close();
        void poll();
      };
    }
    return () => {
      disposed = true;
      source?.close();
      clearTimeout(timer);
    };
  }, [base]);
  useEffect(() => {
    if (!reading || !c?.id || job) return;
    const controller = new AbortController();
    api<{ layers: Layer[]; values: ReviewValues }>(
      "/cases/" + c.id + "/jobs/" + reading.id + "/preview", "GET", undefined, controller.signal,
    ).then((preview) => {
      if (controller.signal.aborted) return;
      setLayers(preview.layers);
      setValues(Object.keys(preview.values).length ? preview.values : undefined);
      setLive(reading.id);
    }).catch(() => {});
    return () => controller.abort();
  }, [reading?.id, c?.id, job?.id]);
  function choose(i: number, list?: FileList) {
    if (busy) return;
    setProblem("");
    const file = list?.[0];
    if (list && list.length !== 1)
      return setProblem("Choose one image per side.");
    const allowedExt =
      /\.(png|jpe?g|jfif|webp|bmp|gif|avif|jp2|j2k|jpx|ppm|pgm|pbm|pnm|qoi|tga|ico)$/i;
    const hasExt = /\.[^./\\]+$/.test(file?.name || "");
    const allowedNoExt =
      !hasExt &&
      /^image\//i.test(file?.type || "") &&
      !/svg|tiff/i.test(file?.type || "");
    if (
      file &&
      ((!(allowedExt.test(file.name) || allowedNoExt)) ||
        !file.size ||
        file.size > 10485760)
    )
      return setProblem(
        "Choose a supported single-frame image (PNG, JPG, WEBP, BMP, GIF, AVIF, JP2, PPM, QOI, TGA, or ICO) up to 10 MiB.",
      );
    setPrecheck(null);
    setFiles((old) => {
      const next = old.slice();
      if (file) next[i] = file;
      else delete next[i];
      return next;
    });
    if (file) setPreviewSide(i === 0 ? "front" : "back");
  }
  function start() {
    void run(async () => {
      setProblem("");
      let checkResult = precheck;
      if (!checkResult) {
        const checkForm = new FormData();
        checkForm.append("doc_type", kind);
        checkForm.append("front", files[0]);
        if (kind === "aadhaar") checkForm.append("back", files[1]);
        try {
          checkResult = await api<PrecheckResult>("/precheck", "POST", checkForm);
          setPrecheck(checkResult);
        } catch {
          checkResult = null;
        }
      }
      if (checkResult && (checkResult.blocked || checkResult.duplicate)) {
        setProblem(checkResult.message);
        return;
      }
      const target = await ensureCase(new AbortController().signal);
      const form = new FormData();
      form.append("front", files[0]);
      if (kind === "aadhaar") form.append("back", files[1]);
      form.append("version", String(target.version));
      form.append("doc_type", kind);
      if (retry) form.append("retry", retry);
      const next = await api<Job>(
        "/cases/" + target.id + "/jobs/" + crypto.randomUUID(),
        "POST",
        form,
      );
      setJob(next);
    }, "Submitting images…");
  }
  function add(r?: Reading) {
    setRetry(r?.id);
    setReading(undefined);
    setLayers([]);
    setValues(undefined);
    setLive("");
    setProblem("");
    setPrecheck(null);
    setFiles([]);
    setKind(r?.kind || "aadhaar");
  }
  if (demo)
    return (
      <>
        {!busy && (
          <button className="link demo-link" onClick={() => setDemo(false)}>
            ← {t("Document upload")}
          </button>
        )}
        <Demo {...props} />
      </>
    );
  if (job || reading) {
    const available = job || reading?.id === live;
    const original = (side: string) => layers.find((layer) => layer.side === side && layer.id.startsWith("original_"));
    const sizes = { ...views };
    for (const side of ["front", "back"]) {
      const layer = original(side);
      if (layer?.width && layer.height) sizes[side] = { src: layer.src, width: layer.width, height: layer.height };
    }
    return (
      <div className="inspect-wrap">
        {problem && <p role="alert">{problem}</p>}
        <PipelineView
          key={job?.id || reading?.id}
          reading={job ? undefined : reading}
          job={job}
          caseId={c?.id}
          caseVersion={reading?.version ?? c?.version}
          caseStatus={c?.status}
          actions={!job && reading && (
            <div className="casebar">
              {c?.screenings && c.screenings.length > 1 && (
                <select
                  aria-label="Document version"
                  value={reading.id}
                  onChange={(e) => {
                    const next = c.screenings?.find(
                      (r) => r.id === e.target.value,
                    );
                    if (next) {
                      add();
                      setReading(next);
                    }
                  }}
                >
                  {c.screenings.map((r) => (
                    <option key={r.id} value={r.id}>
                      v{r.version} · {r.kind.toUpperCase()}{" "}
                      {r.assessment.rejected ? " · " + t("Rejected") : ""}
                    </option>
                  ))}
                </select>
              )}
              <button className="btn" onClick={() => add()}>
                {t("Add document to case")}
              </button>
              <button className="btn" onClick={() => add(reading)}>
                {t("Retry with reupload")}
              </button>
              <a className="btn primary" href={"#evidence/" + c?.id}>
                {t("Review case")}
              </a>
            </div>
          )}
          front={front || (available ? original("front")?.src : undefined)}
          back={back || (available ? original("back")?.src : undefined)}
          layers={available ? layers.filter((layer) => !layer.id.startsWith("original_")) : []}
          values={available && !job ? values : undefined}
          originalSizes={sizes}
          cancel={() =>
            void run(async () => {
              await api(base + "/cancel", "POST");
            })
          }
        />
      </div>
    );
  }
  const previewing = !!(front || back);
  const pendingSide = previewSide === "back" && back || !front ? "back" : "front";
  return (
    <div className={previewing ? "inspect-wrap intake-preview" : "intake-new"}>
      {previewing && (
        <section className="surface viewer-surface">
          <header><h2><Icon n="cube" />{t("Document view")}</h2></header>
          <Suspense fallback={<p className="no-image">Loading viewer…</p>}>
            <CardViewer front={front} back={back} side={pendingSide} onSide={setPreviewSide} originalSizes={views}
              regions={[]} running={false} />
          </Suspense>
        </section>
      )}
      <div className="intake-controls">
      <section className="surface intake-form">
        <header>
          <h2>{t("Document type")}</h2>
          {c && (
            <small>
              {c.id} · v{c.version}
            </small>
          )}
        </header>
        <div className="type-options">
          {["aadhaar", "pan"].map((k) => (
            <button
              key={k}
              aria-pressed={kind === k}
              disabled={busy || (!!retry && kind !== k)}
              onClick={() => {
                if (kind !== k) {
                  setKind(k);
                  setFiles([]);
                  setPrecheck(null);
                  setProblem("");
                }
              }}
            >
              <Icon n={k === "pan" ? "doc" : "stack"} size={23} />
              <span>
                {t(k === "pan" ? "PAN Card" : "Aadhaar Card")}
                <small>
                  {t(k === "pan" ? "Single image" : "Front and back")}
                </small>
              </span>
              <i>{kind === k && <Icon n="check" size={14} />}</i>
            </button>
          ))}
        </div>
        <div className={"upload-slots " + kind}>
          <Slot
            label={t(kind === "pan" ? "PAN image" : "Front Side")}
            url={front}
            choose={(l) => choose(0, l)}
            checking={checking && !!files[0]}
            compact={previewing}
            check={precheck?.checks.find((item) => item.label === "front")}
          />
          {kind === "aadhaar" && (
            <Slot
              label={t("Back Side")}
              url={back}
              choose={(l) => choose(1, l)}
              checking={checking && !!files[1]}
              compact={previewing}
              check={precheck?.checks.find((item) => item.label === "back")}
            />
          )}
        </div>
        <small>
          PNG, JPG, WEBP, BMP, GIF, AVIF, JP2 &amp; more · 10 MiB {t("per image")}
        </small>
        {problem && <p role="alert">{problem}</p>}
        <footer>
          <span>
            <Icon n="lock" size={16} />
            {t("Images stay on this device")}
          </span>
          <button
            className="btn primary"
            disabled={
              busy ||
              !front ||
              (kind === "aadhaar" && !back) ||
              Boolean(precheck?.blocked)
            }
            onClick={start}
          >
            <Icon n="scan" />
            {t("Start Verification")}
          </button>
        </footer>
      </section>
      <div className="demo-row">
        {c?.screenings?.length ? (
          <button
            className="link"
            onClick={() => {
              add();
              setReading(c.screenings?.at(-1));
            }}
          >
            {t("Return to result")}
          </button>
        ) : (
          <button
            className="link"
            disabled={busy}
            onClick={() => {
              setFiles([]);
              setDemo(true);
            }}
          >
            <Icon n="folder" size={17} />
            {t("Synthetic demo")}
          </button>
        )}
      </div>
      </div>
    </div>
  );
}
