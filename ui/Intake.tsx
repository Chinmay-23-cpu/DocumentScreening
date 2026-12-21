import { useReveal } from "./motion";
import { t as tr } from "./Preferences";
import { useRef, useState } from "react";
import { api, ApiError, type Case, type Sample } from "./api";
import { DocumentPreview } from "./DocumentPreview";
import { Icon } from "./Icon";

type Props = {
  c: Case | null;
  ensureCase: (signal: AbortSignal) => Promise<Case>;
  update: (c: Case) => void;
  run: (work: () => Promise<void>, message?: string) => Promise<void>;
  busy: boolean;
};
type Input = { file: File } | { sample: Sample };

type Verification = {
  id: string;
  caseId?: string;
  controller: AbortController;
  cancelRequested: boolean;
};

type ScreenStageResult = {
  pipeline: string[];
  doc_type: string;
  stage_1_ocr: {
    source?: string;
    duration_ms?: number;
    ocr?: Record<string, string | null> | null;
    qr?: Record<string, string | null> | null;
    match?: { overall?: string; qr_format?: string | null; qr_source?: string | null; fields?: Record<string, { ocr?: string | null; qr?: string | null; status?: string; score?: number | null }> };
    photo_match?: { status?: string; combined?: number | null; score_adaface?: number | null; score_arcface?: number | null; quality_flags?: string[]; card_photo?: string | null; qr_photo?: string | null };
    warnings?: string[];
  };
  stage_2_ssim: {
    mode: string;
    duration_ms?: number;
    mean_ssim?: number | null;
    diff_regions?: number[][];
    diff_preview?: string | null;
    boxes_preview?: string | null;
    note?: string;
  };
};

export function Intake({c, ensureCase, update, run, busy}: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging,setDragging] = useState(false);
  const [samples,setSamples] = useState<Sample[] | null>(null);
  const [sampleId,setSampleId] = useState("");
  const active = useRef<Verification | null>(null);
  const [pending,setPending] = useState(false);
  const [cancelling,setCancelling] = useState(false);
  const [adding,setAdding] = useState(false);
  const [problem,setProblem] = useState("");
  const [realOpen,setRealOpen] = useState(false);
  const [realFront,setRealFront] = useState<File | null>(null);
  const [realBack,setRealBack] = useState<File | null>(null);
  const [realLoading,setRealLoading] = useState(false);
  const [realErr,setRealErr] = useState("");
  const [realResult,setRealResult] = useState<ScreenStageResult | null>(null);
  const latest = c?.documents.at(-1);
  const attempt = latest?.attempts.at(-1);
  async function runOcrThenSsim(e: React.FormEvent) {
    e.preventDefault();
    if (!realFront || realLoading) return;
    setRealErr("");
    setRealResult(null);
    setRealLoading(true);
    try {
      const body = new FormData();
      body.append("front", realFront);
      if (realBack) body.append("back", realBack);
      const data = await api<ScreenStageResult>("/screen", "POST", body);
      setRealResult(data);
    } catch (err) {
      setRealErr(err instanceof Error ? err.message : "OCR → SSIM screening failed.");
    } finally {
      setRealLoading(false);
    }
  }
  function screen(source: Input) {
    if (busy) return;
    setProblem("");
    if ("file" in source) {
      if (!/\.(png|jpe?g)$/i.test(source.file.name) && !["image/jpeg","image/png"].includes(source.file.type)) {
        setProblem("Choose a synthetic PNG or JPEG image.");
        return;
      }
      if (source.file.size > 900 * 1024 || !source.file.size) {
        setProblem("Choose a non-empty image of 900 KiB or less.");
        return;
      }
    }
    void run(async () => {
      setSamples(null);
      const job: Verification = {id:crypto.randomUUID(), controller:new AbortController(), cancelRequested:false};
      active.current = job;
      setCancelling(false);
      setPending(true);
      try {
        const target = await ensureCase(job.controller.signal);
        if (job.controller.signal.aborted) return;
        job.caseId = target.id;
        const base = "/cases/" + encodeURIComponent(target.id);
        const query = "?verification_id=" + job.id;
        let screened: Case;
        if ("file" in source) {
          const body = new FormData();
          body.append("file",source.file);
          body.append("version",String(target.version));
          screened = await api<Case>(base+"/upload"+query,"POST",body,job.controller.signal);
        } else {
          screened = await api<Case>(base+"/samples"+query,"POST",{sample_id: source.sample.id, version: target.version},job.controller.signal);
        }
        update(screened);
        setAdding(job.cancelRequested);
        if (job.cancelRequested) setProblem("Verification had already finished. The document was saved in History.");
      } catch (err) {
        if (job.controller.signal.aborted || (err instanceof ApiError && err.status===410)) {
          setAdding(!!latest);
          return;
        }
        setProblem("Screening could not finish. Check the error and try again.");
        throw err;
      } finally {
        active.current = null;
        setPending(false);
        setCancelling(false);
      }
    }, "Screening document…");
  }
  async function cancel() {
    const job = active.current;
    if (!job || job.cancelRequested) return;
    job.cancelRequested = true;
    setCancelling(true);
    setProblem("");
    if (!job.caseId) {
      job.controller.abort();
      setPending(false);
      setAdding(!!latest);
      return;
    }
    try {
      const result = await api<{state:"cancelled"|"finished"}>(
        "/cases/"+encodeURIComponent(job.caseId)+"/verifications/"+job.id+"/cancel","POST"
      );
      if (result.state==="cancelled") job.controller.abort();
    } catch (error) {
      if (active.current!==job) return;
      job.cancelRequested = false;
      setCancelling(false);
      setProblem(error instanceof Error ? error.message : "Cancellation failed. Try again.");
    }
  }
  function library() {
    if (samples) { setSamples(null); return; }
    void run(async () => {
      const items = await api<Sample[]>("/samples");
      setSamples(items); setSampleId(items[0]?.id ?? "");
    }, "Loading sample library…");
  }
  const scanPanel=useReveal<HTMLElement>("h2,.scan-readout",pending);
  if (pending) return <div className="intake-stage">
    <section ref={scanPanel} className="verification-card" aria-labelledby="verification-title">
      <div className="scan-emblem" aria-hidden="true"><span><Icon n="shield" size={24}/></span></div>
      <h2 id="verification-title">{tr("Analyzing document with AI…")}</h2>
      <p>{tr("Checking the document image, extracting printed fields, and examining visual tamper indicators.")}</p>
      <div className="scan-readout">
        <div className="scan-caption"><strong>{tr("Forensic heuristics scan")}</strong><span>{tr("Running")}</span></div>
        <div className="scan-track" role="progressbar" aria-label={tr("Document analysis in progress")}><i/></div>
        <div className="scan-caption"><span><Icon n="activity" size={13}/> {tr("Local verification")}</span><span>{tr("In progress")}</span></div>
      </div>
      <button className="detail-toggle" disabled={cancelling} onClick={()=>void cancel()}>{tr(cancelling?"Cancelling…":"Cancel Verification")}</button>
      {problem&&<p className="inline-error" role="alert">{tr(problem)}</p>}
    </section>
  </div>;

  if (latest && !adding) return <div className="result-area">
    <section className="result-card" aria-label={tr("Screening result")}>
      <DocumentPreview key={latest.id+"-"+latest.version} caseId={c!.id} doc={latest}>
        <p className="result-status" role="status">{attempt?.state==="Failed"?attempt.detail:tr(latest.type)+" · "+tr("Screening complete")}</p>
        <button className="btn" disabled={busy} onClick={()=>{setAdding(true);setProblem("");}}>{tr("Add document to case")}</button>
      </DocumentPreview>
    </section>
  </div>;

  return <div className="intake-stage">
    <section aria-labelledby="upload-title" className={"upload-card"+(dragging?" dragging":"")}
      onDragOver={e=>{e.preventDefault();if(!busy)setDragging(true);}}
      onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget as Node))setDragging(false);}}
      onDrop={e=>{e.preventDefault();setDragging(false);const file=e.dataTransfer.files[0];if(file)screen({file});}}>
      <div className="upload-emblem"><Icon n="cloudUp" size={32}/></div>
      <h2 id="upload-title">{tr("Upload file")}</h2>
      <p>{tr("Drag and drop a bundled synthetic identity document here, browse local files, or")} <button className="sample-link" aria-expanded={!!samples} disabled={busy} onClick={library}>{tr("load a sample")}</button>.</p>
      <input ref={input} className="sr-only" aria-label={tr("Image file")} type="file" tabIndex={-1} disabled={busy} accept="image/png,image/jpeg"
        onChange={e=>{const file=e.target.files?.[0];e.target.value="";if(file)screen({file});}}/>
      <button className="browse-button" disabled={busy} onClick={()=>input.current?.click()}>{tr("Browse Secure Files")}</button>
      <button type="button" className="sample-link" aria-expanded={realOpen} style={{marginTop:"0.75rem",display:"block"}}
        onClick={()=>setRealOpen(v=>!v)}>
        {realOpen ? "Hide OCR → SSIM Screener" : "Screen Aadhaar / PAN (OCR → SSIM)"}
      </button>
      {samples&&<form className="sample-form" onSubmit={e=>{e.preventDefault();const sample=samples.find(s=>s.id===sampleId);if(sample)screen({sample});}}>
        <label htmlFor="sample-choice">{tr("Sample")}</label>
        <select id="sample-choice" value={sampleId} onChange={e=>setSampleId(e.target.value)}>{samples.map(s=><option key={s.id} value={s.id}>{s.title}</option>)}</select>
        <button type="submit" className="btn" disabled={!sampleId||busy}>{tr("Screen sample")}</button>
      </form>}
      {realOpen&&<form className="sample-form" onSubmit={e=>void runOcrThenSsim(e)} style={{flexDirection:"column",alignItems:"stretch",gap:"0.6rem",textAlign:"left",marginTop:"0.75rem"}}>
        <label style={{fontSize:"0.85rem"}}>Front image (required)
          <input type="file" accept="image/*" required onChange={e=>setRealFront(e.target.files?.[0] ?? null)} style={{display:"block",marginTop:"0.25rem"}}/>
        </label>
        <label style={{fontSize:"0.85rem"}}>Back image (Aadhaar QR, optional)
          <input type="file" accept="image/*" onChange={e=>setRealBack(e.target.files?.[0] ?? null)} style={{display:"block",marginTop:"0.25rem"}}/>
        </label>
        <button type="submit" className="btn" disabled={!realFront||realLoading}>
          {realLoading ? "Running OCR → SSIM…" : "Run OCR → SSIM"}
        </button>
        {realErr&&<p className="inline-error" role="alert">{realErr}</p>}
        {realResult&&<div style={{fontSize:"0.84rem",borderTop:"1px solid rgba(148,163,184,0.3)",paddingTop:"0.6rem",display:"grid",gap:"0.5rem"}}>
          <div><strong>Pipeline:</strong> {realResult.pipeline.join(" → ").toUpperCase()} · <strong>Type:</strong> {realResult.doc_type}</div>
          <div>
            <strong>Stage 1 (OCR + QR + Face):</strong> {realResult.stage_1_ocr.match?.overall ?? "COMPLETE"}
            {realResult.stage_1_ocr.duration_ms !== undefined ? ` · ${realResult.stage_1_ocr.duration_ms} ms` : ""}
          </div>
          {realResult.stage_1_ocr.ocr&&<div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:"0.25rem 0.75rem"}}>
            {["name","dob","gender","last4"].map(k=><div key={k}>
              <span style={{opacity:0.75}}>{k.toUpperCase()}:</span>{" "}
              OCR <strong>{realResult.stage_1_ocr.ocr?.[k] ?? "—"}</strong>{" / "}
              QR <strong>{realResult.stage_1_ocr.qr?.[k] ?? "—"}</strong>
            </div>)}
          </div>}
          {realResult.stage_1_ocr.photo_match&&<div style={{display:"flex",gap:"0.75rem",alignItems:"center",flexWrap:"wrap"}}>
            {realResult.stage_1_ocr.photo_match.card_photo&&<img src={realResult.stage_1_ocr.photo_match.card_photo} alt="Card portrait" style={{width:84,height:96,objectFit:"contain",borderRadius:6,background:"#1e293b"}}/>}
            {realResult.stage_1_ocr.photo_match.qr_photo&&<img src={realResult.stage_1_ocr.photo_match.qr_photo} alt="QR portrait" style={{width:84,height:96,objectFit:"contain",borderRadius:6,background:"#1e293b"}}/>}
            <div>
              <div><strong>Face Match:</strong> {realResult.stage_1_ocr.photo_match.status ?? "—"}</div>
              <div>Combined: {realResult.stage_1_ocr.photo_match.combined ?? "—"} · ArcFace: {realResult.stage_1_ocr.photo_match.score_arcface ?? "—"} · AdaFace: {realResult.stage_1_ocr.photo_match.score_adaface ?? "—"}</div>
              {realResult.stage_1_ocr.photo_match.quality_flags?.length ? <div style={{opacity:0.8}}>Flags: {realResult.stage_1_ocr.photo_match.quality_flags.join(", ")}</div> : null}
            </div>
          </div>}
          <div>
            <strong>Stage 2 (SSIM):</strong> {realResult.stage_2_ssim.mode}
            {typeof realResult.stage_2_ssim.mean_ssim === "number" ? ` · mean=${realResult.stage_2_ssim.mean_ssim.toFixed(4)}` : ""}
            {realResult.stage_2_ssim.duration_ms !== undefined ? ` · ${realResult.stage_2_ssim.duration_ms} ms` : ""}
            {realResult.stage_2_ssim.note ? <div style={{opacity:0.8}}>{realResult.stage_2_ssim.note}</div> : null}
            {realResult.stage_2_ssim.diff_preview&&<img src={realResult.stage_2_ssim.diff_preview} alt="SSIM map" style={{marginTop:"0.35rem",maxWidth:180,borderRadius:6,border:"1px solid rgba(148,163,184,0.35)"}}/>}
          </div>
        </div>}
      </form>}
      {problem&&<p className="inline-error" role="alert">{tr(problem)}</p>}
      {adding&&<button className="sample-link return-result" onClick={()=>setAdding(false)}>{tr("Return to result")}</button>}
    </section>
  </div>;
}
