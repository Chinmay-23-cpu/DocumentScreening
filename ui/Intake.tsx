import { useRef, useState } from "react";
import { api, ApiError, type Case, type Sample } from "./api";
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

function DocumentModel() {
  return <div className="model" aria-hidden="true">
    <div className="model-shadow"/>
    <div className="model-guide"/>
    <div className="plate plate-bottom"/>
    <div className="plate plate-middle"/>
    <div className="plate plate-top">
      <div className="plate-head"><Icon n="globe" size={17}/><b/><i/></div>
      <div className="plate-data"><div className="id-photo"><Icon n="user" size={46}/></div>
        <div className="id-fields"><b/><i/><i/><i/><i/></div><div className="id-seal"><Icon n="globe" size={22}/></div></div>
      <div className="id-machine"/>
    </div>
  </div>;
}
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
  const latest = c?.documents.at(-1);
  const attempt = latest?.attempts.at(-1);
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
  if (pending) return <div className="intake-stage">
    <section className="verification-card" aria-labelledby="verification-title">
      <div className="scan-emblem" aria-hidden="true"><span><Icon n="shield" size={24}/></span></div>
      <h2 id="verification-title">Analyzing document with AI…</h2>
      <p>Checking the document image, extracting printed fields, and examining visual tamper indicators.</p>
      <div className="scan-readout">
        <div className="scan-caption"><strong>Forensic heuristics scan</strong><span>Running</span></div>
        <div className="scan-track" role="progressbar" aria-label="Document analysis in progress"><i/></div>
        <div className="scan-caption"><span><Icon n="activity" size={13}/> Local verification</span><span>In progress</span></div>
      </div>
      <button className="detail-toggle" disabled={cancelling} onClick={()=>void cancel()}>{cancelling?"Cancelling…":"Cancel Verification"}</button>
      {problem&&<p className="inline-error" role="alert">{problem}</p>}
    </section>
  </div>;

  if (latest && !adding) return <div className="result-area">
    <section className="result-card" aria-labelledby="result-title">
      <DocumentModel/><span className="status-tag neutral">Placeholder</span>
      <h2 id="result-title">3D document preview</h2>
      <p>The interactive 3D document will appear here.</p>
      <p className="result-status" role="status">{attempt?.state==="Failed"?attempt.detail:latest.type+" · Screening complete"}</p>
      <button className="btn" disabled={busy} onClick={()=>{setAdding(true);setProblem("");}}>Add document to case</button>
    </section>
  </div>;

  return <div className="intake-stage">
    <section aria-labelledby="upload-title" className={"upload-card"+(dragging?" dragging":"")}
      onDragOver={e=>{e.preventDefault();if(!busy)setDragging(true);}}
      onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget as Node))setDragging(false);}}
      onDrop={e=>{e.preventDefault();setDragging(false);const file=e.dataTransfer.files[0];if(file)screen({file});}}>
      <div className="upload-emblem"><Icon n="cloudUp" size={32}/></div>
      <h2 id="upload-title">Upload file</h2>
      <p>Drag and drop a bundled synthetic identity document here, browse local files, or <button className="sample-link" aria-expanded={!!samples} disabled={busy} onClick={library}>load a sample</button>.</p>
      <div className="formats" aria-label="Supported formats and size"><span>JPG</span><span>PNG</span><span>900 KiB max</span></div>
      <input ref={input} className="sr-only" aria-label="Image file" type="file" tabIndex={-1} disabled={busy} accept="image/png,image/jpeg"
        onChange={e=>{const file=e.target.files?.[0];e.target.value="";if(file)screen({file});}}/>
      <button className="browse-button" disabled={busy} onClick={()=>input.current?.click()}>Browse Secure Files</button>
      {samples&&<form className="sample-form" onSubmit={e=>{e.preventDefault();const sample=samples.find(s=>s.id===sampleId);if(sample)screen({sample});}}>
        <label htmlFor="sample-choice">Sample</label>
        <select id="sample-choice" value={sampleId} onChange={e=>setSampleId(e.target.value)}>{samples.map(s=><option key={s.id} value={s.id}>{s.title}</option>)}</select>
        <button type="submit" className="btn" disabled={!sampleId||busy}>Screen sample</button>
      </form>}
      {problem&&<p className="inline-error" role="alert">{problem}</p>}
      {adding&&<button className="sample-link return-result" onClick={()=>setAdding(false)}>Return to result</button>}
    </section>
  </div>;
}
