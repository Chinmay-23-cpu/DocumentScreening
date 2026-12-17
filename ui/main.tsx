import { DocumentShowcase } from "./DocumentShowcase";
import { useState,useEffect,useRef,type FormEvent,type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { api,ApiError,type User,type Case,type Summary,type Evidence,type Finding,type Score,type Region } from "./api";
import { Brand,Icon } from "./Icon";
import "./style.css";
import "./workspace.css";
import { Intake } from "./Intake";
import { GuestDashboard } from "./GuestDashboard";

const label=(value:string)=>value.replaceAll("_"," ").replace(/^./,s=>s.toUpperCase());
const date=(value:string)=>new Intl.DateTimeFormat(undefined,{dateStyle:"medium",timeStyle:"short"}).format(new Date(value));
const shortId=(id:string)=>String(id).toUpperCase();
const reason=(err:unknown)=>err instanceof Error?err.message:"The operation failed.";
const path=(c:Case)=>"/cases/"+encodeURIComponent(c.id);
const dpath=(c:Case,d:Evidence)=>path(c)+"/documents/"+encodeURIComponent(d.id);
const tone=(value:string)=>/fail|high|escalate/i.test(value)?"danger":/review|medium|uncertain|unassessed/i.test(value)?"warn":/pass|low|clear|assessed/i.test(value)?"good":"neutral";
function Badge({value}:{value:string}){return <span className={"badge "+tone(value)}>{value}</span>}
function Button({children,icon,onClick,primary=false,disabled=false,type="button"}:{children:ReactNode;icon?:string;onClick?:()=>void;primary?:boolean;disabled?:boolean;type?:"button"|"submit"}){
  return <button type={type} className={primary?"btn primary":"btn"} disabled={disabled} onClick={onClick}>{icon&&<Icon n={icon}/>} {children}</button>
}
function Dialog({title,children,close}:{title:string;children:ReactNode;close:()=>void}){
  const ref=useRef<HTMLDialogElement>(null);
  useEffect(()=>{const dlg=ref.current;dlg?.showModal();return ()=>dlg?.close()},[]);
  return <dialog ref={ref} aria-labelledby="dlg-title" onCancel={e=>{e.preventDefault();close()}}><header className="row between"><h2 id="dlg-title">{title}</h2><button className="iconbtn" onClick={close} aria-label="Close dialog"><Icon n="close"/></button></header>{children}</dialog>
}
function Notice({message}:{message:string}){return <p role="alert" className="notice"><Icon n="alert"/>{message}</p>}
function Login({logged,onGuest}:{logged:(u:User)=>void;onGuest:()=>void}){
  const [username,setU]=useState("reviewer"),[password,setP]=useState(""),[error,setError]=useState(""),[busy,setBusy]=useState(false);
  async function submit(e:FormEvent){e.preventDefault();setBusy(true);setError("");try{await api("/login","POST",{username,password});logged(await api<User>("/me"))}catch(err){setError(reason(err))}finally{setBusy(false)}}
  return <main className="login"><section className="login-cover"><Brand/><div className="intro"><h1>Document screening<br/>workstation</h1><p>Review synthetic documents, inspect evidence, and record a case decision.</p></div><DocumentShowcase/></section><section className="login-side"><form onSubmit={submit} className="login-form"><button type="button" className="login-back" onClick={onGuest}><Icon n="back" size={15}/>Back to guest dashboard</button><div className="login-icon"><Icon n="lock" size={24}/></div><h2>Reviewer sign in</h2><p>Use your local workstation credentials.</p><label>Username<input autoComplete="username" required value={username} onChange={e=>setU(e.target.value)}/></label><label>Password<input type="password" autoComplete="current-password" required value={password} onChange={e=>setP(e.target.value)}/></label>{error&&<Notice message={error}/>}<Button type="submit" primary disabled={busy}>{busy?"Signing in…":"Sign in"}</Button><details><summary>Local login setup</summary><p>On the workstation, run <code>python -m screening.manage credentials</code> in the project environment.</p></details></form></section></main>
}
function Skeleton({view="workspace"}:{view?:"workspace"|"list"|"case"}) {
  return <div className={"loading-preview preview-"+view} role="status">
    <span className="sr-only">Loading {view}…</span>
    <div className="preview-shapes" aria-hidden="true">
      <i/><i/><i/><i/>
    </div>
  </div>;
}
function App() {
  const [user, setUser] = useState<User | null | undefined>(undefined);
  const [authRoute, setAuthRoute] = useState<"guest" | "signin">(location.hash === "#signin" ? "signin" : "guest");
  const [returnRoute, setReturnRoute] = useState("");
  useEffect(() => {
    api<User>("/me").then(setUser).catch(() => setUser(null));
    const sync = () => setAuthRoute(location.hash === "#signin" ? "signin" : "guest");
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);
  function restoreRoute() {
    history.replaceState(null, "", returnRoute || location.pathname);
    setReturnRoute("");
  }
  function showGuest() {
    restoreRoute();
    setAuthRoute("guest");
  }
  function openAuth() {
    const current = location.hash;
    setReturnRoute(current && current !== "#signin" ? current : "");
    location.hash = "signin";
  }
  function completeAuth(u: User) {
    restoreRoute();
    setAuthRoute("guest");
    setUser(u);
  }
  if (user === undefined) return <main className="startup-preview"><Skeleton/></main>;
  if (!user) return authRoute === "signin"
    ? <Login logged={completeAuth} onGuest={showGuest}/>
    : <GuestDashboard openAuth={openAuth}/>;
  return <Workstation user={user} signOut={() => { setAuthRoute("guest"); setUser(null); }}/>;
}

const destinations = [
  { hash: "", label: "Upload", icon: "cloudUp" },
  { hash: "history", label: "History", icon: "history" },
  { hash: "flagged", label: "Flagged", icon: "flag" },
  { hash: "queue", label: "Review pending", icon: "inspect" }
];
function Workstation({user, signOut}: {user: User; signOut: () => void}) {
  const routeFromHash = () => {
    const hash = location.hash.slice(1);
    return hash === "signin" ? "" : hash;
  };
  const [route, setRoute] = useState(routeFromHash);
  useEffect(() => {
    const navigate = () => setRoute(routeFromHash());
    window.addEventListener("hashchange", navigate);
    return () => window.removeEventListener("hashchange", navigate);
  }, []);
  return <WorkspacePage key={route} route={route} user={user} signOut={signOut}/>;
}
function WorkspacePage({route,user,signOut}: {route: string; user: User; signOut: () => void}) {
  const list = destinations.find(item => item.hash === route && item.hash);
  const evidenceId = route.startsWith("evidence/") ? route.slice("evidence/".length) : "";
  const section = list?.label ?? (evidenceId ? "Case evidence" : "Upload");
  const [cases,setCases] = useState<Summary[]>([]);
  const [current,setCurrent] = useState<Case | null>(null);
  const [ready,setReady] = useState(!route);
  const [busy,setBusy] = useState("");
  const [error,setError] = useState("");
  const [filter,setFilter] = useState("");
  const [collapsed,setCollapsed] = useState(()=>sessionStorage.getItem("sidebar-collapsed")==="true");
  const [navOpen,setNavOpen] = useState(false);
  const lock = useRef(false);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);
  async function run(work: () => Promise<void>, message = "Loading…") {
    if (lock.current) return;
    lock.current = true;
    setBusy(message);
    setError("");
    try { await work(); }
    catch (err) {
      if (!mounted.current) return;
      setError(reason(err));
      if (err instanceof ApiError && err.status === 401) signOut();
      if (err instanceof ApiError && err.status === 409 && current) {
        try { setCurrent(await api<Case>(path(current))); } catch { /* Retain the conflict message. */ }
      }
    } finally { lock.current = false; setBusy(""); }
  }
  function load() {
    void run(async () => {
      if (list) setCases(await api<Summary[]>("/cases?view="+(route==="queue"?"pending":route)));
      else if (route) setCurrent(await api<Case>("/cases/" + encodeURIComponent(evidenceId || route)));
      setReady(true);
    });
  }
  useEffect(() => { if (route) load(); }, []);
  useEffect(() => {
    if (!list) return;
    window.addEventListener("focus",load);
    return () => window.removeEventListener("focus",load);
  }, [list]);
  useEffect(() => {
    if (!evidenceId) return;
    const previous = document.title;
    document.title = "ForgeCatch | Case evidence · " + evidenceId;
    return () => {document.title = previous;};
  }, [evidenceId]);
  function adopt(c: Case) {
    if (!mounted.current) return;
    setCurrent(c);
    if (!route) history.replaceState(null, "", "#" + encodeURIComponent(c.id));
  }
  async function ensureCase(signal: AbortSignal) {
    // A reviewer may have updated this case in a separate evidence tab.
    if (current) return api<Case>(path(current),"GET",undefined,signal);
    const created = await api<Case>("/cases","POST",{},signal);
    adopt(created);
    return created;
  }
  function logout() {
    void run(async () => {
      await api("/logout","POST");
      history.replaceState(null,"",location.pathname);
      signOut();
    }, "Signing out…");
  }
  const shown=cases.filter(c=>(c.id+" "+c.status).toLowerCase().includes(filter.toLowerCase()));
  const processing=busy==="Screening document…";
  const descriptions: Record<string,string> = {
    History: "Browse your screening cases and recorded reviews.",
    Flagged: "Cases escalated by a reviewer for further investigation.",
    "Review pending": "Cases awaiting a completed reviewer decision."
  };
  function navigate(hash: string) {
    setNavOpen(false);
    if (!hash && !route && current) {
      setCurrent(null);
      setError("");
      history.replaceState(null,"",location.pathname);
    } else if (hash!==route) location.hash=hash;
  }
  return <div className={"console"+(collapsed?" sidebar-collapsed":"")+(processing?" processing-screen":"")}>
    <aside className="workspace-rail">
      <div className="rail-brand"><Icon n="shield" size={28}/><div><strong>ForgeCatch</strong><small>Secure Workspace</small></div>
        <button className="desktop-nav-toggle iconbtn" aria-label={collapsed?"Expand sidebar":"Collapse sidebar"} aria-controls="workspace-nav" aria-expanded={!collapsed}
          onClick={()=>{sessionStorage.setItem("sidebar-collapsed",String(!collapsed));setCollapsed(!collapsed);}}><Icon n="menu"/></button>
        <button className="mobile-nav-toggle iconbtn" aria-label="Toggle navigation" aria-controls="workspace-nav" aria-expanded={navOpen} onClick={()=>setNavOpen(!navOpen)}><Icon n="menu"/></button>
      </div>
      <nav id="workspace-nav" aria-label="Main navigation" className={navOpen?"rail-nav expanded":"rail-nav"}>
        {destinations.map(item=><button key={item.hash} aria-label={item.label} title={item.label} disabled={!!busy} aria-current={section===item.label?"page":undefined} onClick={()=>navigate(item.hash)}>
          <Icon n={item.icon} size={20}/><span>{item.label}</span>
        </button>)}
      </nav>
      <div className="rail-profile"><span className="profile-avatar"><Icon n="user" size={19}/></span><div><strong>User Profile</strong><small>{user.username}</small></div>
        <button className="iconbtn" aria-label="Sign out" title="Sign out" disabled={!!busy} onClick={logout}><Icon n="exit" size={16}/></button></div>
    </aside>
    <main className={"work-body"+(list?" list-page":"")}>
      <header className={"workspace-header"+(processing?" processing-header":"")}>
        <div><h1>{list || evidenceId?section:processing?"Document Processing & AI Verification":"Document Intake & Verification"}</h1>
          {!processing&&!evidenceId&&<p>{list?descriptions[section]:"Upload synthetic identity documents for local AI-assisted fraud analysis."}</p>}</div>
        {list?<Button icon="add" disabled={!!busy} onClick={()=>void run(async()=>{const c=await api<Case>("/cases","POST",{});location.hash=c.id;})}>New case</Button>:
          processing&&<span className="engine-status secure" role="status"><i/>Secure mode active</span>}
      </header>
      {error&&<Notice message={error}/>}
      {!ready&&error&&<Button onClick={load}>Try again</Button>}
      <div role="status" className="sr-only">{busy}</div>
      {list?<>
    <section className="panel"><div className="panel-head"><h2>{section==="History"?"Screening cases":section+" cases"}</h2><label className="search"><Icon n="search" size={16}/><input aria-label="Search cases" placeholder="Search cases" value={filter} onChange={e=>setFilter(e.target.value)}/></label></div>
    {!ready&&!error?<Skeleton view="list"/>:shown.length?<div className="scroll"><table><thead><tr><th>Case ID</th><th>Opened</th><th>Status</th><th>Version</th><th/></tr></thead><tbody>{shown.map(c=><tr key={c.id}><td><a className="link case-id case-log-link" href={"#evidence/"+encodeURIComponent(c.id)} target="_blank" rel="noopener noreferrer" title="Open case evidence in a new tab">{shortId(c.id)}</a></td><td>{date(c.created_at)}</td><td><Badge value={c.status}/></td><td>v{c.version}</td><td><Icon n="next" size={16}/></td></tr>)}</tbody></table></div>:<div className="empty"><span className="empty-icon"><Icon n="folder" size={30}/></span><h3>{!ready?"Loading cases":filter?"No matching cases":section==="Flagged"?"No flagged cases":section==="Review pending"?"No cases awaiting review":"No screening history"}</h3><p>{filter?"Try another case ID or status.":section==="History"?"Upload a document to start a case.":descriptions[section]}</p></div>}</section>

      </>:ready&&evidenceId&&current?<div className="case-evidence-page">
        {current.documents.length?<CaseView c={current} setCase={adopt} run={run} busy={!!busy}/>:
          <section className="panel empty"><h2>No documents in this case</h2><a className="link" href={"#"+encodeURIComponent(current.id)}>Open upload workspace</a></section>}
      </div>:ready?<Intake c={current} ensureCase={ensureCase} update={adopt} run={run} busy={!!busy}/>:
        !error&&<Skeleton view="case"/>}
    </main>
  </div>;
}
type Runner=(fn:()=>Promise<void>,message?:string)=>Promise<void>;
function CaseView({c,setCase,run,busy}:{c:Case;setCase:(c:Case)=>void;run:Runner;busy:boolean}){
  const [docId,setId]=useState(c.documents.at(-1)?.id),[tab,setTab]=useState("Findings"),[modal,setModal]=useState("");
  const [problem,setProblem]=useState(""),[region,setRegion]=useState<Region>(),[regionLabel,setRegionLabel]=useState(""),[overlays,setOverlays]=useState(true);
  const [decision,setDecision]=useState("Needs review"),[note,setNote]=useState(""),[field,setField]=useState(""),[value,setValue]=useState(""),[type,setType]=useState("");
  const doc=c.documents.find(d=>d.id===docId)??c.documents[0];
  const edit=(name:string)=>{setModal(name);setProblem("");setNote("")};
  function mutate(doIt:()=>Promise<Case>,msg:string){
    void run(async()=>{try{setCase(await doIt());setModal("")}catch(err){setProblem(reason(err));throw err}},msg)
  }
  function highlight(box:Region|undefined,name:string){setRegion(box);setRegionLabel(name);setOverlays(true)}
  const active=doc?doc.findings:[];
  return <><section className="review-tools">
  <div className="review-heading"><div><h2>Case {shortId(c.id)}</h2><small>Opened {date(c.created_at)} · Evidence v{c.version}</small></div>
  <div className="row wrap"><a className="btn" href={"#"+encodeURIComponent(c.id)}><Icon n="upload"/>Open screening workspace</a><a className="btn" target="_blank" rel="noreferrer" href={"/api"+path(c)+"/report"}><Icon n="print"/>Report</a><Button primary icon="review" disabled={busy} onClick={()=>edit("review")}>Record review</Button></div></div>
  <div className="case-layout"><div className="leftcol"><section className="panel"><div className="panel-head"><h2>Documents <span className="count">{c.documents.length}</span></h2></div>
  {doc?<><div className="doc-tabs" aria-label="Select document">{c.documents.map((d,i)=><button aria-pressed={d.id===doc.id} key={d.id} onClick={()=>{setId(d.id);setRegion(undefined)}} className={d.id===doc.id?"chosen":""}><Icon n="doc" size={15}/>{label(d.type)} <span>{i+1}</span></button>)}</div>{doc.attempts.at(-1)?.state==="Failed"&&<Notice message={doc.attempts.at(-1)!.detail}/>}<Viewer key={doc.id} doc={doc} c={c} region={region} regionLabel={regionLabel} overlays={overlays} setOverlays={setOverlays}/><div className="viewer-foot"><span>{label(doc.type)}{doc.type==="Aadhaar"?" · Optional supporting evidence":""} · Analysis v{doc.version}</span><div className="row"><button className="link" disabled={busy} onClick={()=>{setType(doc.type);edit("type")}}>Change type</button><button className="link" disabled={busy} onClick={()=>mutate(()=>api<Case>(dpath(c,doc)+"/retry","POST",{version:c.version}),"Repeating image analysis…")}>Retry analysis</button></div></div></>:<div className="empty well"><Icon n="doc" size={36}/><h3>Add a synthetic document</h3><p>Choose a sample or upload a bundled PNG or JPEG to start screening.</p></div>}
  </section><section className="panel evidence"><div className="tabbar">{["Findings","Extracted fields","Comparison","Activity"].map(t=><button key={t} aria-pressed={tab===t} className={tab===t?"chosen":""} onClick={()=>setTab(t)}>{t}</button>)}</div>
  {tab==="Findings"?<Findings items={active} highlight={highlight} empty="Document findings appear after screening."/>:tab==="Comparison"?<Findings items={c.findings} highlight={()=>{}} empty="Add linked samples to compare supported fields."/>:tab==="Extracted fields"?<div className="fields">{doc&&Object.entries(doc.fields).length?Object.entries(doc.fields).map(([k,f])=><div className="field-row" key={k}><span>{label(k)}<small>{f.source} · {f.review_state}</small></span><div><b>{f.reviewer_value||f.normalized||f.value||"Unavailable"}</b><small>OCR {f.value||"unavailable"} · engine {Number(f.confidence??0).toFixed(0)}</small></div><div className="row">{f.region&&<button className="iconbtn" aria-label={"Highlight "+k} onClick={()=>highlight(f.region,label(k))}><Icon n="eye"/></button>}{["category","visa_type","stay_duration","duration","stay_days","valid_from","valid_until","expiry","nationality"].includes(k)&&<button className="iconbtn" aria-label={"Correct "+k} onClick={()=>{setField(k);setValue(f.reviewer_value||f.value);edit("correction")}}><Icon n="review"/></button>}</div></div>):<p className="subempty">Extracted values appear after OCR.</p>}</div>:<ul className="events">{[...c.events].reverse().map((event,i)=><li key={i}><Icon n="clock" size={15}/><div><strong>{label(event.action)}</strong><small>{event.actor} · {date(event.at)} · v{event.version}</small></div></li>)}</ul>}</section></div>
  <aside className="rightcol"><ScorePanel score={c.score}/>{doc&&<details className="panel"><summary className="details-title">Document assessment</summary><ScorePanel score={doc.score} nested/></details>}<section className="panel decisions"><div className="panel-head"><h2>Reviewer disposition</h2></div>{c.decisions.length?[...c.decisions].reverse().map((d,i)=><div className="decision" key={i}><Badge value={d.disposition}/><p>{d.reason}</p><small>{d.actor} · {date(d.at)} · evidence v{d.version}</small></div>):<div className="pad"><p className="muted">Awaiting a human decision.</p></div>}</section></aside></div></section>
  {modal&&<Dialog title={({review:"Record case review",type:"Change document type",correction:"Correct extracted field"} as Record<string,string>)[modal]} close={()=>{if(!busy)setModal("")}}><form onSubmit={e=>{e.preventDefault();if(busy)return;if(modal==="review")mutate(()=>api<Case>(path(c)+"/decisions","POST",{version:c.version,disposition:decision,reason:note.trim()}),"Saving disposition…");if(modal==="type"&&doc)mutate(()=>api<Case>(dpath(c,doc),"PATCH",{version:c.version,type}),"Updating checks…");if(modal==="correction"&&doc)mutate(()=>api<Case>(dpath(c,doc),"PATCH",{version:c.version,field,value:value.trim()}),"Updating checks…")}}>
  {modal==="review"&&<><p>Record your assessment of document evidence at version {c.version}.</p><label>Disposition<select aria-label="Disposition" value={decision} onChange={e=>setDecision(e.target.value)}>{["Needs review","Clear","Escalate"].map(s=><option key={s}>{s}</option>)}</select></label><label>Reason<textarea required minLength={3} maxLength={400} value={note} onChange={e=>setNote(e.target.value)} placeholder="Summarize the evidence for your decision."/></label></>}
  {modal==="type"&&<label>Document profile<select aria-label="Document profile" value={type} onChange={e=>setType(e.target.value)}>{["Passport","Visa","Aadhaar","Unknown"].map(s=><option key={s}>{s}</option>)}</select></label>}
  {modal==="correction"&&<><p>Original OCR · {doc?.fields[field]?.value}</p><label>{label(field)}<input required maxLength={80} value={value} onChange={e=>setValue(e.target.value)}/></label></>}
  {problem&&<Notice message={problem}/>}<div className="dialog-actions"><Button disabled={busy} onClick={()=>setModal("")}>Cancel</Button><Button primary type="submit" disabled={busy}>{busy?"Processing…":modal==="review"?"Save review":"Save change"}</Button></div></form></Dialog>}</>
}
function Viewer({doc,c,region,regionLabel,overlays,setOverlays}:{doc:Evidence;c:Case;region:Region|undefined;regionLabel:string;overlays:boolean;setOverlays:(v:boolean)=>void}){
  const [zoom,setZoom]=useState(1);
  const [showHeat,setShowHeat]=useState(false);
  const cells=doc.findings.find(f=>f.rule_id===regionLabel)?.heatmap;
  const box=Array.isArray(region)?region:region?[region.x,region.y,region.width??region.w??0,region.height??region.h??0]:null;
  return <><div className="tools"><span><Icon n="eye" size={16}/> Review image</span><div className="row">{overlays&&region&&!!cells?.length&&<button className="overlay-control" aria-pressed={showHeat} onClick={()=>setShowHeat(!showHeat)}>Heatmap</button>}<button className="iconbtn" aria-label="Zoom out" disabled={zoom<=1} onClick={()=>setZoom(Math.max(1,zoom-.25))}><Icon n="minus" size={15}/></button><button className="zoom" title="Reset zoom" onClick={()=>setZoom(1)}>{Math.round(zoom*100)}%</button><button className="iconbtn" aria-label="Zoom in" disabled={zoom>=3} onClick={()=>setZoom(Math.min(3,zoom+.25))}><Icon n="add" size={15}/></button><button className={"overlay-control "+(overlays?"on":"")} aria-pressed={overlays} onClick={()=>setOverlays(!overlays)}><Icon n="layers" size={15}/>Overlays</button></div></div>
  <div className="viewport" tabIndex={0} aria-label="Review image. Use scrollbars or arrow keys to pan when zoomed.">{doc.has_preview?<div className="image-space" style={{width:`${zoom*100}%`}}><img alt={doc.type+" redacted review image"} src={"/api"+dpath(c,doc)+"/preview?v="+doc.version}/>{overlays&&region&&showHeat&&cells?.map(({region:[x,y,w,h],strength},i)=><span key={i} aria-hidden="true" data-testid="heat-cell" style={{position:"absolute",pointerEvents:"none",background:"orangered",opacity:Math.min(.85,.17+strength),left:x/doc.width*100+"%",top:y/doc.height*100+"%",width:w/doc.width*100+"%",height:h/doc.height*100+"%"}}/>)}{overlays&&box&&doc.width>0&&doc.height>0&&<span data-testid="region-overlay" role="img" aria-label={regionLabel+" highlighted region"} className="overlay" style={{left:box[0]/doc.width*100+"%",top:box[1]/doc.height*100+"%",width:box[2]/doc.width*100+"%",height:box[3]/doc.height*100+"%"}}/>}</div>:<p className="subempty">Preview withheld because safe redaction is unavailable.</p>}</div></>
}
function Findings({items,highlight,empty}:{items:Finding[];highlight:(region:Region|undefined,name:string)=>void;empty:string}){
  if(!items?.length)return <p className="subempty">{empty}</p>;
  const ranked=[...items].sort((a,b)=>priority(a)-priority(b));
  function priority(f:Finding){return ({fail:0,uncertain:1,unavailable:2,pass:3} as Record<string,number>)[f.outcome]??4}
  return <div className="findings">{ranked.map((f,i)=><details key={f.rule_id+i} className="finding"><summary><span className={"status-mark "+tone(f.outcome)}><Icon n={f.outcome==="pass"?"check":f.outcome==="fail"?"alert":"eye"} size={16}/></span><div><strong>{f.explanation}</strong><small>{f.source} · {f.rule_id}{f.document_ids?.length ? " · "+f.document_ids.join(" / ") : ""}</small></div><Badge value={f.outcome}/></summary><div className="finding-detail"><p>{f.action}</p><small>{label(f.severity)} severity · {label(f.group)} · {f.points??0} points · rule v{f.version}</small>{f.region&&<button className="link highlight" onClick={()=>highlight(f.region,f.rule_id)}><Icon n="layers" size={15}/>Highlight region</button>}</div></details>)}</div>
}
function ScorePanel({score,nested=false}:{score:Score|null;nested?:boolean}){
  const caps:Record<string,number>={document:40,visual:25,cross:20,records:15};
  return <section className={nested?"score nested":"panel score"}>{!nested&&<div className="panel-head"><h2>Case assessment</h2><Icon n="activity"/></div>}<div className="score-top"><div className="row between"><small>Triage score</small><Badge value={score?.level??"Pending"}/></div><div className="score-num">{score?.total??"—"}<small>/ 100</small></div><p>{score?.status??"Awaiting document evidence"}{score&&" · "+score.coverage+"% coverage"}</p></div>{score&&<div className="contrib">{Object.entries(score.contributions).map(([group,points])=><div className="metric" key={group}><div className="row between"><span>{({document:"Document rules",visual:"Visual signals",cross:"Cross-document",records:"Simulated records"} as Record<string,string>)[group]??label(group)}</span><b>{points} / {caps[group]??100}</b></div><div className="track"><i style={{width:Math.min(100,points/(caps[group]??100)*100)+"%"}}/></div></div>)}<small>Baseline {score.baseline} · Policy {score.version}</small>{score.overrides?.map(msg=><p key={msg} className="override">{msg}</p>)}</div>}</section>
}
createRoot(document.getElementById("root")!).render(<App/>);
