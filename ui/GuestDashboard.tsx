import { useEffect, useRef } from "react";
import { Icon } from "./Icon";
import "./guest.css";

type Props = { openAuth: () => void };

const highlights = [
  { value: "3", label: "Document profiles", text: "Passport, Visa and Aadhaar" },
  { value: "4", label: "Workspace destinations", text: "Upload, history, flagged and pending" },
  { value: "Local", label: "OCR runtime", text: "Synthetic evidence stays on the workstation" }
];

const proofs = [
  { title: "Synthetic only", text: "No live identity data" },
  { title: "Local-first", text: "No telemetry or uploads" },
  { title: "Human review", text: "Reviewer records disposition" }
];

const features = [
  { icon: "cloudUp", title: "Synthetic intake", text: "Upload registered PNG or JPEG specimens through a bounded local pipeline." },
  { icon: "activity", title: "Explainable checks", text: "Inspect OCR fields, visual signals, comparisons and simulated records." },
  { icon: "review", title: "Reviewer control", text: "A signed-in reviewer verifies evidence and records the disposition." }
];

const steps = [
  { icon: "fileUp", title: "Intake", text: "Bounded synthetic uploads enter a local screening case." },
  { icon: "scanDoc", title: "Extraction", text: "OCR reads supported fields and document structure." },
  { icon: "compare", title: "Comparison", text: "Rules compare fields, visuals and linked evidence." },
  { icon: "shield", title: "Review", text: "A reviewer inspects the evidence and saves a disposition." }
];

const assurances = [
  "Guest mode does not call protected case APIs",
  "Case snapshots and previews remain encrypted at rest",
  "Reports and previews are redacted before display",
  "Reviewer credentials stay on the local workstation"
];

export function GuestDashboard({ openAuth }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const scrollBehavior: ScrollBehavior = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
  const scrollTo = (id: string) => document.getElementById(id)?.scrollIntoView({ behavior: scrollBehavior, block: "start" });

  useEffect(() => {
    const items = root.current?.querySelectorAll<HTMLElement>(".guest-reveal") ?? [];
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: .12 });
    items.forEach(item => observer.observe(item));
    return () => observer.disconnect();
  }, []);

  return <div className="guest-site" ref={root}>
    <header className="guest-nav">
      <div className="guest-logo">
        <span className="guest-logo-mark" aria-hidden="true"><i/><i/><i/></span>
        <span className="guest-logo-text">ForgeCatch</span>
      </div>
      <nav className="guest-links" aria-label="Guest sections">
        <button type="button" onClick={() => scrollTo("guest-features")}>Capabilities</button>
        <button type="button" onClick={() => scrollTo("guest-workflow")}>Workflow</button>
        <button type="button" onClick={() => scrollTo("guest-security")}>Security</button>
      </nav>
      <div className="guest-auth-actions" aria-label="Account actions">
        <button type="button" className="guest-auth" onClick={openAuth}>Sign up</button>
        <button type="button" className="guest-auth primary" onClick={openAuth}>Sign in</button>
      </div>
    </header>

    <main>
      <section className="guest-hero">
        <div className="guest-hero-copy">
          <h1>Document screening workspace</h1>
          <p>Explore ForgeCatch before signing in. The workstation combines synthetic document intake, OCR extraction, visual checks and reviewer-controlled dispositions.</p>
          <div className="guest-hero-actions">
            <button type="button" className="guest-btn primary" onClick={openAuth}>Continue to sign in</button>
            <button type="button" className="guest-btn secondary" onClick={() => scrollTo("guest-workflow")}>Explore workflow</button>
          </div>
          <div className="guest-hero-meta">
            <span><Icon n="shield" size={15}/>Local synthetic demo</span>
            <span><Icon n="lock" size={15}/>Reviewer access required</span>
          </div>
        </div>

        <div className="guest-preview" aria-label="Workspace preview">
          <div className="guest-preview-bar">
            <span className="guest-window-dots" aria-hidden="true"><i/><i/><i/></span>
            <span className="guest-window-url">forgecatch.local/overview</span>
            <span className="guest-window-badge">Guest</span>
          </div>
          <div className="guest-preview-body">
            <div className="guest-preview-heading">
              <div><small>Workspace</small><strong>Overview</strong></div>
              <span className="guest-chip">Preview</span>
            </div>
            <div className="guest-preview-stats">
              {highlights.map(item => <div key={item.label}>
                <strong>{item.value}</strong>
                <span>{item.label}</span>
              </div>)}
            </div>
            <div className="guest-scan-panel">
              <div className="guest-scan-doc" aria-hidden="true">
                <span className="guest-scan-head"/>
                <span className="guest-scan-portrait"/>
                <span className="guest-scan-lines"><i/><i/><i/></span>
                <span className="guest-scan-code"/>
                <span className="guest-scan-line"/>
              </div>
              <div className="guest-scan-copy">
                <strong>Synthetic specimen</strong>
                <small>OCR extraction preview</small>
                <span className="guest-scan-status"><i/>Scanning</span>
              </div>
            </div>
            <div className="guest-preview-panel">
              <div className="guest-preview-panel-head"><span>Screening pipeline</span><span>4 stages</span></div>
              {steps.map((step, index) => <div className="guest-preview-row" key={step.title}>
                <span className="guest-preview-index">{String(index + 1).padStart(2, "0")}</span>
                <span className="guest-preview-icon"><Icon n={step.icon} size={16}/></span>
                <span className="guest-preview-copy"><strong>{step.title}</strong><small>{step.text}</small></span>
                <span className="guest-preview-status">{index === steps.length - 1 ? "Awaiting sign in" : "Ready"}</span>
              </div>)}
            </div>
          </div>
        </div>
      </section>

      <section className="guest-stats guest-reveal" aria-label="Workspace guarantees">
        {proofs.map(item => <article key={item.title}>
          <strong>{item.title}</strong>
          <span>{item.text}</span>
        </article>)}
      </section>

      <section className="guest-section guest-reveal" id="guest-features" aria-labelledby="guest-features-title">
        <div className="guest-section-head">
          <span className="guest-eyebrow">Capabilities</span>
          <h2 id="guest-features-title">A focused reviewer workflow</h2>
          <p>ForgeCatch keeps the demo local, synthetic and explainable while giving reviewers a clear path from intake to disposition.</p>
        </div>
        <div className="guest-feature-grid">
          {features.map(item => <article className="guest-card" key={item.title}>
            <span className="guest-card-icon"><Icon n={item.icon} size={20}/></span>
            <h3>{item.title}</h3>
            <p>{item.text}</p>
          </article>)}
        </div>
      </section>

      <section className="guest-section guest-reveal" id="guest-workflow" aria-labelledby="guest-workflow-title">
        <div className="guest-section-head">
          <span className="guest-eyebrow">Workflow</span>
          <h2 id="guest-workflow-title">From synthetic upload to saved review</h2>
          <p>The guest view mirrors the workstation structure without exposing protected case data.</p>
        </div>
        <div className="guest-step-grid">
          {steps.map((step, index) => <article className="guest-step" key={step.title}>
            <span className="guest-step-number">{String(index + 1).padStart(2, "0")}</span>
            <span className="guest-card-icon"><Icon n={step.icon} size={20}/></span>
            <h3>{step.title}</h3>
            <p>{step.text}</p>
          </article>)}
        </div>
      </section>

      <section className="guest-section guest-reveal" id="guest-security" aria-labelledby="guest-security-title">
        <div className="guest-security-grid">
          <div>
            <span className="guest-eyebrow">Security</span>
            <h2 id="guest-security-title">Protected by default</h2>
            <p>Guest browsing is intentionally read-only. Case creation, evidence, reports and reviewer actions remain behind local authentication.</p>
          </div>
          <ul className="guest-check-list">
            {assurances.map(item => <li key={item}><Icon n="check" size={16}/><span>{item}</span></li>)}
          </ul>
        </div>
      </section>

      <section className="guest-cta guest-reveal">
        <div>
          <span className="guest-eyebrow">Reviewer access</span>
          <h2>Ready to inspect synthetic evidence?</h2>
          <p>Sign in with the local workstation credentials to open cases, documents and review controls.</p>
        </div>
        <div className="guest-cta-actions">
          <button type="button" className="guest-btn secondary" onClick={openAuth}>Sign up</button>
          <button type="button" className="guest-btn primary" onClick={openAuth}>Sign in</button>
        </div>
      </section>
    </main>

    <footer className="guest-footer">
      <span>ForgeCatch</span>
      <span>Local synthetic screening · Guest preview</span>
    </footer>
  </div>;
}
