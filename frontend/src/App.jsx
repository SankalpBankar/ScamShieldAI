import { useState, useEffect } from "react";
import {
  Shield, LayoutDashboard, ScanSearch, History, Info,
  MessageSquare, Link as LinkIcon, Image, QrCode, Mic,
  ShieldAlert, ShieldCheck, AlertTriangle, Upload,
  ArrowRight, Activity, Menu, X, Lock, ExternalLink,
  RefreshCw, FileSearch
} from "lucide-react";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const detectionModes = [
  { id: "message", name: "Message", description: "SMS, WhatsApp and email scams", icon: MessageSquare },
  { id: "url", name: "Website URL", description: "Suspicious links and domains", icon: LinkIcon },
  { id: "screenshot", name: "Screenshot", description: "Analyze suspicious conversations", icon: Image },
  { id: "qr", name: "QR Code", description: "Inspect potentially unsafe QR codes", icon: QrCode },
  { id: "voice", name: "Voice", description: "Analyze audio and voice transcripts", icon: Mic },
];

function Sidebar({ page, setPage, mobileOpen, setMobileOpen }) {
  const links = [
    { name: "Dashboard", icon: LayoutDashboard },
    { name: "Detection Centre", icon: ScanSearch },
    { name: "Scan History", icon: History },
    { name: "About", icon: Info },
  ];

  return (
    <>
      {mobileOpen && <div className="sidebar-overlay" onClick={() => setMobileOpen(false)} />}
      <aside className={`sidebar ${mobileOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-icon"><Shield size={25} /></div>
          <div>
            <h2>ScamShield<span>AI</span></h2>
            <small>FINANCIAL SECURITY</small>
          </div>
          <button className="mobile-close" onClick={() => setMobileOpen(false)}><X /></button>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <nav>
          {links.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-link ${page === name ? "active" : ""}`}
              onClick={() => { setPage(name); setMobileOpen(false); }}
            >
              <Icon size={19} />
              <span>{name}</span>
              {page === name && <span className="nav-indicator" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="security-card">
            <div className="security-icon"><Lock size={17} /></div>
            <strong>Your safety matters</strong>
            <p>Think before you click. Verify before you trust.</p>
          </div>
          <div className="sidebar-version">SCAMSHIELDAI · PROTOTYPE</div>
        </div>
      </aside>
    </>
  );
}

function Header({ page, setMobileOpen, backendOnline }) {
  return (
    <header className="topbar">
      <button className="mobile-menu" onClick={() => setMobileOpen(true)}><Menu /></button>
      <div>
        <div className="breadcrumb">WORKSPACE <span>/</span> {page.toUpperCase()}</div>
        <h2>{page}</h2>
      </div>
      <div className={`connection ${backendOnline ? "online" : "offline"}`}>
        <span className="status-dot" />
        {backendOnline ? "Backend connected" : "Backend offline"}
      </div>
    </header>
  );
}

function Dashboard({ setPage, history }) {
  return (
    <div className="page-content">
      <section className="welcome-section">
        <div>
          <div className="eyebrow"><span /> AI-POWERED SCAM DETECTION</div>
          <h1>Stay one step ahead<br />of <span>financial scams.</span></h1>
          <p>Analyze suspicious messages, links, QR codes, screenshots and voice inputs with ScamShieldAI.</p>
          <button className="primary-btn" onClick={() => setPage("Detection Centre")}>
            Start a security scan <ArrowRight size={18} />
          </button>
        </div>
        <div className="hero-art">
          <div className="hero-circle circle-one" />
          <div className="hero-circle circle-two" />
          <div className="hero-shield"><Shield size={86} strokeWidth={1.2} /></div>
          <div className="floating-tag tag-top"><ShieldCheck size={16} /> Smart protection</div>
          <div className="floating-tag tag-bottom"><Activity size={16} /> Threat analysis</div>
        </div>
      </section>

      <section className="stats-grid">
        <div className="stat-card">
          <div className="stat-icon red"><ScanSearch /></div>
          <div><span>Total scans</span><h3>{history.length}</h3><small>In this session</small></div>
        </div>
        <div className="stat-card">
          <div className="stat-icon green"><ShieldCheck /></div>
          <div><span>Detection modes</span><h3>05</h3><small>Available scan types</small></div>
        </div>
        <div className="stat-card">
          <div className="stat-icon blue"><Activity /></div>
          <div><span>AI analysis</span><h3>Active</h3><small>When backend is running</small></div>
        </div>
      </section>

      <section className="section-block">
        <div className="section-heading">
          <div><div className="eyebrow">YOUR SECURITY TOOLKIT</div><h2>Choose what to analyze</h2></div>
          <button className="text-btn" onClick={() => setPage("Detection Centre")}>View all <ArrowRight size={16} /></button>
        </div>
        <div className="mode-grid">
          {detectionModes.map(({ id, name, description, icon: Icon }, i) => (
            <button className="mode-card" key={id} onClick={() => setPage("Detection Centre")}>
              <div className={`mode-icon mode-${i}`}><Icon size={22} /></div>
              <h3>{name}</h3>
              <p>{description}</p>
              <div className="mode-arrow"><ArrowRight size={17} /></div>
            </button>
          ))}
        </div>
      </section>

      <div className="reminder">
        <ShieldAlert size={22} />
        <div><strong>Remember: Your bank will never ask for your OTP or UPI PIN.</strong><p>Never share confidential banking information with unknown callers or websites.</p></div>
      </div>
    </div>
  );
}

function Detection({ onResult }) {
  const [mode, setMode] = useState("message");
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleScan(e) {
    e.preventDefault();
    setError("");

    if (["message", "url"].includes(mode) && !text.trim()) {
      setError("Please enter the content you want to analyze.");
      return;
    }
    if (!["message", "url"].includes(mode) && !file) {
      setError("Please select a file before scanning.");
      return;
    }

    setLoading(true);
    try {
      let endpoint = "";
      let options = {};

      if (mode === "message" || mode === "url") {
        endpoint = `/predict/${mode}`;
        options = {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        };
      } else {
        endpoint = `/predict/${mode}`;
        const form = new FormData();
        form.append("file", file);
        options = { method: "POST", body: form };
      }

      const response = await fetch(`${API_URL}${endpoint}`, options);
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(data.detail || `Server returned ${response.status}`);
      }

      onResult({ ...data, scanType: mode, scannedAt: new Date().toLocaleString() });
    } catch (err) {
      setError(err.message || "Could not connect to the backend. Check that your API server is running.");
    } finally {
      setLoading(false);
    }
  }

  const selected = detectionModes.find((m) => m.id === mode);
  const Icon = selected.icon;
  const isText = mode === "message" || mode === "url";

  return (
    <div className="page-content">
      <div className="page-intro">
        <div className="eyebrow">THREAT INTELLIGENCE</div>
        <h1>Detection <span>Centre</span></h1>
        <p>Select an input type and let ScamShieldAI analyze it for potential threats.</p>
      </div>

      <div className="detection-layout">
        <section className="panel mode-panel">
          <div className="panel-heading"><h3>01 <span>Select scan type</span></h3></div>
          <div className="mode-selector">
            {detectionModes.map(({ id, name, description, icon: ModeIcon }) => (
              <button key={id} onClick={() => { setMode(id); setText(""); setFile(null); setError(""); }}
                className={`mode-option ${mode === id ? "selected" : ""}`}>
                <div className="option-icon"><ModeIcon size={20} /></div>
                <div><strong>{name}</strong><small>{description}</small></div>
                <span className="radio-dot" />
              </button>
            ))}
          </div>
        </section>

        <section className="panel input-panel">
          <div className="panel-heading"><h3>02 <span>Provide your input</span></h3></div>
          <div className="input-title">
            <div className="input-title-icon"><Icon size={23} /></div>
            <div><h2>{selected.name} analysis</h2><p>{selected.description}</p></div>
          </div>

          <form onSubmit={handleScan}>
            {isText ? (
              <div className="field-group">
                <label>{mode === "url" ? "WEBSITE URL" : "MESSAGE CONTENT"}</label>
                <textarea value={text} onChange={(e) => setText(e.target.value)}
                  placeholder={mode === "url" ? "https://example.com/suspicious-link" : "Paste a suspicious SMS, WhatsApp message or email here..."}
                  rows={9} />
                <small className="field-hint">Your input will be analyzed by the connected detection model.</small>
              </div>
            ) : (
              <label className="upload-box">
                <input type="file" accept={mode === "voice" ? "audio/*" : "image/*"}
                  onChange={(e) => setFile(e.target.files?.[0] || null)} />
                <div className="upload-icon"><Upload size={27} /></div>
                <strong>{file ? file.name : "Drop your file here or browse"}</strong>
                <span>{mode === "voice" ? "Supported audio files" : "Select an image file"} · Max size depends on backend configuration</span>
                {file && <span className="file-selected"><ShieldCheck size={15} /> File selected</span>}
              </label>
            )}

            {error && <div className="error-message"><AlertTriangle size={17} />{error}</div>}

            <div className="form-footer">
              <div className="privacy-note"><Lock size={15} /> Only analyze content you have permission to share.</div>
              <button className="primary-btn scan-btn" disabled={loading}>
                {loading ? <><RefreshCw className="spin" size={17} /> Analyzing...</> : <><ScanSearch size={18} /> Analyze input</>}
              </button>
            </div>
          </form>
        </section>
      </div>
    </div>
  );
}

function Results({ result, setPage }) {
  if (!result) return (
    <div className="empty-state">
      <div className="empty-icon"><FileSearch size={35} /></div>
      <h2>No scan results yet</h2>
      <p>Run a scan from the Detection Centre to see your analysis report here.</p>
      <button className="primary-btn" onClick={() => setPage("Detection Centre")}>Start scanning <ArrowRight size={17} /></button>
    </div>
  );

  const label = String(result.risk_level || result.prediction || result.label || result.result || "Needs review");
  const lower = label.toLowerCase();
  const danger = /scam|phish|malicious|spam|high|fraud/.test(lower);
  const safe = /legitimate|safe|low|genuine/.test(lower);
  const Icon = danger ? ShieldAlert : safe ? ShieldCheck : AlertTriangle;
  const explanation = result.explanation || result.message || result.reason || "Review the model output below.";

  return (
    <div className="page-content">
      <div className="page-intro"><div className="eyebrow">SCAN REPORT</div><h1>Analysis <span>Results</span></h1><p>Review the detection output and recommended safety actions.</p></div>
      <section className={`result-banner ${danger ? "danger" : safe ? "safe" : "uncertain"}`}>
        <div className="result-symbol"><Icon size={34} /></div>
        <div><div className="eyebrow">DETECTION CLASSIFICATION</div><h2>{label}</h2><p>{explanation}</p></div>
      </section>

      <div className="result-grid">
        <section className="panel">
          <div className="panel-heading"><h3>Analysis details</h3></div>
          <div className="result-details">
            <div><span>Input type</span><strong>{result.scanType || "Scan"}</strong></div>
            <div><span>Scanned at</span><strong>{result.scannedAt || "Just now"}</strong></div>
            {result.confidence != null && <div><span>Confidence</span><strong>{result.confidence}</strong></div>}
          </div>
          <pre className="json-output">{JSON.stringify(result, null, 2)}</pre>
        </section>
        <section className="panel">
          <div className="panel-heading"><h3>Recommended actions</h3></div>
          <ul className="safety-list">
            <li><ShieldCheck /> Never share your OTP, UPI PIN or banking password.</li>
            <li><ShieldCheck /> Verify suspicious requests through official channels.</li>
            <li><ShieldCheck /> Avoid clicking unknown links or scanning untrusted QR codes.</li>
            <li><ShieldCheck /> Contact your bank if you suspect financial fraud.</li>
          </ul>
          <button className="secondary-btn full-btn" onClick={() => setPage("Detection Centre")}>Run another scan <ArrowRight size={16} /></button>
        </section>
      </div>
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState("Dashboard");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);

useEffect(() => {
  fetch(`${API_URL}/health`)
    .then((r) => setBackendOnline(r.ok))
    .catch(() => setBackendOnline(false));
}, []);
  function handleResult(data) {
    setResult(data);
    setHistory((old) => [data, ...old]);
    setPage("Results");
  }

  return (
    <div className="app-shell">
      <Sidebar page={page} setPage={setPage} mobileOpen={mobileOpen} setMobileOpen={setMobileOpen} />
      <main className="main-area">
        <Header page={page} setMobileOpen={setMobileOpen} backendOnline={backendOnline} />
        {page === "Dashboard" && <Dashboard setPage={setPage} history={history} />}
        {page === "Detection Centre" && <Detection onResult={handleResult} />}
        {page === "Results" && <Results result={result} setPage={setPage} />}
        {page === "Scan History" && (
          <div className="page-content">
            <div className="page-intro"><div className="eyebrow">YOUR ACTIVITY</div><h1>Scan <span>History</span></h1><p>Recent analyses in this browser session.</p></div>
            <section className="panel">
              {history.length === 0 ? <div className="empty-state"><History size={35} /><h2>No scans yet</h2><p>Your completed scans will appear here.</p></div> :
                history.map((item, i) => <button className="history-row" key={i} onClick={() => { setResult(item); setPage("Results"); }}>
                  <div className="history-icon"><ScanSearch /></div><div><strong>{item.scanType} scan</strong><small>{item.scannedAt}</small></div><span>{item.risk_level || item.prediction || item.label || item.result || "View report"}</span><ArrowRight size={17} />
                </button>)}
            </section>
          </div>
        )}
        {page === "About" && (
          <div className="page-content">
            <div className="page-intro"><div className="eyebrow">ABOUT THE PROJECT</div><h1>About <span>ScamShieldAI</span></h1><p>An AI-powered financial scam prevention assistant.</p></div>
            <section className="panel about-panel"><div className="about-logo"><Shield size={42} /></div><h2>Think Before You Trust.</h2><p>ScamShieldAI is designed to help users investigate suspicious digital communications through multiple detection methods.</p><div className="about-modes">{detectionModes.map((m) => <span key={m.id}>{m.name}</span>)}</div><p className="disclaimer">This is a prototype. AI results may be incorrect. Always verify financial requests independently and contact your bank through official channels when in doubt.</p></section>
          </div>
        )}
      </main>
    </div>
  );
}