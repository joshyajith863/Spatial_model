import { useEffect, useRef, useState } from "react";
import {
  acceptAssumptions, assistant, assistantAudio, correct, getFloorplan, glbUrl,
  llmStatus, review, undo, uploadBlueprint,
} from "./api.js";
import PlanView from "./PlanView.jsx";
import { createListener, speak, voiceStatus } from "./voice.js";

const ACCEPT = ".dxf,.png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp,.pdf";

export default function App() {
  const [file, setFile] = useState(null);
  const [engine, setEngine] = useState("auto");
  const [ppm, setPpm] = useState("");
  const [units, setUnits] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [blueprint, setBlueprint] = useState(null); // { id, filename, floorplan }
  const [tab, setTab] = useState("plan");
  const [glbVersion, setGlbVersion] = useState(0);
  const viewerRef = useRef(null);
  const pendingActions = useRef([]);
  const [log, setLog] = useState([]);      // the assistant conversation
  const [here, setHere] = useState(null);  // room the user is in (from teleports)

  function sendToViewer(actions) {
    const frame = viewerRef.current?.contentWindow;
    if (frame) frame.postMessage({ type: "spatial-copilot:actions", actions }, "*");
    else pendingActions.current.push(...actions);
  }

  async function refreshFloorplan() {
    if (!blueprint) return;
    try {
      const floorplan = await getFloorplan(blueprint.id);
      setBlueprint((b) => ({ ...b, floorplan }));
    } catch (e) {
      setError(e.message);
    }
  }

  // One answer from the assistant (asked here or inside the 3D viewer).
  function onAnswer(answer, fromViewer = false) {
    setLog((l) => [...l.slice(-30), answer]);
    if (answer.here) setHere(answer.here);
    const teleport = answer.actions.find((a) => a.type === "teleport");
    if (teleport) setHere(teleport.room);
    const route = answer.actions.find((a) => a.type === "route");
    const marked = answer.actions.find((a) => a.type === "highlight");
    if (route || marked) setBlueprint((b) => ({ ...b, route: route ? route.rooms : marked.rooms }));
    if (answer.changed) {
      refreshFloorplan();
      if (!fromViewer && tab !== "3d") setGlbVersion((v) => v + 1);
    }
    if (fromViewer) return;
    const view = answer.actions.filter((a) => ["teleport", "roof", "view", "route", "highlight", "reload"].includes(a.type));
    if (tab === "3d") sendToViewer(view);
    else if (answer.actions.some((a) => ["teleport", "roof", "view"].includes(a.type))) {
      pendingActions.current = view;
      setTab("3d");
    }
  }

  useEffect(() => {
    function onMessage(event) {
      const data = event.data || {};
      if (data.type === "spatial-copilot:answer" && data.answer) onAnswer(data.answer, true);
    }
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  });

  const isDxf = file?.name.toLowerCase().endsWith(".dxf");

  async function onUpload(event) {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      const result = await uploadBlueprint(file, { engine, pixelsPerMeter: ppm, units });
      setBlueprint({ id: result.id, filename: result.filename, floorplan: result.floorplan, confirmed: false });
      setLog([]);
      setHere(null);
      setTab("plan");
      setGlbVersion((v) => v + 1);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function onReload() {
    // Picks up changes made elsewhere (e.g. scale calibration in its own page).
    if (!blueprint) return;
    try {
      const floorplan = await getFloorplan(blueprint.id);
      setBlueprint({ ...blueprint, floorplan });
      setGlbVersion((v) => v + 1);
    } catch (e) {
      setError(e.message);
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <h1>Spatial Copilot</h1>
        <span className="subtitle">Blueprint → walls, doors, windows, rooms → 3D</span>
        <nav>
          <a href="/docs" target="_blank" rel="noreferrer">API docs</a>
        </nav>
      </header>

      <aside className="sidebar">
        <form className="card" onSubmit={onUpload}>
          <h2>1 · Upload a plan</h2>
          <DropZone file={file} onFile={setFile} />

          {file && !isDxf && (
            <>
              <label>
                Engine
                <select value={engine} onChange={(e) => setEngine(e.target.value)}>
                  <option value="auto">Auto (trained model if present)</option>
                  <option value="yolo">YOLO model</option>
                  <option value="opencv">OpenCV (no model)</option>
                </select>
              </label>
              <label>
                Pixels per metre <span className="hint">optional — leave empty to estimate</span>
                <input type="number" min="1" step="any" value={ppm}
                       onChange={(e) => setPpm(e.target.value)} placeholder="e.g. 50" />
              </label>
            </>
          )}
          {file && isDxf && (
            <label>
              Drawing units <span className="hint">only if the file's own units are wrong</span>
              <select value={units} onChange={(e) => setUnits(e.target.value)}>
                <option value="">From the file</option>
                <option value="mm">millimetres</option>
                <option value="cm">centimetres</option>
                <option value="m">metres</option>
                <option value="in">inches</option>
                <option value="ft">feet</option>
              </select>
            </label>
          )}

          <button type="submit" className="primary" disabled={!file || busy}>
            {busy ? "Processing…" : "Process plan"}
          </button>
          {error && <p className="error">{error}</p>}
        </form>

        {blueprint && <Summary blueprint={blueprint} onReload={onReload} />}
        {blueprint && (
          <FixPanel
            blueprint={blueprint}
            onChange={(floorplan) => {
              setBlueprint((b) => ({ ...b, floorplan, route: [] }));
              setGlbVersion((v) => v + 1);
            }}
          />
        )}
        {blueprint && (
          <AssistantPanel blueprint={blueprint} log={log} here={here} onAnswer={onAnswer} />
        )}
      </aside>

      <main className="main">
        {!blueprint ? (
          <div className="empty">
            <p>Upload a DXF, image or PDF floor plan to see its walls, doors, windows and rooms.</p>
            <p className="hint">Doors are drawn green and windows blue; open the 3D tab to walk through it.</p>
          </div>
        ) : (
          <>
            <div className="tabs">
              {[["plan", "2D plan"], ["3d", "3D model"], ["details", "Details"]].map(([key, label]) => (
                <button key={key} className={tab === key ? "tab tab--on" : "tab"} onClick={() => setTab(key)}>
                  {label}
                </button>
              ))}
              <span className="filename">{blueprint.filename}</span>
            </div>
            {tab === "plan" && <PlanView floorplan={blueprint.floorplan} highlight={blueprint.route || []} />}
            {tab === "3d" && (
              <div className="viewer">
                <iframe
                  key={glbVersion}
                  ref={viewerRef}
                  allow="microphone; xr-spatial-tracking; fullscreen"
                  onLoad={() => {
                    if (pendingActions.current.length) {
                      sendToViewer(pendingActions.current);
                      pendingActions.current = [];
                    }
                  }}
                  title="3D model"
                  src={`/static/viewer.html?src=${encodeURIComponent(glbUrl(blueprint.id))}&name=${encodeURIComponent(blueprint.filename)}`}
                />
              </div>
            )}
            {tab === "details" && <Details floorplan={blueprint.floorplan} />}
          </>
        )}
      </main>
    </div>
  );
}

function DropZone({ file, onFile }) {
  const input = useRef(null);
  const [over, setOver] = useState(false);
  return (
    <div
      className={`drop ${over ? "drop--over" : ""}`}
      onClick={() => input.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]);
      }}
    >
      <input ref={input} type="file" accept={ACCEPT} hidden
             onChange={(e) => e.target.files[0] && onFile(e.target.files[0])} />
      {file ? (
        <>
          <strong>{file.name}</strong>
          <span className="hint">{(file.size / 1024).toFixed(0)} KB · click to change</span>
        </>
      ) : (
        <>
          <strong>Drop a file here</strong>
          <span className="hint">or click to browse · DXF, PNG, JPG, PDF</span>
        </>
      )}
    </div>
  );
}

function Summary({ blueprint, onReload }) {
  const fp = blueprint.floorplan;
  const doors = fp.openings.filter((o) => o.kind === "door").length;
  const windows = fp.openings.length - doors;
  const uncalibrated = fp.warnings.some((w) => w.startsWith("Scale uncalibrated"));
  return (
    <div className="card">
      <h2>2 · Check the result</h2>
      <div className="stats">
        <Stat label="Rooms" value={fp.rooms.length} />
        <Stat label="Doors" value={doors} className="stat--door" />
        <Stat label="Windows" value={windows} className="stat--window" />
        <Stat label="Walls" value={fp.walls.length} />
      </div>
      {uncalibrated && (
        <p className="warn">
          Scale is estimated. For true sizes, calibrate it against a known dimension.
        </p>
      )}
      <div className="row">
        {fp.source_format === "raster" && (
          <a className="button" href={`/static/calibrate.html?id=${blueprint.id}`} target="_blank" rel="noreferrer">
            Calibrate scale
          </a>
        )}
        <button type="button" onClick={onReload}>Reload</button>
        <a className="button" href={glbUrl(blueprint.id)} download={`${blueprint.filename}.glb`}>Download GLB</a>
      </div>
    </div>
  );
}

function Stat({ label, value, className = "" }) {
  return (
    <div className={`stat ${className}`}>
      <span className="stat-value">{value}</span>
      <span className="stat-label">{label}</span>
    </div>
  );
}

function FixPanel({ blueprint, onChange }) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [reply, setReply] = useState(null); // { understood, notes, by } or { review, notes }
  const [status, setStatus] = useState(null);
  const fp = blueprint.floorplan;
  const assumptions = fp.assumptions || [];

  useEffect(() => {
    llmStatus().then(setStatus).catch(() => setStatus(null));
  }, []);

  async function act(kind, fn) {
    setBusy(kind);
    setError("");
    try {
      const result = await fn();
      onChange(result.floorplan);
      return result;
    } catch (e) {
      setError(e.message);
      return null;
    } finally {
      setBusy("");
    }
  }

  async function submit(event) {
    event.preventDefault();
    if (!text.trim()) return;
    const result = await act("fix", () => correct(blueprint.id, text));
    if (result) {
      setReply({ understood: result.understood, notes: result.notes, by: result.interpreted_by });
      setText("");
    }
  }

  async function runReview() {
    const result = await act("review", () => review(blueprint.id));
    if (result) setReply({ review: result, notes: result.notes });
  }

  const unnamed = fp.rooms.find((r) => !r.label);
  const examples = [
    unnamed ? `${unnamed.id} is the sauna` : null,
    fp.rooms.length >= 2 ? `${fp.rooms[0].id} and ${fp.rooms[1].id} are one room` : null,
    fp.stairs?.length ? "stair 0 is a chimney" : null,
    fp.openings.length ? "opening 0 is a door" : null,
  ].filter(Boolean);

  const llmOn = status?.enabled && status?.reachable;
  return (
    <form className="card" onSubmit={submit}>
      <h2>3 · Correct it</h2>
      <p className="fix-status">
        <i className={`dot ${llmOn ? "dot--on" : status?.enabled ? "dot--off" : ""}`} />
        {llmOn
          ? <>LLM <b>{status.model}</b> reads your corrections and reviews the plan.</>
          : status?.enabled
            ? <>LLM is on but not ready ({status.last_error || `not reachable at ${status.url}`}); plain rules are used.</>
            : <>No LLM: {status?.last_error || "start Ollama and reload"}. Plain rules read your corrections.</>}
      </p>
      <textarea
        className="fix-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) submit(e); }}
        placeholder="Tell it what is wrong, e.g. room 3 is the sauna; the stair in the WC is a bench"
      />
      <div className="row">
        <button type="submit" className="primary" disabled={!!busy || !text.trim()}>
          {busy === "fix" ? "Applying…" : "Apply"}
        </button>
        <button type="button" disabled={!!busy} onClick={runReview}
                title="Let the LLM (or rules) name rooms and flag doubtful detections">
          {busy === "review" ? "Reviewing… (≈1 min on CPU)" : "AI review"}
        </button>
        <button type="button" disabled={!!busy || !(fp.corrections?.length || assumptions.length)}
                onClick={() => act("undo", () => undo(blueprint.id)).then((r) => r && setReply(null))}>
          Undo
        </button>
      </div>
      {examples.length > 0 && !reply && (
        <div className="chips">
          {examples.map((q) => (
            <button type="button" key={q} className="chip" onClick={() => setText(q)}>{q}</button>
          ))}
        </div>
      )}
      {error && <p className="error">{error}</p>}
      {reply?.understood && (
        <>
          <p className="source">Understood ({reply.by === "llm" ? "LLM" : reply.by}):</p>
          <ul className="understood">{reply.understood.map((u, i) => <li key={i}>{u}</li>)}</ul>
        </>
      )}
      {reply?.review && (
        <p className="source">
          Review by {reply.review.source === "llm" ? "the LLM" : "rules"}: {reply.review.applied} room
          name{reply.review.applied === 1 ? "" : "s"} assumed, {reply.review.suggestions} to check.
        </p>
      )}
      {reply?.notes?.length > 0 && (
        <ul className="notes">{reply.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
      )}
      {assumptions.length > 0 && (
        <ul className="assumptions">
          {assumptions.map((a, i) => (
            <li key={i}>
              <span className="what">
                <b>{a.target}</b>: {a.claim}
                {a.reason && <span className="why">{a.reason}</span>}
              </span>
              <span className="pill" title={`${a.source}, confidence ${a.confidence}`}>
                {Math.round(a.confidence * 100)}%
              </span>
              {a.applied
                ? <span className="pill pill--applied">assumed</span>
                : a.op && (
                  <button type="button" disabled={!!busy}
                          onClick={() => act("accept", () => acceptAssumptions(blueprint.id, [i]))}>
                    Accept
                  </button>
                )}
            </li>
          ))}
        </ul>
      )}
    </form>
  );
}

function AssistantPanel({ blueprint, log, here, onAnswer }) {
  const [text, setText] = useState("");
  const [status, setStatus] = useState({ engine: "none" });
  const [listening, setListening] = useState(false);
  const [busy, setBusy] = useState(false);
  const [heard, setHeard] = useState("");
  const [error, setError] = useState("");
  const [voiceOn, setVoiceOn] = useState(true);
  const listener = useRef(null);
  const logEnd = useRef(null);
  const rooms = blueprint.floorplan.rooms;
  const names = rooms.map((r) => r.label).filter(Boolean);

  useEffect(() => {
    voiceStatus().then((s) => {
      setStatus(s);
      listener.current = createListener(s.engine, setHeard);
    });
    return () => listener.current?.close();
  }, []);
  useEffect(() => {
    logEnd.current?.scrollIntoView({ block: "nearest" });
  }, [log.length]);

  const examples = [
    names[0] ? `take me to the ${names[0].toLowerCase()}` : "what rooms are there",
    names[1] ? `how do I get to the ${names[1].toLowerCase()}` : "describe the house",
    "where is the nearest exit",
    names[0] ? `how big is the ${names[0].toLowerCase()}` : "what's the total area",
  ];

  async function run(promise) {
    setBusy(true);
    setError("");
    try {
      const answer = await promise;
      if (voiceOn) speak(answer.reply);
      onAnswer(answer);
    } catch (e) {
      setError(e.message);
      if (voiceOn) speak(e.message);
    } finally {
      setBusy(false);
      setHeard("");
    }
  }

  function send(question) {
    if (!question.trim() || busy) return;
    setText("");
    run(assistant(blueprint.id, question, here ? { room: here } : {}));
  }

  async function down(event) {
    event.preventDefault();
    if (busy || listening || !listener.current) return;
    // Keep the button's pointer even if the layout moves under it.
    event.currentTarget.setPointerCapture?.(event.pointerId);
    setError("");
    setHeard("");
    try {
      await listener.current.start();
      setListening(true);
    } catch (e) {
      setError(`Microphone: ${e.message}`);
    }
  }

  async function up() {
    if (!listening) return;
    setListening(false);
    const got = await listener.current.stop();
    if (got.audio) {
      if (got.audio.size < 1200) return setError(`Too short: hold the button while you talk.`);
      run(assistantAudio(blueprint.id, got.audio, got.ext, here ? { room: here } : {}));
    } else if (got.text) {
      setHeard(got.text);
      send(got.text);
    } else {
      setError("I didn't hear anything.");
    }
  }

  const hereLabel = here ? rooms.find((r) => r.id === here)?.label || here : null;
  return (
    <section className="card assistant">
      <h2>4 · Ask the assistant</h2>
      <div className="log">
        {log.length === 0 && (
          <p className="hint">Hold the mic (or type) and ask: move around the 3D model, find routes and
            exits, sizes, or fix names (&ldquo;this room is the sauna&rdquo;).</p>
        )}
        {log.map((a, i) => (
          <div key={i} className="turn">
            <p className="said">{a.text}</p>
            <p className="reply">{a.reply}</p>
          </div>
        ))}
        {listening && <p className="said live">{heard || "Listening…"}</p>}
        {busy && !listening && <p className="said live">{heard ? `${heard} …` : "Thinking…"}</p>}
        <div ref={logEnd} />
      </div>
      <form className="row" onSubmit={(e) => { e.preventDefault(); send(text); }}>
        <button
          type="button"
          className={listening ? "mic mic--on" : "mic"}
          disabled={status.engine === "none" || busy}
          onPointerDown={down}
          onPointerUp={up}
          onPointerCancel={up}
          title="Hold to talk"
        >
          🎤
        </button>
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="take me to the kitchen" />
        <button type="submit" className="primary" disabled={busy || !text.trim()}>Ask</button>
      </form>
      <div className="chips">
        {examples.map((q) => (
          <button type="button" key={q} className="chip" onClick={() => send(q)}>{q}</button>
        ))}
      </div>
      {error && <p className="error">{error}</p>}
      <p className="hint">
        {status.engine === "whisper" && `Listening with Whisper (${status.model}) on the server. `}
        {status.engine === "browser" && "Listening with the browser's speech recognition (for VR, install faster-whisper). "}
        {status.engine === "none" && "No speech recognition in this browser: type instead. "}
        {hereLabel && <>You are in <strong>{hereLabel}</strong>. </>}
        <label className="inline">
          <input type="checkbox" checked={voiceOn} onChange={(e) => setVoiceOn(e.target.checked)} /> speak replies
        </label>
      </p>
    </section>
  );
}

function Details({ floorplan }) {
  return (
    <div className="details">
      <h3>Doors and windows</h3>
      {floorplan.openings.length === 0 ? (
        <p className="hint">None detected.</p>
      ) : (
        <table>
          <thead>
            <tr><th>#</th><th>Kind</th><th>Width</th><th>Wall</th><th>Confidence</th></tr>
          </thead>
          <tbody>
            {floorplan.openings.map((o, i) => (
              <tr key={i}>
                <td>{i}</td>
                <td><span className={`tag tag--${o.kind}`}>{o.kind}</span></td>
                <td>{o.width_m.toFixed(2)} m</td>
                <td>{o.wall_index ?? "—"}</td>
                <td>{o.confidence}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <h3>Rooms</h3>
      <table>
        <thead><tr><th>Id</th><th>Name</th><th>Area</th><th>Name from</th></tr></thead>
        <tbody>
          {floorplan.rooms.map((r) => (
            <tr key={r.id}>
              <td>{r.id}</td>
              <td>{r.label || "—"}</td>
              <td>{r.area_m2.toFixed(2)} m²</td>
              <td title={r.label_reason || ""}>
                {r.label_source || "—"}
                {r.label_confidence != null && r.label_source !== "human"
                  ? ` (${Math.round(r.label_confidence * 100)}%)` : ""}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {(floorplan.stairs || []).length > 0 && (
        <>
          <h3>Stairs</h3>
          <table>
            <thead><tr><th>#</th><th>Room</th><th>Treads</th><th>Width</th><th>Checked</th></tr></thead>
            <tbody>
              {floorplan.stairs.map((st, i) => (
                <tr key={i}>
                  <td>{i}</td><td>{st.room_id || "—"}</td><td>{st.treads}</td>
                  <td>{st.width_m.toFixed(2)} m</td><td>{st.verified ? "yes" : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
      {(floorplan.corrections || []).length > 0 && (
        <>
          <h3>Your corrections</h3>
          <ul className="warnings">
            {floorplan.corrections.map((c, i) => (
              <li key={i}>“{c.text}” <span className="hint">({c.interpreted_by})</span></li>
            ))}
          </ul>
        </>
      )}
      <h3>Notes from the parser</h3>
      <ul className="warnings">
        {floorplan.warnings.map((w, i) => <li key={i}>{w}</li>)}
      </ul>
    </div>
  );
}
