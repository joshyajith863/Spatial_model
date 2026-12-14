import { useRef, useState } from "react";
import { ask, confirmBlueprint, getFloorplan, glbUrl, uploadBlueprint } from "./api.js";
import PlanView from "./PlanView.jsx";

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

  const isDxf = file?.name.toLowerCase().endsWith(".dxf");

  async function onUpload(event) {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      const result = await uploadBlueprint(file, { engine, pixelsPerMeter: ppm, units });
      setBlueprint({ id: result.id, filename: result.filename, floorplan: result.floorplan, confirmed: false });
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
          <AskPanel
            blueprint={blueprint}
            onConfirmed={() => setBlueprint((b) => ({ ...b, confirmed: true }))}
            onResult={(path) => {
              setBlueprint((b) => ({ ...b, route: path }));
              setTab("plan");
            }}
          />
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

function AskPanel({ blueprint, onConfirmed, onResult }) {
  const [text, setText] = useState("");
  const [answer, setAnswer] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const rooms = blueprint.floorplan.rooms;
  const names = rooms.map((r) => r.label || r.id);
  const labelOf = (id) => rooms.find((r) => r.id === id)?.label || id;

  const examples = names.length >= 2
    ? [`area of ${names[0]}`, `path from ${names[0]} to ${names[names.length - 1]}`, `egress from ${names[names.length - 1]}`]
    : names.length === 1 ? [`area of ${names[0]}`] : [];

  async function run(question) {
    if (!question.trim()) return;
    setBusy(true);
    setError("");
    setAnswer(null);
    try {
      if (!blueprint.confirmed) {
        await confirmBlueprint(blueprint.id); // builds the room graph once
        onConfirmed();
      }
      const response = await ask(blueprint.id, question);
      setAnswer(response);
      const r = response.result;
      onResult(r.path || (r.room ? [r.room] : []));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="card" onSubmit={(e) => { e.preventDefault(); run(text); }}>
      <h2>3 · Ask about it</h2>
      <div className="row">
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder="path from kitchen to bedroom" />
        <button type="submit" className="primary" disabled={busy || !text.trim()}>Ask</button>
      </div>
      {examples.length > 0 && (
        <div className="chips">
          {examples.map((q) => (
            <button type="button" key={q} className="chip" onClick={() => { setText(q); run(q); }}>{q}</button>
          ))}
        </div>
      )}
      {error && <p className="error">{error}</p>}
      {answer && <Answer answer={answer} labelOf={labelOf} />}
    </form>
  );
}

function Answer({ answer, labelOf }) {
  const { intent } = answer.structured_query;
  const r = answer.result;
  if (intent === "compute_area") {
    return <p className="answer"><strong>{labelOf(r.room)}</strong>: {r.area_m2.toFixed(2)} m²</p>;
  }
  if (r.path) {
    return (
      <div className="answer">
        <p>{r.path.map(labelOf).join(" → ")}</p>
        <p className="hint">
          {r.hops} door{r.hops === 1 ? "" : "s"} to go through
          {r.provisional_exits ? " · no exits marked, so end rooms are assumed to be exits" : ""}
        </p>
      </div>
    );
  }
  return <pre className="answer">{JSON.stringify(r, null, 2)}</pre>;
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
        <thead><tr><th>Id</th><th>Name</th><th>Area</th></tr></thead>
        <tbody>
          {floorplan.rooms.map((r) => (
            <tr key={r.id}><td>{r.id}</td><td>{r.label || "—"}</td><td>{r.area_m2.toFixed(2)} m²</td></tr>
          ))}
        </tbody>
      </table>
      <h3>Notes from the parser</h3>
      <ul className="warnings">
        {floorplan.warnings.map((w, i) => <li key={i}>{w}</li>)}
      </ul>
    </div>
  );
}
