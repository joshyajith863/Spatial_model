import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { createApi } from "./api.js";

const Field = ({ label, children }) => <label className="field"><span>{label}</span>{children}</label>;
const Btn = ({ busy, children, ...props }) => (
  <button disabled={!!busy} {...props}>{busy ? "…" : children}</button>
);

// JSON-body endpoints share one editor; remount via `key` when the blueprint id changes.
function JsonPanel({ title, body, onSend, busy }) {
  const [text, setText] = useState(() => JSON.stringify(body, null, 2));
  const [error, setError] = useState("");
  const send = () => {
    try { setError(""); onSend(JSON.parse(text)); }
    catch (e) { setError(e.message); }
  };
  return (
    <div className="panel">
      <h3>{title}</h3>
      <textarea rows={6} value={text} onChange={(e) => setText(e.target.value)} />
      {error && <p className="error">{error}</p>}
      <Btn busy={busy} onClick={send}>Send</Btn>
    </div>
  );
}

function App() {
  const [base, setBase] = useState(() => localStorage.getItem("apiBase") || "http://localhost:8000");
  const [id, setId] = useState("");
  const [f, setF] = useState({ file: null, ocrFile: null, engine: "yolo", conf: "0.05", ppm: "", labels: "off", units: "", imgsz: "1280", minConf: "0.5", doorWidth: "0.9" });
  const [result, setResult] = useState(null);
  const [asset, setAsset] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");
  const assetUrl = useRef(null);
  const api = createApi(base);

  useEffect(() => { localStorage.setItem("apiBase", base); }, [base]);
  useEffect(() => () => { if (assetUrl.current) URL.revokeObjectURL(assetUrl.current); }, []);

  const set = (key) => (e) => setF((v) => ({ ...v, [key]: e.target.value }));
  const run = async (label, fn) => {
    setBusy(label); setError("");
    try {
      const data = await fn();
      setResult({ label, data });
      if (assetUrl.current) { URL.revokeObjectURL(assetUrl.current); assetUrl.current = null; }
      setAsset(null);
    } catch (e) { setError(`${label}: ${e.message}`); setResult(null); }
    finally { setBusy(""); }
  };
  const runAsset = (label, fn) => run(label, async () => {
    const blob = await fn();
    if (assetUrl.current) URL.revokeObjectURL(assetUrl.current);
    assetUrl.current = URL.createObjectURL(blob);
    setAsset({ url: assetUrl.current, type: blob.type });
    return { label, size_bytes: blob.size, content_type: blob.type };
  });

  const num = (v) => (v === "" ? undefined : Number(v));

  return (
    <main>
      <h1>Spatial Copilot — API console</h1>

      <section>
        <h2>Connection</h2>
        <Field label="API base"><input value={base} onChange={(e) => setBase(e.target.value)} /></Field>
        <Btn busy={busy} onClick={() => run("GET /health", () => api.health())}>GET /health</Btn>{" "}
        <a href={`${base}/docs`} target="_blank" rel="noreferrer">/docs</a>{" "}
        <a href={`${base}/openapi.json`} target="_blank" rel="noreferrer">/openapi.json</a>{" "}
        <a href={`${base}/`} target="_blank" rel="noreferrer">viewer (/)</a>
      </section>

      <section>
        <h2>Upload &amp; OCR</h2>
        <Field label="Blueprint file (.dxf / image / pdf)">
          <input type="file" onChange={(e) => setF((v) => ({ ...v, file: e.target.files[0] }))} />
        </Field>
        <div className="grid">
          <Field label="engine"><select value={f.engine} onChange={set("engine")}><option>auto</option><option>yolo</option><option>opencv</option></select></Field>
          <Field label="conf"><input value={f.conf} onChange={set("conf")} /></Field>
          <Field label="pixels_per_meter"><input value={f.ppm} onChange={set("ppm")} placeholder="optional" /></Field>
          <Field label="labels"><select value={f.labels} onChange={set("labels")}><option>off</option><option>on</option></select></Field>
          <Field label="units (DXF)"><input value={f.units} onChange={set("units")} placeholder="mm / cm / m / in / ft" /></Field>
          <Field label="imgsz (YOLO)"><input value={f.imgsz} onChange={set("imgsz")} /></Field>
        </div>
        <p>CAD-style plans: <code>engine=yolo</code>, <code>conf=0.05</code>, <code>imgsz=1280</code>, with the backend started using <code>SPATIAL_YOLO_WEIGHTS=weights/floorcad.pt</code>.</p>
        <Btn busy={busy} disabled={!f.file} onClick={() => run("POST /api/blueprints/upload", () => api.upload(f.file, {
          engine: f.engine, conf: num(f.conf), imgsz: num(f.imgsz), pixels_per_meter: num(f.ppm), labels: f.labels, units: f.units || undefined,
        }))}>Upload blueprint</Btn>
        <hr />
        <Field label="Raster image for OCR"><input type="file" accept="image/*" onChange={(e) => setF((v) => ({ ...v, ocrFile: e.target.files[0] }))} /></Field>
        <Btn busy={busy} disabled={!f.ocrFile} onClick={() => run("POST /api/blueprints/ocr", () => api.ocr(f.ocrFile))}>OCR text only (no 3D)</Btn>
        <p>Text-only probe: returns image dimensions and detected words. It does not create a blueprint or a 3D model. To name rooms, upload the image as a blueprint and use <b>Read labels</b> in the Blueprint section.</p>
      </section>

      <section>
        <h2>Blueprint <small>set the id returned by upload</small></h2>
        <Field label="blueprint_id"><input value={id} onChange={(e) => setId(e.target.value)} placeholder="uuid" /></Field>
        <p><a href={`${base}/static/viewer.html?id=${encodeURIComponent(id)}`} target="_blank" rel="noreferrer">Open 3D viewer + HUD</a> — click Confirm first, then type a query in the viewer.</p>
        <div className="buttons">
          <Btn disabled={!id} busy={busy} onClick={() => run("GET /blueprints/{id}", () => api.summary(id))}>Summary</Btn>
          <Btn disabled={!id} busy={busy} onClick={() => run("GET /floorplan", () => api.floorplan(id))}>Floorplan</Btn>
          <Btn disabled={!id} busy={busy} onClick={() => run("GET /openings", () => api.openings(id))}>Openings</Btn>
          <Btn disabled={!id} busy={busy} onClick={() => run("POST /confirm", () => api.confirm(id))}>Confirm</Btn>
          <Btn disabled={!id} busy={busy} onClick={() => runAsset("GET /image", () => api.image(id))}>Image</Btn>
          <Btn disabled={!id} busy={busy} onClick={() => runAsset("GET /glb", () => api.blueprintGlb(id))}>GLB</Btn>
          <Btn disabled={!id} busy={busy} onClick={() => run("GET /hud", () => api.hud(id))}>HUD</Btn>
          <Btn disabled={!id} busy={busy} onClick={() => run("GET /egress", () => api.egress(id, num(f.doorWidth)))}>Egress</Btn>
          <Btn disabled={!id} busy={busy} onClick={() => run("GET /dimensions", () => api.dimensions(id, num(f.minConf)))}>Dimensions</Btn>
          <Btn disabled={!id} busy={busy} onClick={() => run("POST /labels", () => api.labels(id, num(f.minConf)))}>Read labels</Btn>
        </div>
        <div className="grid">
          <Field label="min_confidence"><input value={f.minConf} onChange={set("minConf")} /></Field>
          <Field label="min_door_width_m"><input value={f.doorWidth} onChange={set("doorWidth")} /></Field>
        </div>
      </section>

      <section>
        <h2>Bodies &amp; analysis</h2>
        <div className="grid">
          <JsonPanel key={"cal-" + id} title="POST /calibrate" body={{ pixels_per_meter: 48.5 }} busy={busy}
            onSend={(body) => run("POST /calibrate", () => api.calibrate(id, body))} />
          <JsonPanel key={"edit-" + id} title="PATCH /blueprints/{id}" body={{ rooms: [], delete_openings: [], exits: [] }} busy={busy}
            onSend={(body) => run("PATCH /blueprints/{id}", () => api.edit(id, body))} />
          <JsonPanel key={"mesh-" + id} title="POST /api/mesh/to-glb" body={{ blueprint_id: id || null, sample: !id, wall_height_m: 2.7, wall_thickness_m: 0.15, include_floors: true, include_ceiling: false, include_openings: true }} busy={busy}
            onSend={(body) => run("POST /api/mesh/to-glb", () => api.toGlb(body))} />
          <JsonPanel key={"query-" + id} title="POST /api/query/" body={{ blueprint_id: id, text: "find the path from kitchen to bedroom" }} busy={busy}
            onSend={(body) => run("POST /api/query/", () => api.query(body))} />
          <JsonPanel key={"site-" + id} title="POST /api/site/report" body={{ blueprint_id: id, latitude: 55, north_offset_deg: 0, sill_m: 0.9, head_m: 2.1 }} busy={busy}
            onSend={(body) => run("POST /api/site/report", () => api.siteReport(body))} />
        </div>
        <Btn busy={busy} onClick={() => runAsset("GET /api/mesh/sample/glb", () => api.sampleGlb())}>GET /api/mesh/sample/glb</Btn>
      </section>

      <section>
        <h2>Response</h2>
        {error && <p className="error">{error}</p>}
        {asset && (asset.type.startsWith("image/")
          ? <img className="preview" src={asset.url} alt="blueprint" />
          : <p><a href={asset.url} target="_blank" rel="noreferrer">Open GLB</a></p>)}
        {result?.data?.url && <p><a href={base + result.data.url} target="_blank" rel="noreferrer">Open generated GLB</a></p>}
        <pre>{result ? JSON.stringify(result.data, null, 2) : "No response yet."}</pre>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);

