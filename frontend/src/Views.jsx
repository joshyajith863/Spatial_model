// The two table views: everything read from the plan, and light and air by room.
import { plain } from "./words.js";
import { LEGEND_GRADIENT, STATUS_CLASS } from "./daylight.js";
import PlanView from "./PlanView.jsx";

export function Details({ floorplan }) {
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
              <td>{plain(r.id, true)}</td>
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

function Pill({ status }) {
  return <span className={`pill pill--${STATUS_CLASS[status] || "na"}`}>{status}</span>;
}

export function LightView({ env, floorplan, building, level }) {
  const lv = (building ? env.levels.find((l) => l.index === level) : env.levels[0]) || env.levels[0];
  const findings = env.findings.filter((f) => f.level === null || f.level === lv.index);
  return (
    <div className="lightview">
      <div className="lightview-plan"><PlanView floorplan={floorplan} heat={lv} /></div>
      <div className="lightview-table">
        <table>
          <thead>
            <tr>
              <th>Room</th><th>Daylight</th><th>Lux</th><th>Target</th><th></th>
              <th>Windows</th><th>Air</th><th>ACH</th><th></th>
            </tr>
          </thead>
          <tbody>
            {lv.rooms.map((r) => (
              <tr key={r.room_id}>
                <td>{plain(r.name || r.label || r.room_id, true)}</td>
                <td>{r.daylight.avg_df.toFixed(1)}%</td>
                <td>{r.daylight.avg_lux}</td>
                <td>{r.daylight.target_df ? `${r.daylight.target_df}%` : "—"}</td>
                <td><Pill status={r.daylight.status} /></td>
                <td title={`${r.window_area_m2} m² of window, ${r.openable_area_m2} m² opens`}>
                  {(r.window_to_floor * 100).toFixed(0)}% of floor{r.sectors.length ? ` · ${r.sectors.join("/")}` : ""}
                </td>
                <td>{r.ventilation.mode}{r.ventilation.via_label ? ` via ${r.ventilation.via_label}` : ""}</td>
                <td>{r.ventilation.ach}</td>
                <td><Pill status={r.ventilation.status} /></td>
              </tr>
            ))}
          </tbody>
        </table>
        {env.stack && <p className="hint stack">{env.stack.message}</p>}
        {findings.length > 0 && (
          <ul className="warnings">{findings.map((f, i) => <li key={i}>{f.message}</li>)}</ul>
        )}
        <details>
          <summary className="hint">How this was worked out</summary>
          <ul className="notes">{[...env.notes, ...env.basis].map((b, i) => <li key={i}>{b}</li>)}</ul>
        </details>
        <p className="hint">
          <i className="heat-bar" style={{ background: LEGEND_GRADIENT }} /> daylight factor 0 · 1 · 2 · 3 · 5%+ —
          lux = daylight factor × {env.sky_lux.toLocaleString()} lux overcast sky.
        </p>
      </div>
    </div>
  );
}
