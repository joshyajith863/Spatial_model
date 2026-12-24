import { useMemo, useState } from "react";
import { dfColor, LEGEND_GRADIENT } from "./daylight.js";

// Top-down drawing of a NormalizedFloorplan (metres, y-up) as SVG.
// Walls use their measured thickness, doors are green, windows blue, stairs
// are drawn with their treads, wardrobes as pale blocks, and the rooms on the last query's route are
// highlighted.

const DEFAULT_WALL_M = 0.15;

// Tread lines of a stair footprint: parallel to the side as long as the stair
// is wide, evenly spaced along the other side.
// Names a machine guessed (LLM or rules) are shown with a "?" until a person confirms.
import { plain } from "./words.js";
const assumed = (room) => room.label && (room.label_source === "llm" || room.label_source === "rules");

function roomTitle(room) {
  const from = {
    human: "named by you", drawing: "from the drawing", ocr: "read from the drawing",
    fixtures: "from its fixtures", llm: "assumed by the LLM", rules: "assumed by rules",
  }[room.label_source];
  const parts = [plain(room.id, true), room.label, from, room.label_reason].filter(Boolean);
  return parts.join(" · ");
}

function treadLines(stair) {
  const [a, b, c, d] = stair.polygon;
  const len = (p, q) => Math.hypot(q.x - p.x, q.y - p.y);
  const acrossAB = Math.abs(len(a, b) - stair.width_m) <= Math.abs(len(a, d) - stair.width_m);
  const [s0, s1, e0, e1] = acrossAB ? [a, b, d, c] : [a, d, b, c];
  const n = Math.max(1, stair.treads - 1);
  return Array.from({ length: stair.treads }, (_, i) => {
    const t = i / n;
    return [
      { x: s0.x + (e0.x - s0.x) * t, y: s0.y + (e0.y - s0.y) * t },
      { x: s1.x + (e1.x - s1.x) * t, y: s1.y + (e1.y - s1.y) * t },
    ];
  });
}

// `heat` (optional): a level of the daylight report, { points: [[x, y, df]],
// grid_m, offset: [dx, dy] } - drawn as coloured tiles under the walls.
export default function PlanView({ floorplan, highlight = [], heat = null, idea = null, walls = null }) {
  const [hover, setHover] = useState(null);

  const view = useMemo(() => {
    const [minx, miny, maxx, maxy] = floorplan.bounds;
    const pad = Math.max(maxx - minx, maxy - miny) * 0.04 + 0.3;
    return {
      x: minx - pad,
      y: -(maxy + pad), // SVG is y-down: draw at -y
      w: maxx - minx + 2 * pad,
      h: maxy - miny + 2 * pad,
    };
  }, [floorplan]);

  const highlighted = new Set(highlight);
  const labelSize = Math.max(view.w, view.h) / 55;

  const centroid = (polygon) => {
    // Area-weighted centroid; falls back to the vertex mean for slivers.
    let a = 0, cx = 0, cy = 0;
    polygon.forEach((p, i) => {
      const q = polygon[(i + 1) % polygon.length];
      const f = p.x * q.y - q.x * p.y;
      a += f;
      cx += (p.x + q.x) * f;
      cy += (p.y + q.y) * f;
    });
    if (Math.abs(a) < 1e-9) {
      const n = polygon.length;
      return [polygon.reduce((s, p) => s + p.x, 0) / n, polygon.reduce((s, p) => s + p.y, 0) / n];
    }
    return [cx / (3 * a), cy / (3 * a)];
  };

  return (
    <div className="plan">
      <svg viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`} preserveAspectRatio="xMidYMid meet">
        <g transform="scale(1,-1)">
          {floorplan.rooms.map((room) => (
            <polygon
              key={room.id}
              points={room.polygon.map((p) => `${p.x},${p.y}`).join(" ")}
              className={`room ${highlighted.has(room.id) ? "room--on" : ""}`}
              onMouseEnter={() => setHover(room.id)}
              onMouseLeave={() => setHover(null)}
            />
          ))}
          {heat && (heat.points || []).map(([x, y, df], i) => {
            const g = (heat.grid_m || 0.5) * 0.96;
            const [dx, dy] = heat.offset || [0, 0];
            return (
              <rect key={`h${i}`} x={x - dx - g / 2} y={y - dy - g / 2} width={g} height={g}
                    fill={dfColor(df)} className="heat"><title>{`${df.toFixed(1)}% daylight`}</title></rect>
            );
          })}
          {(floorplan.stairs || []).map((st, i) => (
            <g key={`stair-${i}`} className="stair">
              <title>{`stair ${i} · ${st.treads} treads · ${st.tread_depth_m.toFixed(2)} m deep · ${st.width_m.toFixed(2)} m wide`}</title>
              <polygon points={st.polygon.map((p) => `${p.x},${p.y}`).join(" ")} className="stair-outline" />
              {treadLines(st).map(([p, q], j) => (
                <line key={j} x1={p.x} y1={p.y} x2={q.x} y2={q.y} className="stair-tread" />
              ))}
            </g>
          ))}
          {(floorplan.cabinets || []).map((c, i) => (
            <polygon key={`cab-${i}`} points={c.polygon.map((p) => `${p.x},${p.y}`).join(" ")} className="cabinet">
              <title>{`wardrobe · ${c.width_m.toFixed(2)} × ${c.depth_m.toFixed(2)} m · ${c.units} unit(s) · ${c.height_m} m tall (assumed)`}</title>
            </polygon>
          ))}
          {floorplan.walls.map((w, i) => (
            <line
              key={i}
              x1={w.start.x} y1={w.start.y} x2={w.end.x} y2={w.end.y}
              className="wall"
              strokeWidth={w.thickness_m || DEFAULT_WALL_M}
            />
          ))}
          {["down", "built"].flatMap((kind) => (walls?.[kind] || []).map(([x0, y0, x1, y1], i) => (
            <line key={`${kind}-${i}`} x1={x0} y1={y0} x2={x1} y2={y1} className={`wall-${kind}`} />
          )))}
          {floorplan.openings.map((o, i) => (
            <line
              key={i}
              x1={o.start.x} y1={o.start.y} x2={o.end.x} y2={o.end.y}
              className={`opening opening--${o.kind} ${o.confidence < 0.6 ? "opening--unsure" : ""}`}
              strokeWidth={Math.max(0.12, (floorplan.walls[o.wall_index]?.thickness_m || DEFAULT_WALL_M) * 1.1)}
            >
              <title>{`opening ${i} · ${o.kind} · ${o.width_m.toFixed(2)} m · confidence ${o.confidence}${o.verified ? " · checked by you" : ""}`}</title>
            </line>
          ))}
          {(idea?.ops || []).map((op, i) => {
            const at = op.op === "add_opening" ? op
              : op.op === "delete_opening" || op.op === "set_opening_kind" ? floorplan.openings[op.opening] : null;
            return at && (
              <line key={`idea-${i}`} x1={at.start.x} y1={at.start.y} x2={at.end.x} y2={at.end.y}
                    className={op.op !== "delete_opening" ? "idea-add" : "idea-remove"} />
            );
          })}
        </g>
        {floorplan.rooms.map((room) => {
          const [cx, cy] = centroid(room.polygon);
          return (
            <text
              key={room.id}
              x={cx} y={-cy}
              fontSize={labelSize}
              className={`room-label ${hover === room.id ? "room-label--hover" : ""} ${assumed(room) ? "room-label--assumed" : ""}`}
            >
              <title>{roomTitle(room)}</title>
              <tspan x={cx} dy="-0.2em">{room.label ? `${room.label}${assumed(room) ? "?" : ""}` : plain(room.id, true)}</tspan>
              <tspan x={cx} dy="1.2em" className="room-area">{room.area_m2.toFixed(1)} m²</tspan>
            </text>
          );
        })}
      </svg>
      <div className="legend">
        <span><i className="swatch swatch--wall" /> wall</span>
        <span><i className="swatch swatch--door" /> door</span>
        <span><i className="swatch swatch--window" /> window</span>
        {(floorplan.stairs || []).length > 0 && (
          <span><i className="swatch swatch--stair" /> stair ({floorplan.stairs.length})</span>
        )}
        {(floorplan.cabinets || []).length > 0 && (
          <span><i className="swatch swatch--cabinet" /> wardrobe ({floorplan.cabinets.length})</span>
        )}
        <span><i className="swatch swatch--unsure" /> unsure (low confidence)</span>
        {walls && <span><i className="swatch swatch--built" /> new wall</span>}
        {walls?.down.length > 0 && <span><i className="swatch swatch--down" /> taken down</span>}
        {highlight.length > 0 && <span><i className="swatch swatch--route" /> {walls ? "changed room" : idea ? "suggestion" : "route"}</span>}
        {heat && (
          <span className="heat-legend">
            daylight factor <i className="heat-bar" style={{ background: LEGEND_GRADIENT }} />
            <span className="hint">0 · 1 · 2 · 3 · 5%+</span>
          </span>
        )}
      </div>
    </div>
  );
}
