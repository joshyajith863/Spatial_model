import { useMemo, useState } from "react";

// Top-down drawing of a NormalizedFloorplan (metres, y-up) as SVG.
// Walls use their measured thickness, doors are green, windows blue, stairs
// are drawn with their treads, and the rooms on the last query's route are
// highlighted.

const DEFAULT_WALL_M = 0.15;

// Tread lines of a stair footprint: parallel to the side as long as the stair
// is wide, evenly spaced along the other side.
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

export default function PlanView({ floorplan, highlight = [] }) {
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
          {(floorplan.stairs || []).map((st, i) => (
            <g key={`stair-${i}`} className="stair">
              <title>{`stair · ${st.treads} treads · ${st.tread_depth_m.toFixed(2)} m deep · ${st.width_m.toFixed(2)} m wide`}</title>
              <polygon points={st.polygon.map((p) => `${p.x},${p.y}`).join(" ")} className="stair-outline" />
              {treadLines(st).map(([p, q], j) => (
                <line key={j} x1={p.x} y1={p.y} x2={q.x} y2={q.y} className="stair-tread" />
              ))}
            </g>
          ))}
          {floorplan.walls.map((w, i) => (
            <line
              key={i}
              x1={w.start.x} y1={w.start.y} x2={w.end.x} y2={w.end.y}
              className="wall"
              strokeWidth={w.thickness_m || DEFAULT_WALL_M}
            />
          ))}
          {floorplan.openings.map((o, i) => (
            <line
              key={i}
              x1={o.start.x} y1={o.start.y} x2={o.end.x} y2={o.end.y}
              className={`opening opening--${o.kind} ${o.confidence < 0.6 ? "opening--unsure" : ""}`}
              strokeWidth={Math.max(0.12, (floorplan.walls[o.wall_index]?.thickness_m || DEFAULT_WALL_M) * 1.1)}
            >
              <title>{`${o.kind} · ${o.width_m.toFixed(2)} m · confidence ${o.confidence}`}</title>
            </line>
          ))}
        </g>
        {floorplan.rooms.map((room) => {
          const [cx, cy] = centroid(room.polygon);
          return (
            <text
              key={room.id}
              x={cx} y={-cy}
              fontSize={labelSize}
              className={`room-label ${hover === room.id ? "room-label--hover" : ""}`}
            >
              <tspan x={cx} dy="-0.2em">{room.label || room.id}</tspan>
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
        <span><i className="swatch swatch--unsure" /> unsure (low confidence)</span>
        {highlight.length > 0 && <span><i className="swatch swatch--route" /> route</span>}
      </div>
    </div>
  );
}
