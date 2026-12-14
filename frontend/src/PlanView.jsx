import { useMemo, useState } from "react";

// Top-down drawing of a NormalizedFloorplan (metres, y-up) as SVG.
// Walls use their measured thickness, doors are green, windows blue, and the
// rooms on the last query's route are highlighted.

const DEFAULT_WALL_M = 0.15;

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
        <span><i className="swatch swatch--unsure" /> unsure (low confidence)</span>
        {highlight.length > 0 && <span><i className="swatch swatch--route" /> route</span>}
      </div>
    </div>
  );
}
