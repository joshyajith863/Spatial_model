// Daylight factor -> colour, the same scale as the 3D viewer's legend:
// ticks at 0, 1, 2, 3 and 5 %.
const TICKS = [0, 1, 2, 3, 5];
const STOPS = [[0, [29, 43, 100]], [0.125, [44, 90, 160]], [0.25, [42, 161, 152]],
               [0.5, [124, 198, 68]], [0.75, [242, 209, 60]], [1, [243, 146, 55]]];

export const LEGEND_GRADIENT = `linear-gradient(90deg, ${STOPS.map(
  ([t, c]) => `rgb(${c.join(",")}) ${t * 100}%`).join(", ")})`;

export function dfColor(df) {
  let t = 1;
  for (let i = 0; i + 1 < TICKS.length; i++) {
    if (df <= TICKS[i + 1]) { t = (i + (df - TICKS[i]) / (TICKS[i + 1] - TICKS[i])) / 4; break; }
  }
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i + 1 < STOPS.length; i++) {
    const [t0, a] = STOPS[i];
    const [t1, b] = STOPS[i + 1];
    if (t <= t1) {
      const k = (t - t0) / (t1 - t0);
      return `rgb(${a.map((v, j) => Math.round(v + (b[j] - v) * k)).join(",")})`;
    }
  }
  return `rgb(${STOPS[STOPS.length - 1][1].join(",")})`;
}

export const STATUS_CLASS = {
  "meets target": "ok", "slightly low": "mid", "too dark": "bad", "no window": "bad", "borrowed light": "mid",
  "no target": "na", good: "ok", fair: "mid", poor: "bad", "needs extract fan": "mid",
  "windows do not open": "bad", "no openable window": "bad",
};
