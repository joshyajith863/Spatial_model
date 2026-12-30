// Where a picture hangs while it is dragged: always flat on a free bit of wall,
// so that it never ends up inside a wall, a built-in wardrobe or over a window.
// `rooms[].free` are the free wall faces [x0, y0, x1, y1, from, to (null: the
// ceiling)], with the room on the right hand. (layout._on_wall does the same.)
// `seen(spot)`: can the person see it there? Such walls come first, or the
// picture would vanish round the back of the wall it is dragged over.
const LOOKS = 12;   // each look is a ray through the house

export function hang(rooms, item, p, seen = null) {
  const spots = [];
  for (const room of rooms) for (const [x0, y0, x1, y1, z0, z1] of room.free || []) {
    if (item.z_m < z0 || (z1 !== null && item.z_m + p.height_m > z1)) continue;
    const length = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / length, uy = (y1 - y0) / length;
    const half = Math.min(p.width_m, length) / 2, back = p.depth_m / 2 + 0.01;
    const along = Math.min(Math.max((item.x - x0) * ux + (item.y - y0) * uy, half), length - half);
    const x = x0 + ux * along + uy * back, y = y0 + uy * along - ux * back;
    spots.push({ short: Math.max(p.width_m - length, 0), far: Math.hypot(x - item.x, y - item.y), x, y,
      nx: uy, ny: -ux, turn: Math.atan2(uy, ux) * 180 / Math.PI });
  }
  if (!spots.length) return;
  spots.sort((a, b) => a.short - b.short || a.far - b.far);
  const best = (seen && spots.filter((s) => s.short === spots[0].short).slice(0, LOOKS).find(seen)) || spots[0];
  item.x = best.x; item.y = best.y; item.rotation_deg = best.turn;
}

// A sofa, bed or cupboard near a wall goes flat against it, and out of the
// corner if the wall is long enough. Elsewhere it stays where it was put.
export function stand(faces, item, p, reach) {
  let best = null;
  for (const [x0, y0, x1, y1, z0] of faces) {
    if (z0 > 0) continue;
    const len = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / len, uy = (y1 - y0) / len, nx = uy, ny = -ux;
    let along = (item.x - x0) * ux + (item.y - y0) * uy;
    const off = (item.x - x0) * nx + (item.y - y0) * ny, half = p.width_m / 2;
    if (along < 0 || along > len || off < -0.2 || off > p.depth_m / 2 + reach || (best && Math.abs(off) >= best.off)) continue;
    if (len >= p.width_m) along = Math.min(Math.max(along, half), len - half);
    const back = p.depth_m / 2 + 0.01;
    best = { off: Math.abs(off), x: x0 + ux * along + nx * back, y: y0 + uy * along + ny * back, turn: Math.atan2(uy, ux) * 180 / Math.PI };
  }
  if (best) { item.x = best.x; item.y = best.y; item.rotation_deg = best.turn; }
}
