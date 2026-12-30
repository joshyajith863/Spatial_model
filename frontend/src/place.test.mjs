// Dragging a picture in the 3D view: it is always on a free bit of wall, in full.
import { test } from "node:test";
import assert from "node:assert/strict";
import { hang, stand } from "../../app/static/place.js";

// A 4 x 4 room; the top wall is free only right of a wardrobe; a window on the left.
const free = [[3, 4, 4, 4, 0, null], [4, 4, 4, 0, 0, null], [4, 0, 0, 0, 0, null],
  [0, 0, 0, 1, 0, null], [0, 1, 0, 3, 0, 0.9], [0, 1, 0, 3, 2.1, null]];
const picture = { shape: "picture", width_m: 0.8, height_m: 0.6, depth_m: 0.04 };
const near = (a, b) => Math.abs(a - b) < 1e-6;
const at = (x, y, z = 1.2) => { const i = { x, y, z_m: z, rotation_deg: 0 }; hang([{ free }], i, picture); return i; };

test("on the nearest wall, facing the room, whole", () => {
  const i = at(2, 0.7);
  assert.ok(Math.abs(i.y - 0.03) < 1e-9 && near(i.x, 2) && Math.abs(i.rotation_deg) === 180, JSON.stringify(i));
  assert.ok(near(at(0.6, 0.05).x, 0.6) && near(at(0.2, 0.05).x, 0.4));   // not through the corner
});
test("never inside the wardrobe, a wall or over the window", () => {
  for (let x = -0.5; x <= 4.5; x += 0.1) for (let y = -0.5; y <= 4.5; y += 0.1) {
    const i = at(x, y);
    const walls = [i.y > 3.9 && i.x >= 3.399 && i.x <= 3.601, i.x > 3.9 && i.y >= 0.399 && i.y <= 3.601,
      i.y < 0.1 && i.x >= 0.399 && i.x <= 3.601, i.x < 0.1 && i.y >= 0.399 && i.y <= 0.601];
    assert.ok(walls.includes(true), `${x.toFixed(1)},${y.toFixed(1)} -> ${JSON.stringify(i)}`);
  }
});
test("above the window there is wall again", () => assert.ok(at(0.1, 2, 2.15).x < 0.1));
test("no wall is wide enough: the widest one", () => {
  const i = { x: 0.5, y: 0.5, z_m: 1.2, rotation_deg: 0 };
  hang([{ free: [[0, 0, 0, 1, 0, null], [0, 1, 1.5, 1, 0, null]] }], i, { ...picture, width_m: 3 });
  assert.equal(i.x, 0.75);
});
test("no walls at all: it stays", () => {
  const i = { x: 1, y: 2, z_m: 1, rotation_deg: 5 }; hang([], i, picture); assert.deepEqual(i, { x: 1, y: 2, z_m: 1, rotation_deg: 5 });
});

test("a wall that can be seen comes before a nearer one that cannot", () => {
  const thick = [{ free: [[0, 0, 0, 4, 0, null]] }, { free: [[-0.2, 4, -0.2, 0, 0, null]] }];   // the two sides of one wall
  const drag = (seen) => { const i = { x: -0.4, y: 2, z_m: 1.2, rotation_deg: 0 }; hang(thick, i, picture, seen); return i; };
  assert.ok(drag().x < -0.2);
  assert.ok(drag((spot) => spot.x > 0).x > 0);
  assert.ok(drag(() => false).x < -0.2);          // none can be seen: the nearest
  const rooms = Array.from({ length: 50 }, (_, k) => ({ free: [[k, 0, k, 4, 0, null]] }));
  let asked = 0; hang(rooms, { x: 0, y: 2, z_m: 1.2 }, picture, () => { asked++; return false; });
  assert.ok(asked <= 12, `${asked} looks`);         // each one is a ray through the whole house
});

const cupboard = { shape: "cabinet", width_m: 2, height_m: 2.1, depth_m: 0.6 };
const put = (faces, x, y) => { const i = { x, y, z_m: 0, rotation_deg: 45 }; stand(faces, i, cupboard, 0.4); return i; };
test("a cupboard near a wall stands flat against it, out of the corner", () => {
  const i = put([[4, 0, 0, 0, 0, null]], 0.5, 0.6);
  assert.ok(near(i.x, 1) && near(i.y, 0.31) && Math.abs(i.rotation_deg) === 180, JSON.stringify(i));
});
test("away from the walls it stays where it is put", () => assert.deepEqual(put([[4, 0, 0, 0, 0, null]], 2, 2), { x: 2, y: 2, z_m: 0, rotation_deg: 45 }));
test("dragged into the wall itself it comes back out", () => assert.ok(near(put([[4, 0, 0, 0, 0, null]], 2, -0.1).y, 0.31)));
test("a wall shorter than the cupboard does not shift it sideways", () => assert.ok(near(put([[1, 0, 0, 0, 0, null]], 0.8, 0.4).x, 0.8)));
test("not on the wall above a door", () => assert.equal(put([[4, 0, 0, 0, 2.1, null]], 2, 0.4).y, 0.4));
