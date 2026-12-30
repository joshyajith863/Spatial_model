// Furnish the house: put products (photos or GLB files with real sizes) into
// the 3D model. Surfaces repeat a photo at its real size on floors, walls or
// the roof; furniture is a GLB, or a simple stand-in of the right size.
//
// Used by viewer.html. `ctx` is how it reaches the viewer:
//   scene parts: THREE, scene, camera, canvas, host (element around the canvas)
//   levels:      level(), levels(), blueprint(level), origin(level), floorTop(level), wallTop(level)
//   the roof:    roofMeshes(), planarUVs(mesh, metres), restoreRoof()
//   cupboards:   takeCupboards(level): out of the model, they are drawn here
//   buttons:     roof (cycles pitched, flat, off), resetView()
//   state:       highQuality(), presenting(), shown(object), sees(from, to): no wall between
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { hang, stand } from '/static/place.js';

const API = '/api/design';
const SHAPES = ['table', 'chair', 'sofa', 'bed', 'cabinet', 'rug', 'picture', 'lamp', 'plant', 'box'];
const SNAPS = new Set(['sofa', 'bed', 'cabinet', 'picture', 'box']);   // these stand against walls
const SNAP_REACH = 0.4;
const SKY = 0.6;   // how much of the sky a surface picks up, as on the viewer's own walls and floors

const CSS = `
#btnFurnish { position: fixed; top: 12px; right: 12px; z-index: 11; padding: 9px 14px; border-radius: 8px;
  border: 1px solid #4fd1c5; background: #1f4f4a; color: #e7e7e7; cursor: pointer; font: inherit; }
#furnish { position: fixed; top: 56px; right: 12px; bottom: 12px; width: 300px; z-index: 11; overflow: auto;
  background: rgba(20,22,26,.94); border: 1px solid #2a2e36; border-radius: 8px; padding: 12px; box-sizing: border-box; }
#furnish[hidden] { display: none; }
#furnish h2 { font-size: 13px; margin: 14px 0 6px; color: #cfe9e5; } #furnish h2:first-child { margin-top: 0; }
#furnish button, #furnish input, #furnish select { padding: 6px 8px; border-radius: 6px; border: 1px solid #3a3f4a;
  background: #23262d; color: #e7e7e7; font: inherit; font-size: 13px; box-sizing: border-box; }
#furnish button { cursor: pointer; } #furnish button:hover { background: #2c3038; }
#furnish button.go { background: #1f4f4a; border-color: #4fd1c5; } #furnish button:disabled { opacity: .45; cursor: default; }
#furnish .line { display: flex; gap: 6px; margin-top: 6px; align-items: center; } #furnish .line > * { flex: 1; min-width: 0; }
#furnish .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
#furnish .card { padding: 4px; text-align: left; font-size: 11px; line-height: 1.25; overflow: hidden; }
#furnish .card.on { border-color: #4fd1c5; background: #1f4f4a; }
#furnish .card span { display: block; height: 28px; overflow: hidden; margin-top: 3px; }
#furnish .pic { height: 54px; border-radius: 4px; background-size: cover; background-position: center; display: flex;
  align-items: center; justify-content: center; color: rgba(255,255,255,.85); text-shadow: 0 1px 2px #000; font-size: 11px; }
#furnish label { font-size: 11px; color: #9aa0aa; } #furnish label input, #furnish label select { width: 100%; margin-top: 2px; }
#furnish .note { font-size: 12px; color: #9aa0aa; margin-top: 6px; } #furnish .bad { color: #e0b341; }
#furnish .row2 { display: flex; justify-content: space-between; gap: 6px; font-size: 12px; margin-top: 4px; align-items: center; }
#furnish .row2 button { padding: 2px 8px; }
/* Two panels leave no room to see the house in a small window. */
@media (max-width: 1250px) { body.furnishing #hud, body.furnishing #help { display: none; } }
#furnishSaid { font-size: 12px; margin-top: 8px; color: #cfe9e5; } #furnishSaid.bad { color: #ff8f8f; }`;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}
const cm = (m) => Math.round(m * 1000) / 10;
const newId = () => 'i' + Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) => b.toString(16).padStart(2, '0')).join('');

async function call(path, options = {}) {
  const reply = await fetch(API + path, options);
  if (reply.ok) return reply.json();
  let detail = `Error ${reply.status}`;
  try { const d = (await reply.json()).detail; detail = typeof d === 'string' ? d : d?.[0]?.msg || detail; } catch {}
  throw new Error(detail);
}
const json = (method, body) => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export function createFurnisher(ctx) {
  const { THREE } = ctx;
  const gltf = new GLTFLoader();
  const images = new THREE.TextureLoader();
  const plans = new Map();      // level -> { design, notes, rooms, group }
  let library = [];
  let chosen = null;            // product id picked in the library
  let selected = null;          // { level, id } of a placed item
  let room = '';                // room id, '' = the whole floor
  let open = !!ctx.embed;       // in the chat app pieces can always be picked and dragged
  let generation = 0;           // a reload makes older answers stale
  let saving = Promise.resolve();
  const undo = [];
  const fitted = new Map();     // the plan's own cupboards: product id -> its size and look
  const isFitted = (item) => fitted.has(item.product);
  const product = (id) => library.find((p) => p.id === id) || fitted.get(id);
  const fileUrl = (p) => `${API}/products/${p.id}/file`;

  // --- making things ----------------------------------------------------------
  const textures = new Map();
  function photo(p) {
    if (!textures.has(p.id)) {
      const t = images.load(fileUrl(p));
      t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = 8;
      textures.set(p.id, t);
    }
    return textures.get(p.id);
  }
  function tiled(p) {   // geometry UVs are in metres
    const t = photo(p).clone();
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(1 / p.width_m, 1 / p.height_m);
    const m = new THREE.MeshStandardMaterial({ map: t, roughness: 0.75, side: THREE.DoubleSide, envMapIntensity: SKY });
    if (!photo(p).image) photoReady(p).then(() => { t.needsUpdate = true; });
    return m;
  }
  function photoReady(p) {
    const t = photo(p);
    return new Promise((done) => {
      const wait = () => (t.image ? done() : setTimeout(wait, 60));
      wait();
    });
  }

  // Stand-ins: origin on the floor in the middle, front towards +z.
  function standIn(p) {
    const g = new THREE.Group();
    const w = p.width_m, d = p.depth_m, h = p.height_m;
    const base = new THREE.Color(p.color);
    const paint = (colour, roughness = 0.8, extra = {}) => new THREE.MeshStandardMaterial({ color: colour, roughness, ...extra });
    const main = paint(base), dark = paint(base.clone().multiplyScalar(0.6)), light = paint(base.clone().offsetHSL(0, 0, 0.09));
    const box = (bw, bh, bd, x, y, z, m = main, r = 0) => {
      const geo = r ? new RoundedBoxGeometry(bw, bh, bd, 3, Math.min(r, bw / 2.1, bh / 2.1, bd / 2.1)) : new THREE.BoxGeometry(bw, bh, bd);
      const mesh = new THREE.Mesh(geo, m); mesh.position.set(x, y + bh / 2, z); g.add(mesh); return mesh;
    };
    const rod = (r0, r1, len, x, y, z, m = dark) => {
      const mesh = new THREE.Mesh(new THREE.CylinderGeometry(r1, r0, len, 20), m); mesh.position.set(x, y + len / 2, z); g.add(mesh); return mesh;
    };
    const legs = (height, inset, t) => {
      for (const sx of [-1, 1]) for (const sz of [-1, 1]) box(t, height, t, sx * (w / 2 - inset - t / 2), 0, sz * (d / 2 - inset - t / 2), dark);
    };
    const pictured = p.file === 'image' ? new THREE.MeshStandardMaterial({ map: photo(p), roughness: 0.7 }) : null;
    const face = (fw, fh, x, y, z, flat = false) => {   // the photo itself
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(fw, fh), pictured || light);
      mesh.position.set(x, y, z); if (flat) mesh.rotation.x = -Math.PI / 2; g.add(mesh);
    };
    if (p.shape === 'table') {
      const top = Math.min(0.04, h / 4); box(w, top, d, 0, h - top, 0, main, 0.01); legs(h - top, 0.04, Math.min(0.06, w / 6));
    } else if (p.shape === 'chair') {
      const seat = Math.min(0.45, h * 0.55), t = 0.045;
      box(w, t, d, 0, seat - t, 0, main, 0.02); legs(seat - t, 0.02, 0.035);
      if (h > seat + 0.1) box(w, h - seat - 0.02, 0.035, 0, seat + 0.02, -d / 2 + 0.02, main, 0.015);
    } else if (p.shape === 'sofa') {
      const arm = Math.min(0.18, w / 7), seat = h * 0.48, back = Math.min(0.24, d / 3), n = Math.max(1, Math.round((w - 2 * arm) / 0.75));
      box(w, seat * 0.62, d, 0, 0.06, 0, main, 0.04); box(w, h - 0.06, back, 0, 0.06, -d / 2 + back / 2, main, 0.07);
      for (const s of [-1, 1]) box(arm, h * 0.68, d, s * (w - arm) / 2, 0.06, 0, main, 0.06);
      const cw = (w - 2 * arm) / n;
      for (let i = 0; i < n; i++) {
        const x = -w / 2 + arm + cw * (i + 0.5);
        box(cw - 0.015, seat * 0.42, d - back, x, seat * 0.62 + 0.04, back / 2, light, 0.05);
        box(cw - 0.03, h * 0.42, 0.14, x, seat + 0.02, -d / 2 + back + 0.05, light, 0.06).rotation.x = -0.12;
      }
      legs(0.07, 0.05, 0.05);
    } else if (p.shape === 'bed') {
      const frame = Math.min(0.3, h * 0.35), white = paint(0xf3f0ea, 0.95);
      box(w, frame, d, 0, 0.05, 0, dark, 0.02); box(w, h, 0.07, 0, 0, -d / 2 + 0.035, dark, 0.02);
      box(w - 0.06, 0.2, d - 0.12, 0, frame, 0.02, white, 0.06);
      box(w - 0.02, 0.09, d * 0.62, 0, frame + 0.14, d * 0.17, main, 0.04);
      const n = w > 1.25 ? 2 : 1, pw = Math.min(0.65, (w - 0.2) / n);
      for (let i = 0; i < n; i++) box(pw, 0.13, 0.42, (i - (n - 1) / 2) * (pw + 0.06), frame + 0.17, -d / 2 + 0.36, white, 0.06);
    } else if (p.shape === 'cabinet') {
      box(w, h, d, 0, 0, 0, main);
      if (pictured) face(w, h, 0, h / 2, d / 2 + 0.002);
      else {
        const n = Math.max(1, Math.round(w / 0.5)), dw = w / n;
        for (let i = 0; i < n; i++) {
          box(dw - 0.008, h - 0.09, 0.018, -w / 2 + dw * (i + 0.5), 0.07, d / 2 + 0.009, light);
          rod(0.006, 0.006, Math.min(0.2, h / 4), -w / 2 + dw * (i + (i % 2 ? 0.1 : 0.9)), h * 0.48, d / 2 + 0.035, paint(0x9a9a9a, 0.35, { metalness: 0.8 }));
        }
      }
    } else if (p.shape === 'rug') {
      box(w, h, d, 0, 0.004, 0, main); if (pictured) face(w, d, 0, h + 0.006, 0, true);
      else box(w - 0.24, 0.002, d - 0.24, 0, h + 0.004, 0, light);
    } else if (p.shape === 'picture') {
      box(w, h, d, 0, 0, 0, dark); face(w - (pictured ? 0 : 0.06), h - (pictured ? 0 : 0.06), 0, h / 2, d / 2 + 0.002);
    } else if (p.shape === 'lamp') {
      const r = Math.min(w, d) / 2, shade = Math.min(0.3, h * 0.3), metal = paint(0x3a3a3a, 0.4, { metalness: 0.7 });
      rod(r * 0.7, r * 0.7, 0.025, 0, 0, 0, metal); rod(0.012, 0.012, h - shade * 0.6, 0, 0, 0, metal);
      rod(r, r * 0.72, shade, 0, h - shade, 0, paint(base, 0.9, { emissive: base, emissiveIntensity: 0.55 }));
    } else if (p.shape === 'plant') {
      const r = Math.min(w, d) / 2, pot = Math.min(0.35, h * 0.32);
      rod(r * 0.42, r * 0.55, pot, 0, 0, 0, paint(0xb5704f, 0.9));
      const leaf = new THREE.SphereGeometry(1, 10, 6);
      for (let i = 0; i < 16; i++) {
        const turn = i * 2.4, up = 0.25 + 0.7 * ((i * 7) % 16) / 16, reach = r * (0.75 - 0.4 * up), len = (h - pot) * 0.24;
        const m = new THREE.Mesh(leaf, i % 3 ? main : light);
        m.scale.set(r * 0.24, len, r * 0.09);
        m.position.set(Math.cos(turn) * reach, pot + (h - pot) * up * 0.8, Math.sin(turn) * reach);
        m.rotation.set(Math.sin(turn) * 0.7, -turn, -Math.cos(turn) * 0.7); g.add(m);
      }
      rod(0.015, 0.01, (h - pot) * 0.75, 0, pot, 0, dark);
    } else {
      box(w, h, d, 0, 0, 0, main, 0.01); if (pictured) face(w, h, 0, h / 2, d / 2 + 0.002);
    }
    return g;
  }

  const models = new Map();
  function modelOf(p) {   // the product's own GLB, scaled to its real size
    if (!models.has(p.id)) models.set(p.id, gltf.loadAsync(fileUrl(p)).then((g) => g.scene));
    return models.get(p.id).then((source) => {
      const inner = source.clone(true), outer = new THREE.Group();
      inner.updateMatrixWorld(true);
      const b = new THREE.Box3().setFromObject(inner), size = b.getSize(new THREE.Vector3()), mid = b.getCenter(new THREE.Vector3());
      const wrap = new THREE.Group(); wrap.add(inner);
      inner.position.sub(new THREE.Vector3(mid.x, b.min.y, mid.z));
      wrap.scale.set(p.width_m / (size.x || 1), p.height_m / (size.y || 1), p.depth_m / (size.z || 1));
      outer.add(wrap);
      return outer;
    });
  }

  // --- drawing a floor's design -------------------------------------------------
  function poseItem(level, item, group) {
    const lift = plans.get(level).lift;
    group.position.set(item.x, lift + item.z_m, -item.y);
    group.rotation.y = THREE.MathUtils.degToRad(item.rotation_deg);
  }
  function shade(object) {
    const hq = ctx.highQuality();
    object.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = hq; o.receiveShadow = hq;
      for (const m of [o.material].flat()) if (!m.metalness) m.envMapIntensity = SKY;
    });
  }
  function dispose(group) {   // library models share their geometry, so keep those
    group.traverse((o) => { if (o.isMesh && !o.userData.shared) o.geometry.dispose(); });
    group.removeFromParent();
  }
  function drawSurfaces(level) {
    const plan = plans.get(level);
    if (plan.surfaces) dispose(plan.surfaces);
    const group = plan.surfaces = new THREE.Group();
    plan.group.add(group);
    const top = ctx.wallTop(level) - ctx.origin(level).getWorldPosition(new THREE.Vector3()).y;
    for (const target of ['floor', 'wall']) for (const r of plan.rooms) {
      const own = plan.design.surfaces.filter((s) => s.target === target);
      const s = own.find((x) => x.room === r.id) || own.find((x) => !x.room);
      const p = s && product(s.product);
      if (!p) continue;
      const pos = [], uv = [];
      if (target === 'floor') {
        const outline = r.floor.map(([x, y]) => new THREE.Vector2(x, y));
        for (const tri of THREE.ShapeUtils.triangulateShape(outline, [])) for (const i of tri) {
          const v = outline[i]; pos.push(v.x, plan.lift + 0.005, -v.y); uv.push(v.x, v.y);
        }
      } else {
        let along = 0, last = null;
        for (const [x0, y0, x1, y1, z0, z1] of r.walls) {
          const len = Math.hypot(x1 - x0, y1 - y0), head = z1 === null ? top : Math.min(z1, top);
          if (last && Math.hypot(last.x0 - x0, last.y0 - y0) > 1e-3) along = Math.hypot(last.x1 - x0, last.y1 - y0) < 0.05 ? along + last.len : 0;
          last = { x0, y0, x1, y1, len };
          const ox = (y1 - y0) / len * 0.006, oy = -(x1 - x0) / len * 0.006;   // just off the wall, into the room
          const a = [x0 + ox, -(y0 + oy)], b = [x1 + ox, -(y1 + oy)];
          const quad = [[a, z0, 0], [b, z0, len], [b, head, len], [a, z0, 0], [b, head, len], [a, head, 0]];
          if (head - z0 > 0.01) for (const [c, z, u] of quad) { pos.push(c[0], plan.floorOffset + z, c[1]); uv.push(along + u, z); }
        }
      }
      if (!pos.length) continue;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
      geo.computeVertexNormals();
      const mesh = new THREE.Mesh(geo, tiled(p));
      mesh.receiveShadow = ctx.highQuality();
      group.add(mesh);
    }
  }
  function drawItems(level) {
    const plan = plans.get(level);
    for (const g of plan.items.values()) dispose(g);
    plan.items.clear();
    for (const item of plan.design.items) {
      const p = product(item.product);
      if (!p) continue;
      const group = new THREE.Group();
      group.userData.item = { level, id: item.id };
      plan.items.set(item.id, group);
      plan.group.add(group);
      poseItem(level, item, group);
      const fill = (object, shared) => {
        if (shared) object.traverse((o) => { o.userData.shared = true; });
        shade(object); group.add(object);
      };
      if (p.file === 'model') modelOf(p).then((o) => { if (plan.items.get(item.id) === group) fill(o, true); mark(); })
        .catch(() => { if (plan.items.get(item.id) === group) fill(standIn(p), false); mark(); });
      else fill(standIn(p), false);
    }
    mark();
  }
  const roofMaterials = new Map();
  function drawRoof() {   // the viewer calls this after it dresses the model
    const s = [...plans.values()].flatMap((x) => x.design.surfaces).filter((x) => x.target === 'roof').pop();
    const p = s && product(s.product);
    if (!p) return false;
    const key = `${p.id}/${p.width_m}/${p.height_m}`;
    if (!roofMaterials.has(key)) roofMaterials.set(key, tiled(p));
    for (const mesh of ctx.roofMeshes()) {
      if (!mesh.userData.metric) mesh.userData.metric = ctx.planarUVs(mesh, 1);
      mesh.geometry = mesh.userData.metric;
      mesh.material = roofMaterials.get(key);
    }
    return true;
  }
  function redraw(level) { drawSurfaces(level); drawItems(level); ctx.restoreRoof(); }

  // Outlines: teal = picked, amber = does not fit where it stands.
  const outlines = new THREE.Group();
  ctx.scene.add(outlines);
  function mark() {
    for (const o of [...outlines.children]) { o.geometry.dispose(); o.material.dispose(); o.removeFromParent(); }
    if (!open || ctx.presenting()) return;
    for (const [level, plan] of plans) for (const [id, group] of plan.items) {
      const on = selected && selected.level === level && selected.id === id, item = plan.design.items.find((i) => i.id === id);
      if ((!on && !plan.notes[id]) || !item || !ctx.shown(group)) continue;
      const p = product(item.product);
      const edge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(p.width_m + 0.04, p.height_m + 0.04, p.depth_m + 0.04)),
        new THREE.LineBasicMaterial({ color: plan.notes[id] ? 0xffb02e : 0x4fd1c5, depthTest: false }));
      group.updateWorldMatrix(true, false);
      group.getWorldPosition(edge.position); edge.position.y += p.height_m / 2;
      group.getWorldQuaternion(edge.quaternion);
      outlines.add(edge);
    }
  }

  // --- changing the design ------------------------------------------------------
  const here = () => plans.get(ctx.level());
  function save(level) {
    const plan = plans.get(level), body = JSON.stringify(plan.design), turn = plan.turn = (plan.turn || 0) + 1;
    saving = saving.then(async () => {
      try {
        const view = await call(`/blueprint/${ctx.blueprint(level)}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body });
        for (const p of view.products) if (p.id.startsWith('fitted-')) fitted.set(p.id, p);
        if (view.rooms.length) plan.rooms = view.rooms;      // a cupboard moved: other walls are free
        if (plan.turn === turn) { plan.notes = view.notes; mark(); render(); }
        if (ctx.embed) ctx.tellApp({ type: 'spatial-copilot:design', level, notes: view.notes });
      } catch (e) { say(`Not saved: ${e.message}`, true); }
    });
    return saving;
  }
  function change(level, edit) {
    const plan = plans.get(level);
    undo.push({ level, design: structuredClone(plan.design) });
    if (undo.length > 60) undo.shift();
    edit(plan.design);
    redraw(level); render();
    return save(level);
  }
  function undoLast() {
    const last = undo.pop();
    if (!last || !plans.has(last.level)) return;
    plans.get(last.level).design = last.design;
    if (selected && !last.design.items.some((i) => i.id === selected.id)) selected = null;
    redraw(last.level); render(); save(last.level);
  }
  function applySurface(target) {
    const level = ctx.level(), id = chosen, where = target === 'roof' ? null : room || null;
    // One roof for the whole building, whichever floor it was chosen on.
    if (target === 'roof') for (const [l, plan] of plans) if (l !== level && plan.design.surfaces.some((s) => s.target === 'roof')) {
      plan.design.surfaces = plan.design.surfaces.filter((s) => s.target !== 'roof'); save(l);
    }
    change(level, (d) => {
      d.surfaces = d.surfaces.filter((s) => s.target !== target || (where !== null && s.room !== where));
      d.surfaces.push({ target, room: where, product: id });
    });
    if (target === 'roof') say('On the roof. Use the "Roof" button at the bottom to see it.');
  }
  async function addItem() {
    const level = ctx.level(), plan = here(), target = room || biggest(plan)?.id;
    if (!target) return say('This plan has no rooms to put it in.', true);
    try {
      await saving;
      const spot = await call(`/blueprint/${ctx.blueprint(level)}/place`, json('POST', { product: chosen, room: target }));
      const item = { ...spot, id: newId() };
      selected = { level, id: item.id };
      await change(level, (d) => d.items.push(item));
      say('Added. Drag it to move it; R turns it, Delete removes it.');
    } catch (e) { say(e.message, true); }
  }
  const biggest = (plan) => plan && [...plan.rooms].sort((a, b) => area(b.floor) - area(a.floor))[0];
  const area = (pts) => Math.abs(pts.reduce((s, [x, y], i) => { const [u, v] = pts[(i + 1) % pts.length]; return s + x * v - u * y; }, 0)) / 2;
  const current = () => selected && plans.get(selected.level)?.design.items.find((i) => i.id === selected.id);
  function editSelected(edit) {
    const { level, id } = selected;
    change(level, (d) => edit(d.items.find((i) => i.id === id), d));
  }
  const turn = (deg) => product(current()?.product)?.shape !== 'picture' && editSelected((i) => { i.rotation_deg = (i.rotation_deg + deg) % 360; });
  const remove = () => { const { id } = selected; editSelected((_, d) => { d.items = d.items.filter((i) => i.id !== id); }); selected = null; mark(); render(); };

  // Push a sofa, bed or cabinet flat against a wall face that is near. A picture is always on one.
  function snap(plan, item, p) {
    if (p.shape === 'picture') {
      const origin = ctx.origin(selected.level), eye = ctx.camera.getWorldPosition(new THREE.Vector3());
      return hang(plan.rooms, item, p, (s) => {     // its middle, just in front of the wall
        const at = origin.localToWorld(new THREE.Vector3(s.x + s.nx * 0.05, plan.lift + item.z_m + p.height_m / 2, -(s.y + s.ny * 0.05)));
        return (eye.x - at.x) * s.nx - (eye.z - at.z) * s.ny > 0 && ctx.sees(eye, at);
      });
    }
    // One of the plan's own cupboards is not in its own way.
    stand(plan.rooms.flatMap((r) => (isFitted(item) && r.bare.length ? r.bare : r.free)), item, p, SNAP_REACH);
  }

  // --- dragging on the screen -----------------------------------------------------
  const ray = new THREE.Raycaster(), pointer = new THREE.Vector2(), plane = new THREE.Plane(), point = new THREE.Vector3();
  let drag = null;
  function aim(e) {
    const r = ctx.canvas.getBoundingClientRect();
    pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(pointer, ctx.camera);
  }
  function onPlan(level) {
    const o = ctx.origin(level).getWorldPosition(new THREE.Vector3());
    return ray.ray.intersectPlane(plane, point) ? { x: point.x - o.x, y: -(point.z - o.z) } : null;
  }
  ctx.host.addEventListener('pointerdown', (e) => {
    if (!open || ctx.presenting() || e.button !== 0 || e.target !== ctx.canvas) return;
    aim(e);
    const groups = [...plans.values()].flatMap((p) => [...p.items.values()]).filter(ctx.shown);
    const hit = ray.intersectObjects(groups, true)[0];
    let o = hit?.object;
    while (o && !o.userData.item) o = o.parent;
    if (!o) { if (selected) { selected = null; mark(); render(); } return; }
    e.stopPropagation(); e.preventDefault();          // no orbiting, no door
    document.activeElement?.blur?.();
    selected = { ...o.userData.item };
    const item = current();
    plane.set(new THREE.Vector3(0, 1, 0), -hit.point.y);
    const at = onPlan(selected.level);
    drag = { group: o, item, before: structuredClone(plans.get(selected.level).design), dx: item.x - at.x, dy: item.y - at.y, moved: false };
    mark(); render();
  }, true);
  addEventListener('pointermove', (e) => {
    if (!drag) return;
    e.stopPropagation(); aim(e);
    const at = onPlan(selected.level);
    if (!at) return;
    const { item } = drag, plan = plans.get(selected.level), p = product(item.product);
    const x = at.x + drag.dx, y = at.y + drag.dy;
    if (!drag.moved && Math.hypot(x - item.x, y - item.y) < 0.03) return;
    drag.moved = true;
    item.x = Math.round(x * 1000) / 1000; item.y = Math.round(y * 1000) / 1000;
    if (SNAPS.has(p.shape) && !e.altKey) snap(plan, item, p);
    poseItem(selected.level, item, drag.group); mark();
  }, true);
  const drop = (e) => {
    if (!drag) return;
    e.stopPropagation();
    const { moved, before } = drag; drag = null;
    if (moved) { undo.push({ level: selected.level, design: before }); render(); save(selected.level); }
  };
  addEventListener('pointerup', drop, true);
  addEventListener('pointercancel', drop, true);
  addEventListener('keydown', (e) => {
    if (!open || !current() || /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement?.tagName || '')) return;
    if (e.key === 'r' || e.key === 'R') turn(e.shiftKey ? -15 : 15);
    else if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); remove(); }
  });

  // --- the panel --------------------------------------------------------------------
  document.head.append(el('style', { textContent: CSS }));
  const button = el('button', { id: 'btnFurnish', textContent: 'Furnish', hidden: true, title: 'Put real products into the house' });
  const panel = el('div', { id: 'furnish', hidden: true });
  const said = el('div', { id: 'furnishSaid' });
  document.body.append(button, panel);
  button.onclick = () => show(!open);
  function show(on) { open = on || !!ctx.embed; panel.hidden = !on; document.body.classList.toggle('furnishing', on); button.textContent = on ? 'Close' : 'Furnish'; render(); mark(); }
  function say(text, bad = false) { if (ctx.embed && bad) ctx.tellApp({ type: 'spatial-copilot:say', text });
    said.textContent = text; said.className = bad ? 'bad' : ''; }

  async function adding(work) {
    say('Reading it…');
    try {
      const p = await work();
      library = await call('/products');
      chosen = p.id;
      const guess = p.size_source === 'typical' ? ' Its real size is not known: check the size below.'
        : p.size_source === 'page' ? ' Size read from the page: check it below.'
        : p.size_source === 'model' ? ' Size read from the 3D file: check it below.' : '';
      say(`Added "${p.name}".${guess}`);
    } catch (e) { say(e.message, true); }
    render();
  }
  async function patch(id, body) {
    try {
      const p = await call(`/products/${id}`, json('PATCH', body));
      library = library.map((x) => (x.id === id ? p : x));
      for (const level of plans.keys()) if ([...plans.get(level).design.items, ...plans.get(level).design.surfaces].some((x) => x.product === id)) { redraw(level); save(level); }
    } catch (e) { say(e.message, true); }
    render();
  }

  const link = el('input', { placeholder: 'Paste a product link', type: 'url' });
  const file = el('input', { type: 'file', accept: 'image/jpeg,image/png,image/webp,.glb', hidden: true });
  const load = el('input', { type: 'file', accept: '.json,application/json', hidden: true });
  const addLink = () => { const url = link.value.trim(); if (!url) return; adding(() => call('/products/from-link', json('POST', { url }))).then(() => { link.value = ''; }); };
  link.addEventListener('keydown', (e) => { if (e.key === 'Enter') addLink(); });
  file.onchange = () => {
    const f = file.files[0]; file.value = '';
    if (!f) return;
    const form = new FormData(); form.append('file', f);
    adding(() => call('/products', { method: 'POST', body: form }));
  };
  load.onchange = () => { const f = load.files[0]; load.value = ''; if (f) loadFile(f); };
  async function loadFile(f) {
    try {
      let saved = null;
      try { saved = JSON.parse(await f.text()); } catch { /* not our file: said below */ }
      if (!Array.isArray(saved?.floors)) throw new Error('That is not a saved design.');
      let lost = 0;
      for (const [level, plan] of plans) {
        const d = saved.floors[level];
        if (!d) continue;
        const keep = (list) => (list || []).filter((x) => product(x.product) || (lost++, false));
        await change(level, (design) => { design.surfaces = keep(d.surfaces);
          // The cupboards are this plan's: only their places come from the file.
          const own = design.items.filter(isFitted).map((i) => (d.items || []).find((x) => x.id === i.id && x.product === i.product) || i);
          design.items = [...own, ...keep((d.items || []).filter((x) => !String(x.product).startsWith('fitted-')))]; });
      }
      const done = lost ? `Loaded; ${lost} product(s) are no longer in the library.` : 'Design loaded.';
      say(done, lost > 0 && !ctx.embed);
      return done;
    } catch (e) { say(e.message, !ctx.embed); return e.message; }
  }
  function download() {
    const floors = [...plans.keys()].sort((a, b) => a - b).map((l) => plans.get(l).design);
    const a = el('a', { download: 'house-design.json', href: URL.createObjectURL(new Blob([JSON.stringify({ floors }, null, 1)], { type: 'application/json' })) });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  const btn = (text, onclick, props = {}) => el('button', { type: 'button', textContent: text, onclick, ...props });
  const roomName = (r) => r.label || r.id.replace(/^room_(\d+)$/, (_, n) => `Room ${Number(n) + 1}`);
  function sizeEditor(p) {
    const size = (label, key) => {
      const input = el('input', { type: 'number', min: 0.5, step: 0.1, value: cm(p[key]) });
      input.onchange = () => { const v = Number(input.value) / 100; if (v > 0) patch(p.id, { [key]: v }); };
      return el('label', {}, label, input);
    };
    const pick = (label, key, options) => {
      const s = el('select', {}, ...options.map((o) => el('option', { value: o, textContent: o, selected: p[key] === o })));
      s.onchange = () => patch(p.id, { [key]: s.value });
      return el('label', {}, label, s);
    };
    const surface = p.kind === 'surface';
    return el('div', {},
      el('div', { className: 'line' }, p.file === 'image' ? pick('Kind', 'kind', ['surface', 'furniture']) : null, surface ? null : pick('Type', 'shape', SHAPES)),
      el('div', { className: 'line' }, size(surface ? 'Photo covers, cm wide' : 'Width cm', 'width_m'), surface ? null : size('Depth cm', 'depth_m'), size(surface ? 'cm high' : 'Height cm', 'height_m')));
  }
  let told = '';
  function tellPicked() {   // the app shows what is picked, so "turn it" is clear
    const item = current(), p = item && product(item.product);
    const now = item ? `${item.id}/${selected.level}/${p?.name}` : '';
    if (now === told) return;
    told = now;
    ctx.tellApp({ type: 'spatial-copilot:picked', item: item ? { id: item.id, level: selected.level, name: p?.name } : null });
  }
  function render() {
    const scroll = panel.scrollTop, plan = here();
    if (ctx.embed) return tellPicked();
    if (!open || !plan) { panel.replaceChildren(plan ? '' : 'Loading…'); return; }
    if (room && !plan.rooms.some((r) => r.id === room)) room = '';
    const p = product(chosen), rows = [];
    rows.push(el('h2', { textContent: 'Add a product' }),
      el('div', { className: 'line' }, link, btn('Add', addLink, { style: 'flex:0 0 auto' })),
      el('div', { className: 'line' }, btn('Upload a photo or 3D file (.glb)', () => file.click())), said);
    rows.push(el('h2', { textContent: 'Products' }), el('div', { className: 'grid' }, ...library.map((x) => {
      const pic = el('div', { className: 'pic' });
      pic.style.backgroundColor = x.color;
      if (x.file === 'image') pic.style.backgroundImage = `url("${fileUrl(x)}")`; else pic.textContent = x.file === 'model' ? '3D' : x.shape;
      const card = btn('', () => { chosen = chosen === x.id ? null : x.id; render(); }, { className: `card${x.id === chosen ? ' on' : ''}`, title: `${x.name}${x.price ? ` · ${x.price}` : ''}` });
      card.append(pic, el('span', { textContent: x.name }));
      return card;
    })));
    if (p) {
      const where = el('select', {}, el('option', { value: '', textContent: p.kind === 'surface' ? 'Whole floor' : 'Biggest room' }),
        ...plan.rooms.map((r) => el('option', { value: r.id, textContent: roomName(r), selected: r.id === room })));
      where.onchange = () => { room = where.value; };
      rows.push(el('h2', { textContent: p.name }));
      if (p.price || p.source_url) rows.push(el('div', { className: 'note' }, p.price || '', p.source_url && /^https?:/.test(p.source_url) ? el('a', { href: p.source_url, target: '_blank', rel: 'noopener noreferrer', textContent: ' shop page', style: 'color:#4fd1c5' }) : null));
      if (!p.builtin) rows.push(sizeEditor(p));
      rows.push(el('div', { className: 'line' }, where));
      rows.push(p.kind === 'surface'
        ? el('div', { className: 'line' }, btn('Floor', () => applySurface('floor'), { className: 'go' }), btn('Walls', () => applySurface('wall'), { className: 'go' }), btn('Roof', () => applySurface('roof'), { className: 'go' }))
        : el('div', { className: 'line' }, btn('Place in the room', addItem, { className: 'go' })));
      if (p.kind === 'furniture' && p.file === 'image') rows.push(el('div', { className: 'note', textContent: 'Only a photo: shown as a simple shape of the right size and colour. A .glb file shows the real thing.' }));
      if (!p.builtin) rows.push(el('div', { className: 'line' }, btn('Remove from my products', async () => {
        try { await call(`/products/${p.id}`, { method: 'DELETE' }); } catch (e) { return say(e.message, true); }
        library = library.filter((x) => x.id !== p.id); chosen = null; selected = null;
        for (const [level, x] of plans) {
          x.design.items = x.design.items.filter((i) => i.product !== p.id); x.design.surfaces = x.design.surfaces.filter((s) => s.product !== p.id);
          redraw(level); save(level);
        }
        undo.length = 0; render();
      })));
    }
    const item = current(), it = item && product(item.product);
    if (it) {
      rows.push(el('h2', { textContent: `Picked: ${it.name}` }), el('div', { className: 'line' }, btn('⟲ 90°', () => turn(90)), btn('⟳ 90°', () => turn(-90)),
        btn('Copy', () => { const id = newId(); editSelected((i, d) => d.items.push({ ...i, id, x: i.x + 0.3, y: i.y - 0.3 })); selected = { ...selected, id }; mark(); render(); }), btn('Remove', remove)));
      if (it.shape === 'picture') {
        const height = el('input', { type: 'number', value: cm(item.z_m), min: 0, step: 5 });
        height.onchange = () => editSelected((i) => { i.z_m = Math.max(0, Number(height.value) / 100); });
        rows.push(el('div', { className: 'line' }, el('label', {}, 'Bottom edge above the floor, cm', height)));
      }
    }
    const { design, notes } = plan;
    rows.push(el('h2', { textContent: 'In this floor' }));
    if (!design.items.length && !design.surfaces.length) rows.push(el('div', { className: 'note', textContent: 'Nothing yet. Pick a product above.' }));
    design.surfaces.forEach((s, n) => rows.push(el('div', { className: 'row2' },
      el('span', { textContent: `${product(s.product)?.name || '?'} — ${s.target}${s.target === 'roof' ? '' : `, ${s.room ? roomName(plan.rooms.find((r) => r.id === s.room) || { id: s.room }) : 'whole floor'}`}` }),
      btn('✕', () => change(ctx.level(), (d) => d.surfaces.splice(n, 1))))));
    design.items.forEach((i) => rows.push(el('div', { className: 'row2' },
      el('span', {}, product(i.product)?.name || '?', notes[i.id] ? el('span', { className: 'bad', textContent: ` ${notes[i.id].join(', ')}` }) : null),
      btn('Pick', () => { selected = { level: ctx.level(), id: i.id }; mark(); render(); }))));
    rows.push(el('div', { className: 'line' }, btn(ctx.roof.textContent, () => { ctx.roof.click(); render(); }, { disabled: ctx.roof.disabled }), btn('Reset view', ctx.resetView)));
    rows.push(el('div', { className: 'line' }, btn('Undo', undoLast, { disabled: !undo.length }), btn('Save file', download), btn('Load file', () => load.click())),
      el('div', { className: 'note', textContent: 'Drag furniture to move it (Alt: do not snap to walls) · R turns · Delete removes' }));
    panel.replaceChildren(...rows, file, load);
    panel.scrollTop = scroll;
  }

  // --- the viewer's side ---------------------------------------------------------------
  async function refresh(keep = null) {   // a model was loaded, or the design changed elsewhere: draw every floor's design
    const mine = ++generation, old = [...plans.values()];
    if (!keep) { plans.clear(); selected = null; mark(); }
    undo.length = 0;
    button.hidden = !ctx.blueprint(0) || !!ctx.embed;
    if (!ctx.blueprint(0)) return;
    try {
      const levels = Array.from({ length: Math.max(1, ctx.levels()) }, (_, i) => i).filter((l) => ctx.blueprint(l) && ctx.origin(l));
      const [products, ...views] = await Promise.all([call('/products'), ...levels.map((l) => call(`/blueprint/${ctx.blueprint(l)}`))]);
      if (mine !== generation) return;
      library = products;
      for (const v of views) for (const p of v.products) if (p.id.startsWith('fitted-')) fitted.set(p.id, p);
      if (keep) { for (const plan of old) { for (const g of [...plan.items.values(), plan.surfaces]) if (g) dispose(g); plan.group.removeFromParent(); } plans.clear(); }
      levels.forEach((level, n) => {
        const { design, notes, rooms } = views[n], origin = ctx.origin(level), group = new THREE.Group();
        const y = origin.getWorldPosition(new THREE.Vector3()).y;
        group.name = 'furnishing';
        origin.add(group);   // moves and hides with its floor
        ctx.takeCupboards(level);     // drawn here as pieces that can be moved
        plans.set(level, { design, notes, rooms, group, items: new Map(), surfaces: null, lift: ctx.floorTop(level) - y, floorOffset: 0 });
        redraw(level);
      });
      if (keep) {
        const level = levels.find((l) => plans.get(l).design.items.some((i) => i.id === keep.picked));
        selected = level === undefined ? null : { level, id: keep.picked };
        ctx.restoreRoof(); mark();
        const item = keep.look && current();
        if (item) {   // from its front, a little to the side
          const turn = THREE.MathUtils.degToRad(item.rotation_deg + 25);
          ctx.look?.(ctx.origin(selected.level).localToWorld(new THREE.Vector3(item.x, 0, -item.y)), new THREE.Vector3(Math.sin(turn), 0, Math.cos(turn)));
        }
      }
    } catch (e) { say(e.message, true); }
    render();
  }
  const reload = (picked, look) => saving.then(() => refresh({ picked: picked || null, look }));
  return { refresh: () => refresh(), reload, download, loadFile, picked: () => selected?.id || null, drawRoof, levelChanged: () => { mark(); render(); }, hide: () => { button.style.display = 'none'; show(false); }, show, plans, saved: () => saving };
}
