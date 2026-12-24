// Thin wrappers over the FastAPI endpoints (same origin; see vite.config.js
// for the dev proxy). Every call throws an Error carrying the API's `detail`.

async function request(url, options = {}) {
  const response = await fetch(url, options);
  const text = await response.text();
  let body = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = text;
  }
  if (!response.ok) {
    const detail = body && typeof body === "object" ? body.detail : body;
    const message = Array.isArray(detail)
      ? detail.map((d) => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join("; ")
      : detail || `${response.status} ${response.statusText}`;
    throw new Error(message);
  }
  return body;
}

export function uploadBlueprint(file, { engine, pixelsPerMeter, units }) {
  const params = new URLSearchParams();
  const isDxf = file.name.toLowerCase().endsWith(".dxf");
  if (!isDxf) {
    params.set("engine", engine);
    if (pixelsPerMeter) params.set("pixels_per_meter", pixelsPerMeter);
  } else if (units) {
    params.set("units", units);
  }
  const form = new FormData();
  form.append("file", file, file.name);
  const query = params.toString();
  return request(`/api/blueprints/upload${query ? `?${query}` : ""}`, {
    method: "POST",
    body: form,
  });
}

export function getFloorplan(id) {
  return request(`/api/blueprints/${id}/floorplan`);
}

export function glbUrl(id) {
  return `/api/blueprints/${id}/glb`;
}

function postJson(url, body) {
  return request(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  });
}

// Accept review suggestions by their position in floorplan.assumptions.
export function acceptAssumptions(id, accept) {
  return postJson(`/api/blueprints/${id}/edits`, { accept });
}

export function undo(id) {
  return postJson(`/api/blueprints/${id}/undo`);
}

// Small improvements that leave the walls alone: { suggestions, notes }.
export function suggestions(id) {
  return request(`/api/blueprints/${id}/suggestions`);
}

export function applySuggestion(id, suggestion) {
  return postJson(`/api/blueprints/${id}/suggestions/apply`, { id: suggestion });
}

export function review(id, apply) {   // apply: name unnamed rooms at once; else only suggest
  return postJson(`/api/blueprints/${id}/review`, { apply });
}

export function llmStatus() {
  return request("/api/llm/status");
}

// Voice assistant: a command in words -> { reply, actions, ... }.
export function assistant(id, text, where = {}) {
  return postJson(`/api/voice/${id}/ask`, { text, ...where });
}

// A recording -> { text } (Whisper on the server). The words then take the same way as typed ones.
export function transcribe(id, audio, ext) {
  const form = new FormData();
  form.append("audio", audio, `command.${ext || "webm"}`);
  return request(`/api/voice/transcribe${id ? `?blueprint_id=${id}` : ""}`, { method: "POST", body: form });
}

// --- Buildings: several floors stacked ---------------------------------------
export function uploadIfc(file) {
  const form = new FormData();
  form.append("file", file, file.name);
  return request("/api/buildings/ifc", { method: "POST", body: form });
}

export function createBuilding(name, blueprintIds) {
  return postJson("/api/buildings", { name, blueprint_ids: blueprintIds });
}

export function addLevel(buildingId, blueprintId) {
  return postJson(`/api/buildings/${buildingId}/levels`, { blueprint_id: blueprintId });
}

export function splitBlueprint(id) {
  return request(`/api/buildings/split/${id}`, { method: "POST" });
}

export function editLevel(buildingId, index, changes) {
  return request(`/api/buildings/${buildingId}/levels/${index}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(changes),
  });
}

export function buildingGlbUrl(id) {
  return `/api/buildings/${id}/glb`;
}

export function buildingStatus() {
  return request("/api/buildings/status");
}

// --- Daylight and ventilation -----------------------------------------------
export function environment(scope, id, options) {
  return postJson(`/api/environment/${scope}/${id}`, options);
}

// --- Plans ---------------------------------------------------------------------
export async function getBlueprint(id) {      // the summary comes without the plan itself
  const [summary, floorplan] = await Promise.all([request(`/api/blueprints/${id}`), getFloorplan(id)]);
  return { ...summary, floorplan };
}
export const getBuilding = (id) => request(`/api/buildings/${id}?full=true`);
export const exampleHouse = () => request("/api/blueprints/example", { method: "POST" });
export const readLabels = (id) => request(`/api/blueprints/${id}/labels`, { method: "POST" });
export const setScale = (id, ppm) => postJson(`/api/blueprints/${id}/calibrate`, { pixels_per_meter: ppm });

// --- Furniture and materials ------------------------------------------------------
export function catalogue(group, text) {
  const query = new URLSearchParams({ limit: 400 });
  if (group) query.set("group", group);
  if (text) query.set("text", text);
  return request(`/api/design/catalogue?${query}`);
}
export const products = () => request("/api/design/products");
export const productFile = (id) => `/api/design/products/${id}/file`;
export const productFromLink = (url) => postJson("/api/design/products/from-link", { url });
export const deleteProduct = (id) => request(`/api/design/products/${id}`, { method: "DELETE" });
export function uploadProduct(file) {
  const form = new FormData();
  form.append("file", file, file.name);
  return request("/api/design/products", { method: "POST", body: form });
}
export function editProduct(id, changes) {
  return request(`/api/design/products/${id}`, {
    method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes),
  });
}
// { catalogue | product, room, target } -> { reply, actions, product }
export const addToPlan = (id, what) => postJson(`/api/design/blueprint/${id}/add`, what);

// --- Building cost ------------------------------------------------------------------
export const cost = (id) => request(`/api/cost/${id}`);
export const costHere = (id, lat, lon) => postJson(`/api/cost/${id}/here`, { lat, lon });
