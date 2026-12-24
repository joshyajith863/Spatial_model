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

export function confirmBlueprint(id) {
  return request(`/api/blueprints/${id}/confirm`, { method: "POST" });
}

export function ask(id, text) {
  return request("/api/query/", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ blueprint_id: id, text }),
  });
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

// Plain-language fix: "room 3 is the sauna", "rooms 1 and 2 are one bathroom".
export function correct(id, text) {
  return postJson(`/api/blueprints/${id}/corrections`, { text });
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

export function review(id) {
  return postJson(`/api/blueprints/${id}/review`, { apply: true });
}

export function llmStatus() {
  return request("/api/llm/status");
}

// Voice assistant: a command in words -> { reply, actions, ... }.
export function assistant(id, text, where = {}) {
  return postJson(`/api/voice/${id}/ask`, { text, ...where });
}

// The same, from a recording (Whisper on the server).
export function assistantAudio(id, audio, ext, where = {}) {
  const form = new FormData();
  form.append("audio", audio, `command.${ext || "webm"}`);
  if (where.room) form.append("room", where.room);
  return request(`/api/voice/${id}/listen`, { method: "POST", body: form });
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
