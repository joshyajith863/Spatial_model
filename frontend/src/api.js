// One small wrapper so every endpoint in API.md is reachable from the UI.
async function request(base, path, { method = "GET", body, blob = false } = {}) {
  const form = body instanceof FormData;
  const res = await fetch(base + path, {
    method,
    body: body === undefined ? undefined : form ? body : JSON.stringify(body),
    headers: form || body === undefined ? undefined : { "Content-Type": "application/json" },
  });
  if (blob) {
    if (!res.ok) throw new Error(await res.text());
    return res.blob();
  }
  const text = await res.text();
  let data = text;
  try { data = text ? JSON.parse(text) : null; } catch { /* keep text */ }
  if (!res.ok) throw new Error(typeof data === "string" ? data : JSON.stringify(data));
  return data;
}

const qs = (params) => {
  const pairs = Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== "");
  return pairs.length ? "?" + new URLSearchParams(pairs).toString() : "";
};

export function createApi(base) {
  const root = base.replace(/\/$/, "");
  const bp = (id) => `/api/blueprints/${encodeURIComponent(id)}`;

  return {
    health: () => request(root, "/health"),

    // Blueprints
    upload: (file, params) => {
      const form = new FormData();
      form.append("file", file);
      return request(root, `/api/blueprints/upload${qs(params)}`, { method: "POST", body: form });
    },
    ocr: (file) => {
      const form = new FormData();
      form.append("file", file);
      return request(root, "/api/blueprints/ocr", { method: "POST", body: form });
    },
    summary: (id) => request(root, bp(id)),
    floorplan: (id) => request(root, `${bp(id)}/floorplan`),
    confirm: (id) => request(root, `${bp(id)}/confirm`, { method: "POST" }),
    image: (id) => request(root, `${bp(id)}/image`, { blob: true }),
    calibrate: (id, body) => request(root, `${bp(id)}/calibrate`, { method: "POST", body }),
    labels: (id, minConfidence) =>
      request(root, `${bp(id)}/labels${qs({ min_confidence: minConfidence })}`, { method: "POST" }),
    dimensions: (id, minConfidence) =>
      request(root, `${bp(id)}/dimensions${qs({ min_confidence: minConfidence })}`),
    edit: (id, body) => request(root, bp(id), { method: "PATCH", body }),
    openings: (id) => request(root, `${bp(id)}/openings`),
    hud: (id) => request(root, `${bp(id)}/hud`),
    egress: (id, minDoorWidthM) =>
      request(root, `${bp(id)}/egress${qs({ min_door_width_m: minDoorWidthM })}`),
    blueprintGlb: (id) => request(root, `${bp(id)}/glb`, { blob: true }),

    // Mesh
    toGlb: (body) => request(root, "/api/mesh/to-glb", { method: "POST", body }),
    sampleGlb: () => request(root, "/api/mesh/sample/glb", { blob: true }),

    // Query + site
    query: (body) => request(root, "/api/query/", { method: "POST", body }),
    siteReport: (body) => request(root, "/api/site/report", { method: "POST", body }),
  };
}
