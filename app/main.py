"""
Spatial Copilot — FastAPI entrypoint.

Run locally on your LAN with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Then from any device on the same network:
    http://<your-machine-local-ip>:8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import (
    get_swagger_ui_html,
    get_swagger_ui_oauth2_redirect_html,
)
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api import blueprints, buildings, cost, design, environment, mesh, query, redesign, site, voice

app = FastAPI(
    title="Spatial Copilot",
    description="Blueprint-to-3D spatial assistant — local network demo build.",
    version="0.1.0",
    # Disable the built-in docs routes; we register our own below so that
    # Swagger UI is served from local static assets instead of the CDN.
    docs_url=None,
    redoc_url=None,
)

# Wide-open CORS is fine for a local-network demo (no auth, no public exposure).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(blueprints.router, prefix="/api/blueprints", tags=["blueprints"])
app.include_router(redesign.router, prefix="/api/blueprints", tags=["blueprints"])
app.include_router(query.router, prefix="/api/query", tags=["query"])
app.include_router(mesh.router, prefix="/api/mesh", tags=["mesh"])
app.include_router(site.router, prefix="/api/site", tags=["site"])
app.include_router(voice.router, prefix="/api/voice", tags=["voice"])
app.include_router(buildings.router, prefix="/api/buildings", tags=["buildings"])
app.include_router(environment.router, prefix="/api/environment", tags=["environment"])
app.include_router(cost.router, prefix="/api/cost", tags=["cost"])
app.include_router(design.router, prefix="/api/design", tags=["design"])

# Serves generated GLB files / HUD assets to the WebXR frontend.
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    # Serve Swagger UI from app/static/swagger-ui rather than the jsdelivr CDN,
    # so the docs page renders even on networks that block external CDNs.
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} - Swagger UI",
        swagger_js_url="/static/swagger-ui/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui/swagger-ui.css",
        swagger_favicon_url="/static/swagger-ui/favicon-32x32.png",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
    )


@app.get("/docs/oauth2-redirect", include_in_schema=False)
async def swagger_ui_oauth2_redirect():
    return get_swagger_ui_oauth2_redirect_html()


@app.get("/api/llm/status", tags=["llm"])
def llm_status():
    """Is the local LLM (Ollama) on, reachable, and is its model pulled?"""
    from app.llm import client

    return client.status()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def root():
    """Land on the React app (built into app/static/ui from frontend/); fall back
    to the bare 3D/WebXR viewer if it was not built. API docs are at /docs."""
    if Path("app/static/ui/index.html").exists():
        return RedirectResponse("/static/ui/index.html")
    return RedirectResponse("/static/viewer.html")
