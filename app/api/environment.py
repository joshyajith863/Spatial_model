"""Daylight and ventilation (`/api/environment`).

    GET  /api/environment/status                 which daylight engines are installed
    POST /api/environment/blueprint/{id}         one floor plan
    POST /api/environment/building/{id}          every floor of a building

The work lives in app/analysis/environment.py (formulas) and
app/analysis/radiance.py (ray tracing, optional). The latest report is kept
with the blueprint/building so the voice assistant can answer "how bright is
the kitchen?" without running it again.
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.analysis import radiance
from app.analysis.environment import CLIMATE_SHARES, EnvOptions, LevelData, analyse
from app.api.blueprints import BLUEPRINTS
from app.api.buildings import BUILDINGS, ordered_levels

router = APIRouter()

SINGLE_STOREY_M = 2.7   # the 3D model's default wall height


class EnvironmentRequest(BaseModel):
    latitude: float | None = Field(None, ge=-90, le=90, description="Site latitude (sun height).")
    north_offset_deg: float | None = Field(
        None, description="Clockwise degrees from the drawing's up to true north. "
                          "Omit to use the model's own (IFC) or 0.")
    climate: Literal[tuple(CLIMATE_SHARES)] = "composite"  # type: ignore[valid-type]
    sky_lux: float = Field(10000.0, gt=0, le=100000, description="Outdoor overcast-sky illuminance.")
    wind_mps: float = Field(2.0, ge=0, le=20, description="Wind speed at the building.")
    delta_t_k: float = Field(3.0, ge=0, le=30, description="Inside minus outside temperature.")
    openable_fraction: float = Field(0.5, gt=0, le=1,
                                     description="Share of a window that opens, when the plan does not say.")
    glazing_factor: float = Field(0.6, gt=0, le=1)
    grid_m: float = Field(0.5, ge=0.2, le=2.0)
    storey_height_m: float | None = Field(None, gt=1.5, le=10,
                                          description="Single plans only: floor to ceiling.")
    engine: Literal["auto", "builtin", "radiance"] = "auto"
    quality: Literal["fast", "accurate"] = "fast"


def _options(req: EnvironmentRequest, north_default: float | None, latitude_default: float | None) -> EnvOptions:
    return EnvOptions(
        latitude=req.latitude if req.latitude is not None else latitude_default,
        north_offset_deg=(req.north_offset_deg if req.north_offset_deg is not None
                          else (north_default or 0.0)),
        sky_lux=req.sky_lux, climate=req.climate, wind_mps=req.wind_mps, delta_t_k=req.delta_t_k,
        openable_fraction=req.openable_fraction, glazing_factor=req.glazing_factor,
        grid_m=req.grid_m, engine=req.engine, quality=req.quality,
    )


@router.get("/status")
def environment_status():
    return {"builtin": True, "radiance": radiance.status(),
            "climates": {k: v[1] for k, v in CLIMATE_SHARES.items()}}


async def _run(levels, opts):
    try:
        return await run_in_threadpool(analyse, levels, opts)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/blueprint/{blueprint_id}")
async def blueprint_environment(blueprint_id: str, req: EnvironmentRequest | None = None):
    """Daylight and ventilation for one floor plan."""
    req = req or EnvironmentRequest()
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(404, "Blueprint not found")
    fp = bp.get("floorplan")
    if fp is None:
        raise HTTPException(409, "Blueprint has no parsed floorplan")
    height = req.storey_height_m or SINGLE_STOREY_M
    level = LevelData(fp, 0.0, height, "Floor plan", blueprint_id)
    report = await _run([level], _options(req, None, None))
    report["scope"] = {"kind": "blueprint", "id": blueprint_id}
    report["levels"][0]["offset"] = [0.0, 0.0]
    bp["environment"] = report
    return report


@router.post("/building/{building_id}")
async def building_environment(building_id: str, req: EnvironmentRequest | None = None):
    """Daylight and ventilation for every floor, with stack airflow up the stairs."""
    req = req or EnvironmentRequest()
    entry = BUILDINGS.get(building_id)
    if not entry:
        raise HTTPException(404, "Building not found")
    levels = [LevelData(fp, level.elevation_m, level.height_m, level.name, level.blueprint_id)
              for level, fp in ordered_levels(entry["building"])]
    placed = ordered_levels(entry["building"])
    report = await _run(levels, _options(req, entry.get("north_offset_deg"), entry.get("latitude")))
    report["scope"] = {"kind": "building", "id": building_id}
    for out, (level, _fp) in zip(report["levels"], placed):
        # Points are in building coordinates; minus this offset gives the
        # level's own plan coordinates (for drawing on its 2D plan).
        out["offset"] = [level.offset.x, level.offset.y]
    entry["environment"] = report
    for level in report["levels"]:
        bp = BLUEPRINTS.get(level.get("blueprint_id") or "")
        if bp is not None:
            bp["environment"] = {**report, "levels": [level], "level_index": level["index"]}
    return report
