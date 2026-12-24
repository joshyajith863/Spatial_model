"""What it would cost to build a plan in Kerala (`/api/cost`).

    GET  /api/cost/rates                 the averaged rates' sources and the day they were read
    POST /api/cost/rates/update          read the published pages again
    GET  /api/cost/{blueprint_id}        the estimate, for the whole building the plan belongs to
    PUT  /api/cost/{blueprint_id}        change what it is based on (finish, district, prices...)
    POST /api/cost/{blueprint_id}/here   the district from a GPS position (the position is not kept)

In the chat the same is done in words: see app/cost/words.py.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api.blueprints import BLUEPRINTS
from app.api.buildings import BUILDINGS, ordered_levels
from app.cost import words
from app.cost.estimate import STOREY_M, CostError, Settings, estimate, load, update

router = APIRouter()


def job_of(blueprint_id: str) -> tuple[dict, list[tuple]]:
    """(the record that keeps the settings, [(floorplan, height)]): the building
    this plan is a floor of, else the plan alone."""
    for entry in reversed(list(BUILDINGS.values())):
        if any(level.blueprint_id == blueprint_id for level in entry["building"].levels):
            return entry, [(fp, level.height_m) for level, fp in ordered_levels(entry["building"])]
    bp = BLUEPRINTS.get(blueprint_id)
    if not bp:
        raise HTTPException(404, "Blueprint not found")
    if bp.get("floorplan") is None:
        raise HTTPException(409, "Blueprint has no parsed floorplan")
    return bp, [(bp["floorplan"], STOREY_M)]


class Position(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class Answer(BaseModel):
    reply: str
    result: dict | None


@router.get("/rates")
def rates():
    r = load()
    return {"read_on": r["read_on"], "sources": list(r["sources"].values()), "prices": r["prices"], "figures": r["figures"]}


@router.post("/rates/update")
async def update_rates():
    return await run_in_threadpool(update)


@router.get("/{blueprint_id}")
def get_estimate(blueprint_id: str):
    job, levels = job_of(blueprint_id)
    try:
        return estimate(levels, job.get("cost"))
    except CostError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.put("/{blueprint_id}")
def put_settings(blueprint_id: str, settings: Settings):
    job, _ = job_of(blueprint_id)
    job["cost"] = settings
    return get_estimate(blueprint_id)


@router.post("/{blueprint_id}/here", response_model=Answer)
def from_position(blueprint_id: str, at: Position):
    job, levels = job_of(blueprint_id)
    try:
        done = words.here(at.lat, at.lon, job, levels)
    except CostError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Answer(reply=done.reply, result=done.result)
