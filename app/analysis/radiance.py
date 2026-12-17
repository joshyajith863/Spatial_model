"""Daylight factors by ray tracing with Radiance (optional).

Radiance is the lighting engine behind Ladybug/Honeybee. The easiest install
is ``pip install pyradiance``, whose wheels carry the Radiance programs for
Windows, macOS and Linux. A system install works too: put its ``bin`` folder
on PATH (or set RADIANCE_BIN) and its ``lib`` folder in RAYPATH.

The building is written as a Radiance scene in plan coordinates (x, y, z up):
the same walls, floors, stairs and ceiling as the 3D model, glass in every
window, opaque panels in outside doors (inside doors are left open), under a
CIE overcast sky of 10,000 lux on the horizontal. Each grid point is traced
looking up; DF = indoor illuminance / 10,000 lux x 100.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SKY_LUX = 10000.0
QUALITY = {
    "fast": ["-ab", "3", "-ad", "512", "-as", "128", "-ar", "128", "-aa", "0.2", "-lw", "0.005"],
    "accurate": ["-ab", "6", "-ad", "4096", "-as", "1024", "-ar", "512", "-aa", "0.08", "-lw", "0.0005"],
}
TIMEOUT_S = 900


def _pyradiance_dirs() -> tuple[Path | None, Path | None]:
    try:
        import pyradiance  # noqa: F401
    except Exception:  # noqa: BLE001
        return None, None
    root = Path(pyradiance.__file__).parent
    return (root / "bin" if (root / "bin").is_dir() else None,
            root / "lib" if (root / "lib").is_dir() else None)


def _tools() -> tuple[str | None, str | None, str | None]:
    """(oconv, rtrace, RAYPATH) or Nones."""
    env_bin = os.environ.get("RADIANCE_BIN")
    py_bin, py_lib = _pyradiance_dirs()
    candidates = [Path(env_bin)] if env_bin else []
    if py_bin:
        candidates.append(py_bin)
    for folder in candidates:
        for ext in ("", ".exe"):
            oconv, rtrace = folder / f"oconv{ext}", folder / f"rtrace{ext}"
            if oconv.exists() and rtrace.exists():
                lib = os.environ.get("RAYPATH") or (str(py_lib) if py_lib else None)
                return str(oconv), str(rtrace), lib
    oconv, rtrace = shutil.which("oconv"), shutil.which("rtrace")
    if oconv and rtrace:
        return oconv, rtrace, os.environ.get("RAYPATH")
    return None, None, None


def available() -> bool:
    return _tools()[1] is not None


def status() -> dict:
    oconv, rtrace, lib = _tools()
    return {"available": rtrace is not None, "rtrace": rtrace, "raypath": lib}


def _glass_transmissivity(transmittance: float) -> float:
    """Radiance 'glass' takes transmissivity, not transmittance (Radiance manual)."""
    t = min(max(transmittance, 0.01), 0.99)
    return (np.sqrt(0.8402528435 + 0.0072522239 * t * t) - 0.9166530661) / 0.0036261119 / t


def _polygon(name: str, material: str, pts) -> str:
    coords = " ".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in pts)
    return f"{material} polygon {name}\n0\n0\n{len(pts) * 3} {coords}\n"


def _mesh_polygons(mesh, to_plan, material_up: str, material_down: str | None, prefix: str) -> list[str]:
    """Triangles as Radiance polygons; faces pointing down may take another material."""
    verts = to_plan(np.asarray(mesh.vertices))
    normals = np.asarray(mesh.face_normals)
    # Normals in world space (y up) -> plan z is world y.
    out = []
    for k, face in enumerate(np.asarray(mesh.faces)):
        material = material_down if (material_down and normals[k][1] < -0.5) else material_up
        out.append(_polygon(f"{prefix}{k}", material, verts[face]))
    return out


def scene_text(levels, opts) -> str:
    """The building as Radiance scene text, in plan coordinates (z up)."""
    from app.analysis.environment import _room_polys, windows_of
    from app.mesh.builder import LevelInput, MeshOptions, build_building_scene

    scene, _ = build_building_scene(
        [LevelInput(lv.floorplan, lv.elevation_m, lv.height_m, lv.name) for lv in levels],
        MeshOptions(include_roof=False, include_ceiling=True, include_anchors=True,
                    window_sill_m=opts.sill_m, window_head_m=opts.head_m))
    origin, _ = scene.graph.get("L0_plan_origin")
    ox, oy, oz = origin[:3, 3]
    base = levels[0].elevation_m

    def to_plan(v: np.ndarray) -> np.ndarray:
        return np.column_stack([v[:, 0] - ox, -(v[:, 2] - oz), v[:, 1] - oy + base])

    tn = _glass_transmissivity(opts.glazing_factor)
    parts = [
        f"void plastic wall_mat 0 0 5 {opts.wall_reflectance} {opts.wall_reflectance} {opts.wall_reflectance} 0 0\n",
        f"void plastic floor_mat 0 0 5 {opts.floor_reflectance} {opts.floor_reflectance} {opts.floor_reflectance} 0 0\n",
        f"void plastic ceiling_mat 0 0 5 {opts.ceiling_reflectance} {opts.ceiling_reflectance} {opts.ceiling_reflectance} 0 0\n",
        "void plastic door_mat 0 0 5 0.4 0.4 0.4 0 0\n",
        f"void glass glass_mat 0 0 3 {tn:.4f} {tn:.4f} {tn:.4f}\n",
    ]
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph.get(node)
        mesh = scene.geometry[geom_name].copy()
        mesh.apply_transform(transform)
        if "walls" in node:
            parts += _mesh_polygons(mesh, to_plan, "wall_mat", None, f"{node}_")
        elif "floors" in node or "stairs" in node:
            parts += _mesh_polygons(mesh, to_plan, "floor_mat", "ceiling_mat", f"{node}_")
        elif node == "ceiling":
            parts += _mesh_polygons(mesh, to_plan, "ceiling_mat", "ceiling_mat", f"{node}_")

    for i, level in enumerate(levels):
        rooms = _room_polys(level.floorplan)
        z0 = level.elevation_m
        for w in windows_of(level, rooms, opts):
            a, b = w.start, w.end
            pts = [(a[0], a[1], z0 + w.sill), (b[0], b[1], z0 + w.sill),
                   (b[0], b[1], z0 + w.head), (a[0], a[1], z0 + w.head)]
            parts.append(_polygon(f"win_{i}_{w.index}", "glass_mat", pts))
        for k, o in enumerate(level.floorplan.openings):
            if o.kind != "door" or not _outside_door(level, rooms, o):
                continue
            head = min(o.head_m or 2.05, level.ceiling_m)
            pts = [(o.start.x, o.start.y, z0), (o.end.x, o.end.y, z0),
                   (o.end.x, o.end.y, z0 + head), (o.start.x, o.start.y, z0 + head)]
            parts.append(_polygon(f"door_{i}_{k}", "door_mat", pts))

    # CIE overcast sky: 10,000 lux on the horizontal, ground reflecting 20%.
    lz = SKY_LUX * 9.0 / (7.0 * np.pi) / 179.0
    ground = 0.2 * SKY_LUX / np.pi / 179.0
    parts += [
        "void brightfunc skyfunc 2 skybr cie_overcast.cal 0 0\n",
        f"skyfunc glow sky_glow 0 0 4 {lz:.4f} {lz:.4f} {lz:.4f} 0\n",
        "sky_glow source sky 0 0 4 0 0 1 180\n",
        f"void glow ground_glow 0 0 4 {ground:.4f} {ground:.4f} {ground:.4f} 0\n",
        "ground_glow source ground 0 0 4 0 0 -1 180\n",
    ]
    return "".join(parts)


def _outside_door(level, rooms, o) -> bool:
    from app.analysis.environment import _room_at, _thickness

    a = np.array([o.start.x, o.start.y])
    b = np.array([o.end.x, o.end.y])
    length = float(np.hypot(*(b - a)))
    if length < 0.3:
        return False
    u = (b - a) / length
    n = np.array([-u[1], u[0]])
    mid = (a + b) / 2
    probe = _thickness(level.floorplan, o) / 2 + 0.25
    left = _room_at(rooms, *(mid + n * probe))
    right = _room_at(rooms, *(mid - n * probe))
    return (left is None) != (right is None)


def trace_daylight(levels, room_points, opts) -> list[np.ndarray]:
    """Daylight factor (%) at every point. `room_points` is [(level index,
    (n, 2) plan points)] per room; the result has one array per entry."""
    oconv, rtrace, raypath = _tools()
    if rtrace is None:
        raise RuntimeError("Radiance is not installed")
    with tempfile.TemporaryDirectory(prefix="spatial_rad_") as tmp:
        folder = Path(tmp)
        (folder / "cie_overcast.cal").write_text("skybr = if(Dz, (1 + 2 * Dz) / 3, 0);\n")
        (folder / "scene.rad").write_text(scene_text(levels, opts))
        env = dict(os.environ)
        env["RAYPATH"] = os.pathsep.join(p for p in (".", raypath or "") if p)
        with open(folder / "scene.oct", "wb") as octree:
            run = subprocess.run([oconv, "scene.rad"], cwd=folder, env=env, stdout=octree,
                                 stderr=subprocess.PIPE, timeout=TIMEOUT_S)
        if run.returncode != 0:
            raise RuntimeError(f"oconv: {run.stderr.decode(errors='replace').strip()[:300]}")

        rows = []
        for level_index, pts in room_points:
            z = levels[level_index].elevation_m + opts.work_plane_m
            rows += [f"{x:.4f} {y:.4f} {z:.4f} 0 0 1" for x, y in pts]
        args = [rtrace, "-I", "-h", "-w", *QUALITY.get(opts.quality, QUALITY["fast"]), "scene.oct"]
        traced = subprocess.run(args, cwd=folder, env=env, input="\n".join(rows) + "\n",
                                capture_output=True, text=True, timeout=TIMEOUT_S)
        if traced.returncode != 0:
            raise RuntimeError(f"rtrace: {traced.stderr.strip()[:300]}")
        values = np.array([[float(v) for v in line.split()[:3]]
                           for line in traced.stdout.strip().splitlines() if line.strip()])
    if len(values) != len(rows):
        raise RuntimeError(f"rtrace returned {len(values)} values for {len(rows)} points")
    lux = 179.0 * (0.265 * values[:, 0] + 0.670 * values[:, 1] + 0.065 * values[:, 2])
    df = lux / SKY_LUX * 100.0
    out, start = [], 0
    for _level, pts in room_points:
        out.append(df[start:start + len(pts)])
        start += len(pts)
    return out
