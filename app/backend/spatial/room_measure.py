"""Measurement audit of a finished 3D engine run (add-on, read-only on the run).

    python -m backend.spatial.room_measure --slam-dir data/slam/<name> [--reference wall_01=4.20]

The 3D engine's own layout (03_floor_plan/layout.json) stays the source of truth. This module only
MEASURES it, with the wall survey of backend/spatial/wall_survey.py (pure OpenCV + numpy):

  * every wall re-fitted as a free line on the unregularised dense point cloud (cv2.fitLine, Huber)
    -> how flat it really was, how far it is from the straight Manhattan wall the plan draws,
    and an uncertainty on its length;
  * every wall's 2 cm occupancy image (walls/<id>.png) -> geometry-based door / window / opening
    candidates, cross-checked against the layout's doors, and coverage gaps with a reason
    (no points / low density / hidden behind an object);
  * QA findings with stable codes, each with the wall and range to film again.

Everything is written to <slam-dir>/11_measurements/ (measurements.json, measurements.md, walls/).
No other file of the run is changed.

Uncertainty model: prediction variance of a least-squares line, corner shift of the neighbouring
walls and a relative scale term, with three choices for video depth, all of them ASSUMPTIONS that
are written into the output:
  * independent samples are counted in 0.5 m cells, not 2 cm cells (Depth Anything 3 errors are
    correlated over a frame, not per pixel);
  * every wall position carries the frame-to-model alignment residual (from the run's evaluation,
    else 2 cm);
  * the scale term is 10 % when the scale comes from the assumed camera height, 2 % with phone AR
    poses, 0.5 % with a tape-measured --reference.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from backend.spatial import wall_survey
from backend.spatial.wall_survey import WallLine

OUT_DIR = "11_measurements"

CORR_CELL = 0.5            # m: size of one independent depth sample (assumption)
ALIGN_SIGMA = 0.02         # m: wall position error from frame-to-model alignment when not reported
FREE_END_SIGMA = 0.05      # m: a wall end that is not a corner (it stops at an opening / unseen part)
SCALE_SIGMA = {"assumed": 0.10, "phone": 0.02, "reference": 0.005}
MESH_BAND = 0.06           # m: mesh points this close to a wall plane are the wall (minimum; 2.5 x RMS otherwise)
MAX_BAND = 0.15            # m: upper limit of that band (beyond it, furniture against the wall would count as wall)
MIN_GAP_M2 = 0.30          # smaller coverage gaps are not reported
MAX_GAPS_PER_WALL = 4


class MeasureUnavailable(RuntimeError):
    """The run cannot be measured (a coverage-check run has no geometry)."""


def wall_segment(w: dict) -> tuple[np.ndarray, np.ndarray]:
    """Layout wall -> (a, b) in (x, z), ordered so that (-u_z, u_x) is the interior normal
    (the room is on the left of a -> b). Layout: axis = the constant coordinate, sign = interior side."""
    if w["axis"] == "x":
        p0, p1 = np.array([w["offset"], w["t0"]]), np.array([w["offset"], w["t1"]])
        forward = w["sign"] < 0
    else:
        p0, p1 = np.array([w["t0"], w["offset"]]), np.array([w["t1"], w["offset"]])
        forward = w["sign"] > 0
    return (p0, p1) if forward else (p1, p0)


def _load_geometry(slam: Path, spacing: float = 0.012, max_points: int = 2_500_000):
    import open3d as o3d
    g = slam / "04_geometry"
    mesh_p, cloud_p = g / "mesh_fused_regularised.ply", g / "point_cloud_dense.ply"
    if not mesh_p.exists() or not cloud_p.exists():
        raise MeasureUnavailable("no 04_geometry (a coverage-check run has no mesh) - run Lite or Advanced")
    m = o3d.io.read_triangle_mesh(str(mesh_p))
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.triangles, np.int64)
    if len(V) == 0 or len(F) == 0:
        raise MeasureUnavailable("fused mesh is empty")
    Pm = wall_survey.sample_mesh_points(V, F, spacing=spacing, max_points=max_points)
    Pd = np.asarray(o3d.io.read_point_cloud(str(cloud_p)).points, np.float64)
    if len(Pd) < 1000:
        raise MeasureUnavailable("dense point cloud is empty")
    return Pm, Pd


def _scale_info(slam: Path) -> dict:
    """Scale source, alignment residual and the per-wall raw-surface RMS the engine's evaluation measured
    (on the fused mesh BEFORE its walls were snapped flat)."""
    src, align, wall_rms = "camera height (assumed)", None, {}
    cams = slam / "05_trajectory" / "cameras.json"
    if cams.exists():
        src = json.loads(cams.read_text(encoding="utf-8")).get("scale_source") or src
    ev = slam / "08_evaluation" / "evaluation.json"
    if ev.exists():
        try:
            E = json.loads(ev.read_text(encoding="utf-8"))
            al = E["slam"].get("alignment") or []
            if al:
                align = float(al[-1]["median_depth_residual_m"])
            for w in E.get("walls", []):
                r = w.get("rms_cm")
                if isinstance(r, (int, float)) and np.isfinite(r):
                    wall_rms[w["id"]] = float(r) / 100.0
        except (KeyError, TypeError, ValueError):
            pass
    return {"source": src, "kind": "phone" if "phone" in src.lower() else "assumed", "align_sigma": align,
            "wall_rms": wall_rms}


def _fit_wall(a, b, H, Pd, gate: float = 0.15):
    """Free line fit of one wall on the dense cloud. Returns None when the cloud barely saw it."""
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    n = np.array([-u[1], u[0]])
    q = Pd[:, [0, 2]]
    t, d = (q - a) @ u, (q - a) @ n
    base = (t > 0.0) & (t < L) & (Pd[:, 1] > 0.3) & (Pd[:, 1] < H - 0.1)
    sel = base & (np.abs(d) < gate)
    if sel.sum() < 200:
        return None
    c = float(np.median(d[sel]))
    mad = 1.4826 * float(np.median(np.abs(d[sel] - c)))
    sel = base & (np.abs(d - c) < max(2.5 * mad, 0.03))
    ln = WallLine(a + c * n, u)
    for _ in range(2):
        if sel.sum() < 200:
            return None
        new = wall_survey.fit_line(q[sel])
        if new.direction @ u < 0:
            new = new.reversed()
        r = new.offset_of(q)
        rms = float(np.sqrt(np.mean(r[sel] ** 2)))
        sel = base & (np.abs(r) < max(2.5 * rms, 0.03)) & (np.abs(d) < gate + 0.1)
        ln = new
    if sel.sum() < 200:
        return None
    st = wall_survey.line_stats(ln, q[sel], Pd[sel, 1], cell=CORR_CELL)
    mid = 0.5 * (a + b)
    return {"line": ln, "stats": st,
            "angle_deg": float(np.degrees(np.arcsin(np.clip(abs(ln.direction[0] * u[1] - ln.direction[1] * u[0]), 0, 1)))),
            "offset_m": float(ln.offset_of(mid)),          # + = the measured surface is inside the drawn wall
            "points": int(sel.sum())}


def _corner_neighbour(i: int, end: np.ndarray, segs: list, tol: float = 0.3):
    """Index of the wall that meets wall i at this end (perpendicular, passing within tol), else None."""
    ai, bi = segs[i]
    ui = (bi - ai) / np.linalg.norm(bi - ai)
    best, best_d = None, tol
    for j, (aj, bj) in enumerate(segs):
        if j == i:
            continue
        Lj = float(np.linalg.norm(bj - aj))
        uj = (bj - aj) / Lj
        if abs(ui @ uj) > 0.5:
            continue
        tj = (end - aj) @ uj
        dj = abs((end - aj) @ np.array([-uj[1], uj[0]]))
        if -tol < tj < Lj + tol and dj < best_d:
            best, best_d = j, dj
    return best


def _plane_height(Pd, y0, lo, hi, band=0.2):
    """Robust height of a horizontal surface near y0 inside the plan bounding box: (value, sigma, cells)."""
    m = (np.abs(Pd[:, 1] - y0) < band) & (Pd[:, 0] > lo[0]) & (Pd[:, 0] < hi[0]) & (Pd[:, 2] > lo[1]) & (Pd[:, 2] < hi[1])
    if m.sum() < 500:
        return None
    y = Pd[m, 1]
    c = float(np.median(y))
    s = 1.4826 * float(np.median(np.abs(y - c)))
    k = np.abs(y - c) < max(2.5 * s, 0.03)
    cells = len(np.unique(np.floor(Pd[m][k][:, [0, 2]] / CORR_CELL), axis=0))
    return float(np.median(y[k])), float(np.std(y[k])), int(cells)


def _feature_range(f: dict, a, u):
    t0, t1 = sorted([float((np.asarray(f["xz0"]) - a) @ u), float((np.asarray(f["xz1"]) - a) @ u)])
    return t0, t1


def measure_run(slam_dir, reference: dict | None = None, log=print) -> dict:
    """Measure a finished engine run. Returns the measurements dict (also written to 11_measurements/)."""
    t_start = time.perf_counter()
    slam = Path(slam_dir)
    lay_p = slam / "03_floor_plan" / "layout.json"
    if not lay_p.exists():
        raise MeasureUnavailable("no 03_floor_plan/layout.json")
    lay = json.loads(lay_p.read_text(encoding="utf-8"))
    H = float(lay["ceiling_height_m"])
    lwalls = [w for w in lay.get("walls", []) if w.get("t1", 0) - w.get("t0", 0) > 0.05]
    if not lwalls:
        raise MeasureUnavailable("the layout has no walls")
    Pm, Pd = _load_geometry(slam)
    scale = _scale_info(slam)
    align = scale["align_sigma"] or ALIGN_SIGMA
    log(f"  measuring {len(lwalls)} walls on {len(Pd):,} cloud points / {len(Pm):,} mesh samples")

    segs = [wall_segment(w) for w in lwalls]
    fits = [_fit_wall(a, b, H, Pd) for a, b in segs]

    # objects as obstacles: what stands between a wall and the room explains a gap in that wall
    objs = [o for o in lay.get("objects", []) if o.get("bbox_min") and o.get("bbox_max")]
    obstacles = []
    for o in objs:
        lo, hi = np.asarray(o["bbox_min"], float), np.asarray(o["bbox_max"], float)
        obstacles.append({"points": Pm[np.all((Pm >= lo) & (Pm <= hi), axis=1)]})

    # --- reference length (tape measure) -> scale factor applied to the REPORTED numbers only
    factor, ref_out = 1.0, None
    if reference:
        wid, true_len = next(iter(reference.items()))
        hit = [w for w in lwalls if w["id"] == wid]
        if not hit:
            raise ValueError(f"--reference: no wall '{wid}' (walls: {', '.join(w['id'] for w in lwalls)})")
        model_len = hit[0]["t1"] - hit[0]["t0"]
        factor = float(true_len) / model_len
        ref_out = {"wall": wid, "true_length_m": float(true_len), "model_length_m": round(model_len, 3),
                   "factor": round(factor, 4)}
        scale["kind"] = "reference"
    k_scale = SCALE_SIGMA[scale["kind"]]

    # pass 1: flatness of every wall (engine evaluation on the raw mesh, else the cloud fit) and its
    # occupancy image. The band follows the wall's real roughness.
    walls_out, results, room_walls, all_open, all_gaps, draw_gaps, qa = [], {}, [], [], [], [], []
    rms_of, src_of = [], []
    for w, (a, b), f in zip(lwalls, segs, fits):
        if w["id"] in scale["wall_rms"]:
            rms_of.append(scale["wall_rms"][w["id"]])
            src_of.append("raw fused mesh")
        elif f is not None:
            rms_of.append(f["stats"]["rms"])
            src_of.append("dense cloud fit")
        else:
            rms_of.append(None)
            src_of.append(None)
        band = float(np.clip(2.5 * (rms_of[-1] or 0.05), MESH_BAND, MAX_BAND))
        results[w["id"]] = wall_survey.survey_wall(w["id"], a, b, H, Pm, band, obstacles, rms_of[-1] or 0.05)

    def sig_perp(j, corner):
        """Position uncertainty of wall j at a corner: fit error of its line + alignment residual."""
        f, rms = fits[j], rms_of[j]
        if rms is None:
            return FREE_END_SIGMA
        if f is not None:
            s = wall_survey.position_sigma(dict(f["stats"], rms=rms), f["line"].along(corner))
        else:
            aj, bj = segs[j]
            n_ind = max(float(np.linalg.norm(bj - aj)) * H * results[lwalls[j]["id"]]["coverage"] / CORR_CELL ** 2, 1.0)
            s = rms / np.sqrt(n_ind)
        return float(np.hypot(s, align))

    features = lay.get("doors_and_openings", [])
    n_open = 0
    for i, (w, (a, b), f) in enumerate(zip(lwalls, segs, fits)):
        L = float(np.linalg.norm(b - a))
        u = (b - a) / L
        rms = rms_of[i]
        res = results[w["id"]]
        ends = []
        for end in (a, b):
            j = _corner_neighbour(i, end, segs)
            ends.append({"corner_with": lwalls[j]["id"] if j is not None else None,
                         "sigma_m": sig_perp(j, end) if j is not None else FREE_END_SIGMA})
        s_shape = float(np.sqrt(sum(e["sigma_m"] ** 2 for e in ends)))
        s_total = float(np.hypot(s_shape, k_scale * L))
        wo = {"id": w["id"], "axis": w["axis"], "a": (a * factor).round(3).tolist(), "b": (b * factor).round(3).tolist(),
              "length_m": round(L * factor, 3), "sigma_shape_m": round(s_shape * factor, 3),
              "sigma_m": round(s_total * factor, 3), "measured": rms is not None,
              "flatness_rms_m": round(rms * factor, 4) if rms is not None else None, "flatness_source": src_of[i],
              "angle_from_plan_deg": round(f["angle_deg"], 2) if f else None,
              "offset_from_plan_m": round(f["offset_m"] * factor, 3) if f else None,
              "coverage": round(res["coverage"], 3),
              "ends": [{"corner_with": e["corner_with"], "sigma_m": round(e["sigma_m"], 3)} for e in ends]}
        walls_out.append(wo)
        room_walls.append({"id": w["id"], "length": L, "coverage": res["coverage"]})

        # --- openings: geometry candidates vs the layout's doors / openings on this wall
        lay_feats = [(fe, *_feature_range(fe, a, u)) for fe in features if fe.get("wall") == w["id"]]
        used = set()
        for op in res["openings"]:
            op["id"] = f"g{n_open}"
            n_open += 1
            o0, o1 = op["offset"], op["offset"] + op["width"]
            match = None
            for k, (fe, t0, t1) in enumerate(lay_feats):
                if min(o1, t1) - max(o0, t0) > 0.3:
                    match = k
                    used.add(k)
                    break
            conf = "high" if (match is not None or op["see_through"] > 0.2) else "low"
            rec = {"id": op["id"], "type": op["type"], "wall": w["id"], "offset_m": round(o0 * factor, 3),
                   "width_m": round(op["width"] * factor, 3), "sill_m": round(op["sill"] * factor, 3),
                   "height_m": round(op["height"] * factor, 3),
                   "sigma_m": round(float(np.hypot(op["sigma"], k_scale * op["width"])) * factor, 3),
                   "state": op["state"], "see_through": op["see_through"], "confidence": conf,
                   "in_layout": match is not None}
            if match is not None:
                fe = lay_feats[match][0]
                rec["layout_type"] = fe.get("type")
                rec["layout_width_m"] = round(float(fe.get("width_m", 0.0)) * factor, 3)
            all_open.append(rec)
        for k, (fe, t0, t1) in enumerate(lay_feats):
            # a closed door is a surface, not a hole: geometry cannot confirm or deny it
            if k not in used and fe.get("type") != "door":
                qa.append({"severity": "info", "code": "LAYOUT_OPENING_NOT_IN_GEOMETRY", "action": "check",
                           "message": f"The plan's {fe.get('type', 'opening')} on {w['id']} "
                                      f"({t0 * factor:.2f}-{t1 * factor:.2f} m along it) "
                                      "is not a clean rectangular hole in the wall geometry (its edges were not "
                                      "fully filmed): confirm its size on site.",
                           "target": {"wall": w["id"], "from": round(t0 * factor, 2), "to": round(t1 * factor, 2)}})

        # --- coverage gaps (largest first), reasons re-labelled with the object names
        gaps = sorted((g for g in res["gaps"] if g["area_m2"] >= MIN_GAP_M2), key=lambda g: -g["area_m2"])
        for g in gaps[:MAX_GAPS_PER_WALL]:
            draw_gaps.append(g)                       # model metres, for the wall image
            g = dict(g, **{k: round(g[k] * factor, 3) for k in ("from", "to", "y_from", "y_to")},
                     area_m2=round(g["area_m2"] * factor ** 2, 3))
            where = (f"about {g['area_m2']:.1f} m2 within {g['from']:.2f}-{g['to']:.2f} m along {w['id']}, "
                     f"{g['y_from']:.2f}-{g['y_to']:.2f} m high")
            if g["reason"].startswith("occluded"):
                o = objs[int(g["reason"].split()[-1][1:])]
                g["reason"] = f"hidden behind {o.get('label', 'object')} ({o['id']})"
                qa.append({"severity": "info", "code": "WALL_OCCLUDED", "action": "ok",
                           "message": f"{w['id']} is {g['reason']}: {where}; film it from the side if that wall matters.",
                           "target": {"wall": w["id"], "from": g["from"], "to": g["to"]}})
            elif g["reason"] == "low density":
                qa.append({"severity": "warn", "code": "WALL_LOW_DENSITY", "action": "refilm",
                           "message": f"{w['id']} is only patchily reconstructed: {where}; film that part again slowly from 1-2 m.",
                           "target": {"wall": w["id"], "from": g["from"], "to": g["to"]}})
            else:
                qa.append({"severity": "warn", "code": "WALL_GAP", "action": "refilm",
                           "message": f"{w['id']} has no reconstructed surface: {where}; film it again.",
                           "target": {"wall": w["id"], "from": g["from"], "to": g["to"]}})
            all_gaps.append(g)

        # --- per-wall findings
        if rms is None:
            qa.append({"severity": "warn", "code": "WALL_NOT_MEASURED", "action": "refilm",
                       "message": f"{w['id']} ({L * factor:.2f} m) has too few depth points to measure; its position "
                                  "comes from the fused model only. Film it straight-on from 1-2 m.",
                       "target": {"wall": w["id"]}})
        elif rms > 0.06:
            qa.append({"severity": "warn", "code": "WALL_ROUGH", "action": "refilm",
                       "message": f"{w['id']}: the measured surface is {rms * factor * 100:.1f} cm (RMS) away from a "
                                  "flat wall - doubled or bent geometry; its position is less reliable.",
                       "target": {"wall": w["id"]}})
        if f is not None and f["angle_deg"] > 3.0 and L > 1.0:
            qa.append({"severity": "warn", "code": "WALL_NOT_SQUARE", "action": "check",
                       "message": f"{w['id']} measures {f['angle_deg']:.1f} deg off the straight wall the plan draws "
                                  f"({abs(np.tan(np.radians(f['angle_deg'])) * L) * factor * 100:.0f} cm over its length): "
                                  "an angled wall, or drift along the walk.",
                       "target": {"wall": w["id"]}})
        if res["coverage"] < 0.6:
            qa.append({"severity": "warn", "code": "WALL_LOW_COVERAGE", "action": "refilm",
                       "message": f"Only {res['coverage'] * 100:.0f}% of {w['id']} has reconstructed surface; sweep it top to bottom.",
                       "target": {"wall": w["id"]}})

    # --- corners: both walls should have surface in their last 30 cm
    k = max(int(0.3 / wall_survey.CELL), 1)
    seen_pairs = set()
    for i, wo in enumerate(walls_out):
        for e_idx, e in enumerate(wo["ends"]):
            if e["corner_with"] is None or (e["corner_with"], wo["id"]) in seen_pairs:
                continue
            seen_pairs.add((wo["id"], e["corner_with"]))
            end = segs[i][e_idx]
            fr = []
            for wid in (wo["id"], e["corner_with"]):
                j = next(n for n, w in enumerate(lwalls) if w["id"] == wid)
                img = results[wid]["image"]
                near_a = np.linalg.norm(segs[j][0] - end) < np.linalg.norm(segs[j][1] - end)
                strip = img[2:max(img.shape[0] - 2, 3), :k] if near_a else img[2:max(img.shape[0] - 2, 3), -k:]
                fr.append(float((strip > 0).mean()) if strip.size else 0.0)
            if min(fr) < 0.15:
                qa.append({"severity": "warn", "code": "CORNER_UNSEEN", "action": "refilm",
                           "message": f"The corner between {wo['id']} and {e['corner_with']} is barely reconstructed "
                                      f"({min(fr) * 100:.0f}% of the last 30 cm); point the camera into that corner.",
                           "target": {"corner": [wo["id"], e["corner_with"]],
                                      "xz": (end * factor).round(2).tolist()}})

    # --- geometry openings the plan does not have (only the well-supported ones)
    for op in all_open:
        if not op["in_layout"] and op["confidence"] == "high":
            qa.append({"severity": "info", "code": "OPENING_NOT_IN_LAYOUT", "action": "check",
                       "message": f"Geometry shows a {op['type']} on {op['wall']} ({op['width_m']:.2f} m wide, "
                                  f"{op['offset_m']:.2f} m along it, seen through) that the plan does not draw.",
                       "target": {"wall": op["wall"], "from": op["offset_m"], "to": round(op["offset_m"] + op["width_m"], 3)}})

    # --- ceiling height
    xs = np.array([p for s in segs for p in s])
    lo, hi = xs.min(0), xs.max(0)
    fl, ce = _plane_height(Pd, 0.0, lo, hi), _plane_height(Pd, H, lo, hi)
    ceiling = {"layout_m": round(H * factor, 3), "observed": ce is not None}
    if ce is not None:
        hval = ce[0] - (fl[0] if fl else 0.0)
        sig = np.sqrt((ce[1] ** 2) / max(ce[2], 1) + ((fl[1] ** 2) / max(fl[2], 1) if fl else 0.0) + align ** 2
                      + (k_scale * hval) ** 2)
        ceiling.update(measured_m=round(hval * factor, 3), sigma_m=round(float(sig) * factor, 3),
                       flatness_rms_m=round(ce[1] * factor, 4))
        if abs(hval - H) > 0.08:
            qa.append({"severity": "info", "code": "CEILING_MISMATCH", "action": "check",
                       "message": f"The dense depth (keyframes only) puts the ceiling at {hval * factor:.2f} m, "
                                  f"the plan at {H * factor:.2f} m.",
                       "target": {"surface": "ceiling"}})
    else:
        qa.append({"severity": "warn", "code": "NO_CEILING", "action": "refilm",
                   "message": "Too little of the ceiling was filmed to measure its height; tilt the camera up and sweep it once.",
                   "target": {"surface": "ceiling"}})

    if scale["kind"] == "assumed":
        qa.insert(0, {"severity": "warn", "code": "SCALE_ASSUMED", "action": "calibrate",
                      "message": f"Scale comes from an assumed camera height, so every length may be off by about "
                                 f"{k_scale * 100:.0f}% (the +/- values include this). Record phone AR poses with the "
                                 "video, or give one tape-measured wall with --reference.",
                      "target": {}})
    if not any(q["action"] not in ("ok",) for q in qa):
        qa.append({"severity": "info", "code": "OK", "action": "ok", "target": {},
                   "message": "Every wall is measured, covered and consistent with the plan."})
    order = {"error": 0, "warn": 1, "info": 2}
    qa.sort(key=lambda q: order.get(q["severity"], 3))

    out = slam / OUT_DIR
    out.mkdir(exist_ok=True)
    # wall elevation images (gaps / openings in model metres, before any reference factor)
    drawn = [{"id": o["id"], "wall": o["wall"], "offset": o["offset_m"] / factor, "width": o["width_m"] / factor,
              "sill": o["sill_m"] / factor, "height": o["height_m"] / factor} for o in all_open]
    files = wall_survey.save_wall_images(room_walls, results, draw_gaps, drawn, out)
    for wo in walls_out:
        wo["image"] = files.get(wo["id"])

    wall_area = sum(w["length"] for w in room_walls)
    M = {"version": 1, "generator": "room_measure (wall survey on the 3D engine's layout)",
         "opencv": cv2.__version__, "slam_dir": str(slam), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "units": "metres, model frame of layout.json" + (" x reference factor" if ref_out else ""),
         "scale": {"source": scale["source"] if not ref_out else f"tape-measured reference ({ref_out['wall']})",
                   "relative_sigma": k_scale, "reference": ref_out},
         "assumptions": {"independent_sample_cell_m": CORR_CELL, "alignment_sigma_m": round(align, 4),
                         "alignment_sigma_source": "run evaluation" if scale["align_sigma"] else "default",
                         "free_end_sigma_m": FREE_END_SIGMA, "scale_relative_sigma": k_scale,
                         "note": "sigma values are predicted 1-sigma uncertainties, not measured errors"},
         "ceiling": ceiling, "walls": walls_out, "openings": all_open, "gaps": all_gaps,
         "coverage": {"walls": round(sum(w["coverage"] * w["length"] for w in room_walls) / max(wall_area, 1e-9), 3)},
         "qa": qa, "runtime_s": round(time.perf_counter() - t_start, 1)}
    (out / "measurements.json").write_text(json.dumps(M, indent=2, default=float), encoding="utf-8")
    (out / "measurements.md").write_text("\n".join(to_markdown(M, heading="# Room measurements")) + "\n", encoding="utf-8")
    log(f"  measurements: {len(walls_out)} walls, {len(all_open)} opening candidates, "
        f"{sum(q['severity'] == 'warn' for q in qa)} warnings in {M['runtime_s']} s -> {out}")
    return M


def to_markdown(M: dict | None, heading: str = "## Room measurements") -> list[str]:
    """Markdown lines for measurements.md / the walkthrough summary ([] when there is nothing)."""
    if not M:
        return []
    s = M["scale"]
    md = [heading, "",
          f"Scale: {s['source']} (about +/-{s['relative_sigma'] * 100:.1f}% on every length). "
          "The +/- values are predicted 1-sigma uncertainties, not measured errors.", ""]
    c = M["ceiling"]
    if c.get("measured_m") is not None:
        md += [f"Ceiling height: **{c['measured_m']:.2f} m +/- {c['sigma_m'] * 100:.0f} cm** (plan: {c['layout_m']:.2f} m)", ""]
    md += ["| Wall | Length (m) | +/- shape (cm) | +/- incl. scale (cm) | Flatness RMS (cm) | Off plan (deg) | Covered |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for w in M["walls"]:
        fl = f"{w['flatness_rms_m'] * 100:.1f}" if w["measured"] else "not measured"
        an = f"{w['angle_from_plan_deg']:.1f}" if w["angle_from_plan_deg"] is not None else "-"
        md.append(f"| {w['id']} | {w['length_m']:.2f} | {w['sigma_shape_m'] * 100:.1f} | {w['sigma_m'] * 100:.0f} | "
                  f"{fl} | {an} | {w['coverage'] * 100:.0f}% |")
    if M["openings"]:
        md += ["", "| Opening (from geometry) | Wall | Width (m) | Height (m) | Sill (m) | +/- (cm) | Confidence | In plan |",
               "|---|---|---:|---:|---:|---:|---|---|"]
        for o in M["openings"]:
            md.append(f"| {o['id']} {o['type']} ({o['state']}) | {o['wall']} | {o['width_m']:.2f} | {o['height_m']:.2f} | "
                      f"{o['sill_m']:.2f} | {o['sigma_m'] * 100:.0f} | {o['confidence']} | "
                      f"{'yes (' + str(o.get('layout_type')) + ')' if o['in_layout'] else 'no'} |")
    md += ["", "Measurement checks:", ""]
    md += [f"- **{q['severity']}** `{q['code']}` {q['message']}" for q in M["qa"]]
    return md


def summary(M: dict) -> dict:
    """Compact form for walkthrough.json."""
    return {"scale": M["scale"], "ceiling": M["ceiling"], "coverage": M["coverage"],
            "walls": [{k: w[k] for k in ("id", "length_m", "sigma_shape_m", "sigma_m", "flatness_rms_m",
                                         "angle_from_plan_deg", "coverage", "measured")} for w in M["walls"]],
            "openings": M["openings"], "qa": M["qa"], "assumptions": M["assumptions"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Measurement audit of a finished 3D engine run")
    ap.add_argument("--slam-dir", required=True)
    ap.add_argument("--reference", default=None, metavar="WALL=METRES",
                    help="one tape-measured wall, e.g. wall_01=4.20: reported lengths are rescaled to it")
    a = ap.parse_args(argv)
    ref = None
    if a.reference:
        wid, val = a.reference.split("=", 1)
        ref = {wid.strip(): float(val)}
    try:
        M = measure_run(a.slam_dir, ref)
    except MeasureUnavailable as e:
        raise SystemExit(f"cannot measure this run: {e}")
    print("\n".join(to_markdown(M, heading="# Room measurements")))


if __name__ == "__main__":
    main()
