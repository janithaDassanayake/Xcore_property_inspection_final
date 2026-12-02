"""Walkthrough (video + 3D map + coverage) endpoints. The heavy work runs in
scripts/inspect_walkthrough.py as a subprocess (it runs the 3D engine, then the Gemini inspection)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from backend.config.settings import get_settings
from backend.services import walk_progress
from backend.services.gpu_service import get_arbiter, slam_lock

router = APIRouter(prefix="/api/v1", tags=["walkthroughs"])
ROOT = Path(__file__).resolve().parents[2]
WALK = Path(get_settings().data_dir) / "walkthrough"
UPLOADS = Path(get_settings().data_dir) / "uploads"
_jobs: dict[str, dict] = {}


@router.get("/walkthroughs")
def list_walkthroughs():
    out = []
    for p in sorted(WALK.glob("*/walkthrough.json")):
        try:
            w = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        r = w.get("risk") or {}
        dg = w.get("defect_grade") or {}
        out.append({"name": w["name"], "url": f"/walkthroughs/{w['name']}/", "duration_s": w["duration_s"],
                    "findings": len(w["findings"]), "coverage": w["coverage"]["overall"],
                    "rooms": [r["name"] for r in w["rooms"]], "grade": dg.get("grade") or r.get("grade"), "grade_label": dg.get("label") or r.get("grade_label"),
                    "risk_level": r.get("risk_level"), "decision": r.get("decision"),
                    "mode": w.get("mode", "advanced"), "complete": w.get("complete"),
                    "gaps": len(w.get("gaps") or []), "scale_source": w.get("scale_source")})
    for name, j in _jobs.items():
        if j["status"] != "done":
            out.append({"name": name, "status": j["status"], "log": f"/api/v1/walkthrough/{name}/log"})
    return out


@router.post("/walkthrough")
async def create_walkthrough(request: Request, video: UploadFile = File(...), property_id: str = Form(""),
                             slam_args: str = Form(""), mode: str = Form("advanced"),
                             phone_poses: UploadFile | None = File(None)):
    """Upload a walkthrough video. Runs the 3D engine (GPU) + AI inspection in the background;
    poll GET /api/v1/walkthroughs or the log.
    mode=lite: faster, lighter 3D build (3 cm, 1 alignment pass, no preview videos).
    mode=advanced: full-detail 3D + preview videos. Both use the same AI models.
    mode=check: coverage check only (no AI): coverage map + "film again" list in a few minutes.
    phone_poses: optional ARKit / ARCore poses JSON recorded with the video (engine3d/v1prod/phone.py):
    measured metric scale + an independent pose check per frame."""
    mode = mode.strip().lower()
    mode = mode if mode in ("lite", "check") else "advanced"
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(video.filename or "walkthrough.mp4").stem)[:55] or "walkthrough"
    if mode in ("lite", "check"):
        name += "_" + mode       # keeps Check, Lite and Advanced runs of the same video side by side
    if name in _jobs and _jobs[name]["status"] == "running":
        raise HTTPException(409, "a walkthrough with this name is already running")
    raw_poses = None
    if phone_poses is not None and phone_poses.filename:     # validate before anything is written
        raw_poses = await phone_poses.read()
        try:
            n_ph = len(json.loads(raw_poses)["frames"])
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"phone_poses is not a valid poses JSON: {e}") from e
        if n_ph < 2:
            raise HTTPException(400, "phone_poses needs at least 2 frames")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / f"{name}{Path(video.filename or '.mp4').suffix or '.mp4'}"
    path.write_bytes(await video.read())
    log = UPLOADS / f"{name}.log"
    cmd = [sys.executable, str(ROOT / "scripts" / "inspect_walkthrough.py"), "--video", str(path), "--run-slam",
           "--name", name, "--mode", mode]
    if property_id:
        cmd += ["--property", property_id]
    if slam_args:
        cmd += ["--slam-args", slam_args]
    if raw_poses is not None:
        pp = UPLOADS / f"{name}_phone_poses.json"
        pp.write_bytes(raw_poses)
        cmd += ["--phone-poses", str(pp)]
    job = {"status": "running", "started": time.time(), "seen": {}, "counts": {"check": int(mode == "check")}, "mode": mode}
    try:   # SLAM samples 1 of every 3 frames: early ETA before the log reports the frame count
        import cv2
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if n > 0:
            job["counts"]["frames_est"] = max(1, n // 3)
    except Exception:  # noqa: BLE001
        pass

    def track():   # timestamps each step marker even when no browser is polling
        while job["status"] == "running":
            if log.exists():
                walk_progress.scan(log.read_text(encoding="utf-8", errors="replace").splitlines(),
                                   job["seen"], job["counts"])
            time.sleep(2)

    def work():
        with open(log, "w", encoding="utf-8") as fh:
            fh.write("[queued] waiting for the GPU (one 3D reconstruction at a time)\n")
        arb = get_arbiter()
        with slam_lock, arb.lock:            # one 3D job per GPU; API inspections wait meanwhile
            arb.release_all()                # free the server's PaliGemma 2 / Gemma VRAM for Depth Anything 3
            with open(log, "a", encoding="utf-8") as fh:
                r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, env=os.environ.copy())
        if log.exists():
            walk_progress.scan(log.read_text(encoding="utf-8", errors="replace").splitlines(), job["seen"], job["counts"])
        job["status"] = "done" if r.returncode == 0 else "failed"

    _jobs[name] = job
    threading.Thread(target=work, daemon=True).start()
    threading.Thread(target=track, daemon=True).start()
    return {"name": name, "mode": mode, "status": "running", "log": f"/api/v1/walkthrough/{name}/log", "view": f"/walkthroughs/{name}/"}


@router.delete("/walkthrough/{name}")
def delete_walkthrough(request: Request, name: str):
    """Delete a walkthrough: its results page, the inspections of its keyframes, the uploaded video + log and
    the 3D build made for it (data/slam/<name>). Not while it is being processed."""
    from backend.services.storage import remove_tree
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise HTTPException(404)
    if _jobs.get(name, {}).get("status") == "running":
        raise HTTPException(409, "this walkthrough is still being processed - delete it when it has finished")
    s = get_settings()
    out, slam = WALK / name, Path(s.slam_work_dir or Path(s.data_dir) / "slam") / name
    files = [p for p in UPLOADS.glob(f"{name}.*")] + [p for p in UPLOADS.glob(f"{name}_phone_poses.json")] \
        if UPLOADS.exists() else []
    if not (out.is_dir() or slam.exists() or files or name in _jobs):
        raise HTTPException(404, "walkthrough not found")
    store = request.app.state.pipeline.store
    removed = {"inspections": 0, "results": False, "model_3d": False, "upload_files": 0}
    try:
        wj = out / "walkthrough.json"
        if wj.exists():       # the keyframe inspections belong to this walkthrough
            try:
                for k in json.loads(wj.read_text(encoding="utf-8")).get("keyframes", []):
                    try:
                        removed["inspections"] += int(store.delete(str(k.get("inspection_id", ""))))
                    except KeyError:
                        pass
            except ValueError:
                pass
        if out.is_dir():
            remove_tree(out)
            removed["results"] = True
        if slam.exists():
            remove_tree(slam)
            removed["model_3d"] = True
        for p in files:
            p.unlink(missing_ok=True)
            removed["upload_files"] += 1
    except OSError as e:
        raise HTTPException(500, f"could not delete everything: {e}") from e
    _jobs.pop(name, None)
    return {"deleted": name, **removed}


@router.get("/walkthrough/{name}/log")
def walkthrough_log(name: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise HTTPException(404)
    p = UPLOADS / f"{name}.log"
    if not p.exists():
        raise HTTPException(404, "no log")
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    j = _jobs.get(name, {})
    prog = walk_progress.estimate(j["seen"], j["counts"], j["started"]) if "started" in j else None
    return {"status": j.get("status", "unknown"), "tail": lines[-40:], "progress": prog}
