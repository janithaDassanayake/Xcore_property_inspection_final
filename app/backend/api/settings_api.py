"""Settings page: Gemini API key + model (stored in the local .env, never sent anywhere but Google).
Only accepted from this PC (127.0.0.1) so a shared network cannot change the key."""
from __future__ import annotations

import os
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.config.settings import ENV_FILE, get_settings, save_env_value
from backend.services.vlm_service import GeminiVLM

router = APIRouter(prefix="/api/v1")
LOCAL = {"127.0.0.1", "::1", "localhost", "testclient"}


def _local_only(request: Request) -> None:
    if (request.client.host if request.client else "") not in LOCAL:
        raise HTTPException(403, "Settings can only be changed on the PC that runs the app.")


def _key() -> str:
    s = get_settings()
    return s.gemini_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


def _mask(k: str) -> str:
    return f"{k[:4]}…{k[-4:]}" if len(k) > 12 else ("set" if k else "")


@router.get("/settings")
def get_app_settings():
    s = get_settings()
    k = _key()
    return {"gemini": {"configured": bool(k) or s.gemini_vertex, "key_hint": _mask(k), "vertex": s.gemini_vertex,
                       "model": s.gemini_model, "env_file": str(ENV_FILE)},
            "models": {"scene": s.scene_backend, "locate": s.locate_backend, "verify": s.verify_backend,
                       "second_opinion": s.validate_backend, "text": s.vlm_backend},
            "engine3d": {"da3_model": s.da3_model, "fps": s.slam_fps, "max_frames": s.slam_max_frames},
            "gpu_residency": s.gpu_residency, "mock": s.mock_models}


class GeminiCfg(BaseModel):
    api_key: Optional[str] = None      # None = keep, "" = remove
    model: Optional[str] = None


@router.post("/settings/gemini")
def set_gemini(request: Request, body: GeminiCfg):
    _local_only(request)
    s = get_settings()
    if body.api_key is not None:
        k = body.api_key.strip()
        if k and (len(k) < 20 or any(c.isspace() for c in k)):
            raise HTTPException(400, "That does not look like a Gemini API key.")
        save_env_value("PI_GEMINI_API_KEY", k)
        s.gemini_api_key = k
    if body.model:
        m = body.model.strip()
        if not m.startswith("gemini"):
            raise HTTPException(400, "Model name must start with 'gemini'.")
        save_env_value("PI_GEMINI_MODEL", m)
        s.gemini_model = m
    GeminiVLM.reset_clients()
    return get_app_settings()


@router.post("/settings/gemini/test")
def test_gemini(request: Request):
    """One tiny Gemini call to prove the key + model work."""
    _local_only(request)
    s = get_settings()
    if s.mock_models:
        return {"ok": True, "model": s.gemini_model, "reply": "mock"}
    try:
        reply = GeminiVLM(s).text("Reply with the single word OK.", max_tokens=16)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"{type(e).__name__}: {e}"[:400]) from e
    return {"ok": True, "model": s.gemini_model, "reply": (reply or "").strip()[:40]}
