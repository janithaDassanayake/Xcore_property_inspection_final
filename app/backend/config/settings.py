"""Runtime settings. Every field can be overridden with an env var PI_<FIELD>
(e.g. PI_GEMINI_MODEL=gemini-3.8-flash, PI_GCS_BUCKET=my-bucket, PI_MOCK_MODELS=1)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_WIN = sys.platform == "win32"
ENV_FILE = ROOT / ".env"

# Bundled weights (Depth Anything 3) live in weights/huggingface: use them offline. Subprocesses
# (walkthrough script, 3D engine) inherit these variables.
_HF = ROOT / "weights" / "huggingface"
if _HF.exists():
    os.environ.setdefault("HF_HOME", str(_HF))
    if any((_HF / "hub").glob("models--depth-anything--DA3-*")):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


def save_env_value(key: str, value: str, path: Path = ENV_FILE) -> None:
    """Set KEY=value in the local .env (created from .env.example if missing); empty value clears it."""
    if not path.exists():
        ex = ROOT / ".env.example"
        path.write_text(ex.read_text(encoding="utf-8") if ex.exists() else "", encoding="utf-8")
    lines = path.read_text(encoding="utf-8").splitlines()
    out, done = [], False
    for line in lines:
        if line.split("=", 1)[0].strip() == key and not line.lstrip().startswith("#"):
            if not done:
                out.append(f"{key}={value}")
                done = True
            continue
        out.append(line)
    if not done:
        out.append(f"{key}={value}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    if value:
        os.environ[key] = value
    else:
        os.environ.pop(key, None)


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines) for local runs; real env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class Settings:
    # --- paths
    data_dir: str = str(ROOT / "data")
    taxonomy_path: str = str(ROOT / "backend" / "config" / "defect_classes.yaml")
    risk_rules_path: str = str(ROOT / "backend" / "config" / "risk_rules.yaml")

    # --- Model roles (hybrid default):
    #   scene      Gemini           room + components -> which defects to look for (24/24 components in the pilot)
    #   localizer  PaliGemma 2      (local GPU) -> candidate boxes
    #   verifier   Gemma 4 E4B      (local GPU, llama.cpp llama-server) -> crop verification + rule engine
    #   validator  off by default   optional Gemini second opinion (PI_VALIDATE_BACKEND=gemini): agree -> DETECTED,
    #                               disagree -> NEEDS_REVIEW
    #   text       Gemini           documentation, summaries, assistant
    scene_backend: str = "gemini"         # gemini | gemma | mock
    locate_backend: str = "paligemma"     # paligemma | gemini | mock;
    #                                       join with "+" to use several: paligemma+gemini
    detector_score: float = 0.5           # detector boxes below this are dropped
    detector_keep_score: float = 0.8      # a detector box at or above this stays as NEEDS_REVIEW when the verifier
    #                                       rejects it (0 = off: rejected boxes are dropped like any other)
    detector_max_boxes: int = 8           # per image
    # PaliGemma 2 (locate_backend=paligemma); runs as a worker process with
    # the Python environment of its own folder - see backend/services/paligemma_service.py
    paligemma_dir: str = ""               # "" = ../detector (next to this app)
    paligemma_python: str = ""            # "" = <paligemma_dir>/venv/Scripts/python.exe
    paligemma_adapter: str = "paligemma2_grades"   # folder in <paligemma_dir>/models
    paligemma_hf_home: str = ""           # "" = <paligemma_dir>/hf_cache when it exists (the bundled base model),
    #                                       else the user's default Hugging Face cache
    paligemma_score: float = 0.7         # boxes below this are dropped
    verify_backend: str = "gemma"         # gemma | gemini | mock
    validate_backend: str = "off"         # off | gemini | mock
    vlm_backend: str = "gemini"           # backend for documentation / assistant text (gemini | mock)
    auto_analysis: bool = True            # Gemini analysis (summary, causes, action plan) after every photo / walkthrough

    # --- Gemini (Vertex AI on Cloud Run; AI Studio key locally)
    # Auth: PI_GEMINI_API_KEY / GEMINI_API_KEY / GOOGLE_API_KEY, or PI_GEMINI_VERTEX=1 + PI_GCP_PROJECT.
    gemini_model: str = "gemini-3.8-flash"
    gemini_api_key: str = ""
    gemini_vertex: bool = False
    gemini_max_boxes: int = 20            # only when locate_backend=gemini
    gemini_parallel: int = 6              # concurrent Gemini calls per image
    verify_strict: bool = False           # strict prompt for the verifier (on automatically when verifier=gemini)
    gcp_project: str = ""
    gcp_location: str = "global"

    # --- local models (bundled in models/ and bin/)
    models_dir: str = str(ROOT / "models")
    bin_dir: str = str(ROOT / "bin")
    # Long side of the shrunk copy sent to a localizer that does not take the full-resolution image (Gemini).
    locate_max_side: int = 1024
    gemma_gguf: str = ""                  # "" = <models_dir>/gemma4/gemma-4-E4B-it-Q4_0.gguf
    gemma_mmproj: str = ""                # "" = <models_dir>/gemma4/mmproj-gemma-4-E4B-it-Q8_0.gguf
    gemma_gpu_layers: int = 99
    llama_server: str = ""                # "" = <bin_dir>/llama.cpp/llama-server[.exe]
    llama_port: int = 8089
    llama_ctx: int = 8192
    llama_image_max_tokens: int = 1024
    # "swap" = one local model on the GPU at a time (6-8 GB cards); "coexist" = both stay loaded (L4 24 GB)
    gpu_residency: str = "swap"
    vlm_scene_max_pixels: int = 1024 * 32 * 32
    vlm_crop_max_pixels: int = 512 * 32 * 32
    vlm_context_max_pixels: int = 256 * 32 * 32
    vlm_max_new_tokens: int = 384

    # --- pipeline
    crop_padding: float = 0.3             # fraction of box size added on each side (box is outlined in the crop)
    crop_min_side: int = 96               # px, crops are grown to at least this
    max_candidates: int = 16              # verified per image (cost bound)
    max_box_area_frac: float = 0.85       # larger boxes = "whole component", flagged
    min_box_side: int = 6
    nms_iou: float = 0.5
    tiled: str = "off"                    # off | on | auto (auto: long side > tile_auto_min_side)
    tile_size: int = 1024
    tile_overlap: float = 0.2
    tile_auto_min_side: int = 2600
    specialist: bool = True               # classical-CV line evidence (advisory only)
    verify_context: bool = False          # also send the whole scene with the box drawn

    # --- 3D engine (video walkthroughs): Depth Anything 3 + SLAM, runs in this same environment
    da3_model: str = "DA3-BASE"           # DA3-SMALL (fastest) | DA3-BASE (default, Apache-2.0)
    slam_fps: float = 10.0
    slam_max_frames: int = 600
    slam_extra_args: str = ""             # extra engine3d/run_production.py flags
    splat_enabled: bool = True            # Advanced walkthroughs: photoreal Gaussian splat (needs splat/venv)
    splat_iters: int = 15000              # ~15 min on a 6 GB laptop GPU
    slam_work_dir: str = ""               # heavy 3D engine work files ("" = <data_dir>/slam; Cloud Run: /tmp/slam)
    measure_enabled: bool = True          # Lite / Advanced: measurement audit of the finished 3D run (add-on, ~20 s,
    #                                       backend/spatial/room_measure.py; only adds <run>/11_measurements/)

    # --- risk / valuation (insurance, mortgage, real estate)
    currency: str = "USD"
    cost_multiplier: float = 1.0          # regional labour/material index applied to the repair-cost table

    # --- Google Cloud integrations (all optional; empty = off, local files only)
    gcs_bucket: str = ""                  # archive every inspection / walkthrough to gs://<bucket>/
    bq_dataset: str = ""                  # stream risk rows to BigQuery <project>.<dataset>.inspections
    pubsub_topic: str = ""                # publish "inspection.completed" events
    api_key: str = ""                     # if set, /api/* requires header X-API-Key (simple demo auth)

    mock_models: bool = False

    @classmethod
    def load(cls) -> "Settings":
        _load_dotenv()
        s = cls()
        for f in fields(cls):
            v = os.environ.get("PI_" + f.name.upper())
            if v is None:
                continue
            cur = getattr(s, f.name)
            if isinstance(cur, bool):
                setattr(s, f.name, v.strip().lower() in ("1", "true", "yes", "on"))
            elif isinstance(cur, int):
                setattr(s, f.name, int(v))
            elif isinstance(cur, float):
                setattr(s, f.name, float(v))
            else:
                setattr(s, f.name, v)
        if not s.gcp_project:
            s.gcp_project = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        m, bdir = Path(s.models_dir), Path(s.bin_dir)
        s.gemma_gguf = s.gemma_gguf or str(m / "gemma4" / "gemma-4-E4B-it-Q4_0.gguf")
        s.gemma_mmproj = s.gemma_mmproj or str(m / "gemma4" / "mmproj-gemma-4-E4B-it-Q8_0.gguf")
        s.llama_server = s.llama_server or str(bdir / "llama.cpp" / ("llama-server.exe" if _WIN else "llama-server"))
        if s.verify_backend == "gemini":
            s.verify_strict = True
        if s.mock_models:
            s.locate_backend = s.vlm_backend = s.scene_backend = s.verify_backend = "mock"
            s.validate_backend = "mock"
        return s

    @property
    def outputs_dir(self) -> Path:
        return Path(self.data_dir) / "outputs"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.load()
    return _settings
