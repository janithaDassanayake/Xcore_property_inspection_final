"""PaliGemma 2 (Google) as a localizer backend: PI_LOCATE_BACKEND=paligemma
(or joined with another one: paligemma+gemini).

The model lives in its own folder with its own Python environment (transformers + a newer PyTorch than this
app uses): ../detector. This class starts that folder's `paligemma_worker.py` as a
separate process and sends it one image at a time (JSON lines over stdin / stdout). Stopping the process is
what frees the GPU, so with PI_GPU_RESIDENCY=swap it is stopped before Gemma loads and started again on the
next localization (about 20 s).

It works on the full-resolution image (it tiles it itself), ignores the phrases
(its classes are listed in its detector.json) and reports a score per box, so its boxes get the same
treatment from the verifier and the rule engine.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from backend.config.settings import ROOT, Settings
from backend.services.gpu_service import get_arbiter
from backend.services.locate_service import Localizer, RawBox

log = logging.getLogger(__name__)


def paligemma_dir(s: Settings) -> Path:
    return Path(s.paligemma_dir) if s.paligemma_dir else ROOT.parent / "detector"


class PaliGemmaDetector(Localizer):
    name = "paligemma"
    label = "PaliGemma 2"
    worker = "paligemma_worker.py"
    full_res = True
    single_call = True

    def _config(self, s: Settings) -> tuple[Path, str, str, float]:
        """(folder of the model's own environment, its python ("" = venv in that folder), model folder name, score)"""
        return paligemma_dir(s), s.paligemma_python, s.paligemma_adapter, s.paligemma_score

    def __init__(self, s: Settings):
        self.s = s
        self.dir, python, self.model_folder, self.score = self._config(s)
        self.python = Path(python) if python else self.dir / "venv" / "Scripts" / "python.exe"
        self.adapter = self.dir / "models" / self.model_folder
        meta_path = self.adapter / "detector.json"
        if not (self.python.exists() and (self.dir / self.worker).exists() and meta_path.exists()):
            raise RuntimeError(f"{self.label} detector not found in {self.dir} (needs venv, {self.worker} and "
                               f"models/{self.model_folder}/detector.json)")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes = self.meta["classes"]
        self.keys = self.meta.get("class_keys") or {}
        self.model_name = self.label
        self._p: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self.load_s = 0.0
        get_arbiter().register(self.name, self.release)

    # ---------------------------------------------------------------- worker process
    def _read(self, timeout: float) -> dict:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError(f"{self.label} worker did not answer within {timeout:.0f} s") from None
        if line is None:
            raise RuntimeError(f"{self.label} worker stopped (see {self._errlog})")
        return json.loads(line)

    def _ensure_started(self) -> None:
        if self._p is not None and self._p.poll() is None:
            return
        t = time.perf_counter()
        self._errlog = Path(self.s.data_dir) / f"{self.name}_worker.log"
        self._errlog.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8")
        # The app points HF_HOME at its own model folder; the PaliGemma 2 base model is in <paligemma_dir>/hf_cache
        # (bundled) or, without that folder, in the user's normal Hugging Face cache.
        for k in ("PYTHONPATH", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
            env.pop(k, None)
        bundled = self.dir / "hf_cache"
        if self.s.paligemma_hf_home:
            env["HF_HOME"] = self.s.paligemma_hf_home
        elif bundled.is_dir():
            env["HF_HOME"] = str(bundled)
        self._lines = queue.Queue()
        self._p = subprocess.Popen([str(self.python), self.worker, "--name", self.model_folder],
                                   cwd=str(self.dir), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=open(self._errlog, "ab"), text=True, encoding="utf-8", bufsize=1)
        q, out = self._lines, self._p.stdout

        def pump() -> None:
            for line in out:
                if line.strip():
                    q.put(line)
            q.put(None)
        threading.Thread(target=pump, daemon=True).start()
        first = self._read(600)
        if not first.get("ready"):
            self._stop()
            raise RuntimeError(f"{self.label} worker failed to load: {first.get('error', 'unknown')}")
        self.load_s = time.perf_counter() - t
        log.info("%s loaded in %.1fs", self.label, self.load_s)

    def _stop(self) -> None:
        p, self._p = self._p, None
        if p is None:
            return
        try:
            if p.poll() is None:
                p.stdin.write(json.dumps({"quit": True}) + "\n")
                p.stdin.flush()
                p.wait(timeout=15)
        except Exception:  # noqa: BLE001
            pass
        if p.poll() is None:
            p.kill()

    # ---------------------------------------------------------------- Localizer
    def locate(self, image_bytes: bytes, phrases: list[str]) -> list[RawBox]:
        with get_arbiter().use(self.name), self._lock:
            self._ensure_started()
            fd, tmp = tempfile.mkstemp(suffix=".jpg", prefix="pg_")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(image_bytes)
                self._p.stdin.write(json.dumps({"image": tmp, "score": self.score}) + "\n")
                self._p.stdin.flush()
                res = self._read(900)
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        if "error" in res:
            raise RuntimeError(f"{self.label}: {res['error']}")
        out = []
        for x1, y1, x2, y2, sc, name in res["boxes"][: self.s.detector_max_boxes]:
            comp, defect = self.keys.get(name) or ("", "")
            out.append(RawBox(name or "defect", float(x1), float(y1), float(x2), float(y2), score=float(sc),
                              component=comp, defect=defect))
        return out

    def release(self) -> None:
        with self._lock:
            self._stop()
        get_arbiter().mark_released(self.name)

    def info(self) -> dict:
        return {"backend": self.name, "model": self.model_name, "base_model": self.meta.get("model", ""),
                "loaded": self._p is not None and self._p.poll() is None, "available": True,
                "classes": self.classes,
                "score_threshold": self.score}
