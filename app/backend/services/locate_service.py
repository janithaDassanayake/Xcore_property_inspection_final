"""Defect localization (step 2) behind an interchangeable interface.

Backends
  * PaliGemmaDetector - PaliGemma 2 (Google), local GPU;
                        see backend/services/paligemma_service.py.
  * GeminiLocalizer   - Gemini returns boxes for the routed defect phrases (box_2d, 0-1000 scale): open
                        vocabulary, cloud.
  * MockLocalizer     - deterministic fake for tests / UI work without models.

Any other detector (a Vertex AI endpoint, ...) can be plugged in by implementing
`Localizer.locate(image_bytes, phrases) -> list[RawBox]`.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

from backend.config.settings import Settings

log = logging.getLogger(__name__)
BACKENDS = ("paligemma", "gemini", "mock")


@dataclass
class RawBox:
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float | None = None     # reported by the detector model (PaliGemma 2); None for Gemini
    component: str = ""            # set by a localizer that names the component / defect itself
    defect: str = ""


class Localizer:
    name = "base"
    model_name = "base"
    full_res = False               # True: wants the original image instead of the locate_max_side copy
    single_call = False            # True: one call per image with every phrase (no phrase batches)

    def locate(self, image_bytes: bytes, phrases: list[str]) -> list[RawBox]:  # pragma: no cover
        raise NotImplementedError

    def release(self) -> None:
        pass

    def info(self) -> dict:
        return {"backend": self.name, "model": self.model_name}


class MockLocalizer(Localizer):
    """Returns one plausible box per phrase for ~1/3 of phrases (hash-deterministic)."""
    name = "mock"
    model_name = "MockLocalizer"

    def locate(self, image_bytes: bytes, phrases: list[str]) -> list[RawBox]:
        from PIL import Image
        import io
        w, h = Image.open(io.BytesIO(image_bytes)).size
        out = []
        seed = hashlib.md5(image_bytes[:4096]).digest()
        for i, p in enumerate(phrases):
            hv = hashlib.md5(seed + p.encode()).digest()
            if hv[0] % 3:
                continue
            cx, cy = w * (0.2 + 0.6 * hv[1] / 255), h * (0.2 + 0.6 * hv[2] / 255)
            bw, bh = w * (0.08 + 0.2 * hv[3] / 255), h * (0.08 + 0.2 * hv[4] / 255)
            out.append(RawBox(p, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
        return out


GEMINI_BOX_SCHEMA = {
    "type": "object", "required": ["detections"],
    "properties": {"detections": {"type": "array", "items": {"type": "object", "properties": {
        "label": {"type": "string"},
        "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}},
        "required": ["label", "box_2d"]}}},
}


class GeminiLocalizer(Localizer):
    """Gemini (cloud) open-vocabulary boxes: box_2d = [ymin, xmin, ymax, xmax] normalised to 0-1000.
    Returns candidates per phrase; the VLM verifier filters them."""
    name = "gemini"

    def __init__(self, s: Settings):
        from backend.services.vlm_service import GeminiVLM
        self.s = s
        self.model_name = f"{s.gemini_model} (boxes)"
        self._vlm = GeminiVLM(s)

    def locate(self, image_bytes: bytes, phrases: list[str]) -> list[RawBox]:
        from PIL import Image
        import io
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        w, h = img.size
        listing = "\n".join(f"- {p}" for p in phrases)
        prompt = (
            "You are the localization step of a property inspection system. Find every visible region in this "
            "photo that may show one of these defects:\n" + listing + "\n\n"
            "Return {\"detections\": [...]}; each item = {\"label\": <one phrase from the list, copied exactly>, "
            "\"box_2d\": [ymin, xmin, ymax, xmax] normalised to 0-1000}. One box per defect instance, tight around "
            "the damaged area (not the whole wall/floor). Box only damage you can actually see - most well-kept "
            "rooms have none. Do not box intact surfaces, paint texture, grout or panel joints, shadows, "
            "reflections, patterns, furniture or decor. "
            f"At most {self.s.gemini_max_boxes} boxes. Empty list if nothing matches.")
        out = self._vlm.generate([img], prompt, 2048, schema=GEMINI_BOX_SCHEMA)
        items = (out.parsed or {}).get("detections") or []
        lower = {p.lower(): p for p in phrases}
        boxes = []
        for it in items:
            b = it.get("box_2d") if isinstance(it, dict) else None
            if not b or len(b) != 4:
                continue
            y1, x1, y2, x2 = (float(v) for v in b)
            label = lower.get(str(it.get("label", "")).strip().lower(), str(it.get("label", "")))
            boxes.append(RawBox(label, min(x1, x2) * w / 1000, min(y1, y2) * h / 1000,
                                max(x1, x2) * w / 1000, max(y1, y2) * h / 1000))
        return boxes


class CombinedLocalizer(Localizer):
    """Several localizers on the same image (e.g. PaliGemma 2 + Gemini boxes): the pipeline runs each part
    and merges their candidates."""

    def __init__(self, parts: list[Localizer]):
        self.parts = parts
        self.name = "+".join(p.name for p in parts)
        self.model_name = " + ".join(p.model_name for p in parts)

    def locate(self, image_bytes: bytes, phrases: list[str]) -> list[RawBox]:
        return [b for p in self.parts for b in p.locate(image_bytes, phrases)]

    def release(self) -> None:
        for p in self.parts:
            p.release()

    def info(self) -> dict:
        return {**self.parts[0].info(), "backend": self.name, "model": self.model_name,
                "parts": [p.info() for p in self.parts]}


def _one_localizer(s: Settings, backend: str) -> Localizer:
    if backend == "paligemma":
        from backend.services.paligemma_service import PaliGemmaDetector
        return PaliGemmaDetector(s)
    if backend == "gemini":
        return GeminiLocalizer(s)
    if backend == "mock":
        return MockLocalizer()
    raise RuntimeError(f"unknown localizer '{backend}' (PI_LOCATE_BACKEND: {' | '.join(BACKENDS)})")


def create_localizer(s: Settings) -> Localizer:
    """PI_LOCATE_BACKEND = paligemma | gemini | mock, or several joined with "+"
    (paligemma+gemini = Gemini's open-vocabulary boxes added to those of PaliGemma 2)."""
    names = [n.strip() for n in s.locate_backend.split("+") if n.strip()] or ["paligemma"]
    parts = []
    for n in names:
        try:
            parts.append(_one_localizer(s, n))
        except RuntimeError as e:
            if len(names) == 1:
                raise
            log.warning("localizer '%s' left out: %s", n, e)
    if not parts:
        raise RuntimeError(f"no usable localizer in PI_LOCATE_BACKEND={s.locate_backend}")
    return parts[0] if len(parts) == 1 else CombinedLocalizer(parts)
