"""The PaliGemma 2 defect detector: prompt, model loading, tiled inference.

PaliGemma 2 (Google, Gemma licence) is a vision-language model. Detection = the prompt "detect a ; b ; c" and
an answer written as text: four location tokens (y1 x1 y2 x2, each 0..1023 = fraction of the image) + the name,
boxes separated by " ; ". The base model is loaded in 4-bit with the defect adapter of models/<name> on top,
so it fits a 6 GB GPU.

Small defects: frames are brought to REF_SIDE on their long side and cut into overlapping TILE px tiles; the
model sees one tile at a time (resized to its own 448 px input).
A box score is made from the model's own token probabilities (it has no native confidence).
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL_ID = "google/paligemma2-3b-pt-448"
REF_SIDE = 1920
TILE = 800
LOC_BINS = 1024


def to_ref(img: np.ndarray, boxes: np.ndarray | None = None):
    """Image with its long side at REF_SIDE (+ the boxes in that image, + the factor used)."""
    f = REF_SIDE / max(img.shape[:2])
    if abs(f - 1.0) > 0.05:
        img = cv2.resize(img, (round(img.shape[1] * f), round(img.shape[0] * f)),
                         interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    else:
        f = 1.0
    return img, (None if boxes is None else boxes * f), f


# ---------------------------------------------------------------- text format
def prompt_text(classes: list[str]) -> str:
    return "<image>detect " + " ; ".join(classes)


# ---------------------------------------------------------------- model
def load_model(adapter: Path | None = None, model_id: str = MODEL_ID, four_bit: bool = True):
    from transformers import AutoProcessor, BitsAndBytesConfig, PaliGemmaForConditionalGeneration
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16) if four_bit else None
    model = PaliGemmaForConditionalGeneration.from_pretrained(model_id, quantization_config=q, dtype=torch.bfloat16,
                                                              device_map={"": 0})
    processor = AutoProcessor.from_pretrained(model_id)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    return model, processor


def loc_base(processor) -> int:
    return processor.tokenizer.convert_tokens_to_ids("<loc0000>")


# ---------------------------------------------------------------- inference
def tile_origins(H: int, W: int) -> list[tuple[int, int]]:
    step = int(TILE * 0.75)
    xs = sorted({min(x, max(W - TILE, 0)) for x in range(0, max(W - TILE, 0) + step, step)})
    ys = sorted({min(y, max(H - TILE, 0)) for y in range(0, max(H - TILE, 0) + step, step)})
    return [(x0, y0) for y0 in ys for x0 in xs]


class LocChoice:
    """Decoding rule for box coordinates. A coordinate is one of 1024 location tokens and the model spreads
    its belief over neighbouring ones (each gets a few percent), so plain greedy decoding lets "end of answer"
    win with 2 % against a 98 % belief that a box starts here. Rule: when the location tokens together hold at
    least `start` of the probability, the answer continues with the location at the peak of the (smoothed)
    distribution. The total probability on location tokens is kept per step: it is the score of the box."""

    def __init__(self, base: int, start: float = 0.15, smooth: int = 17):
        self.base, self.start, self.smooth = base, start, smooth
        self.mass: list[torch.Tensor] = []

    def __call__(self, input_ids, scores):
        p = torch.softmax(scores.float(), -1)
        loc = p[:, self.base:self.base + LOC_BINS]
        mass = loc.sum(-1)
        self.mass.append(mass.cpu())
        peak = torch.nn.functional.avg_pool1d(loc[:, None], self.smooth, 1, self.smooth // 2)[:, 0].argmax(-1)
        force = mass >= self.start
        if force.any():
            scores = scores.clone()
            rows = force.nonzero().squeeze(1)
            scores[rows] = float("-inf")
            scores[rows, self.base + peak[rows]] = 0.0
        return scores


def parse_generation(ids: list[int], probs: list[float], mass: list[float], processor, base: int) -> list[dict]:
    """Generated tokens of one tile -> [{loc: [y1, x1, y2, x2] in 0..1, name, score}].
    score = probability that a box starts here (mass on the location tokens at its first coordinate)
            x geometric mean of the probabilities of the name tokens."""
    tok = processor.tokenizer
    stop = {tok.eos_token_id, tok.pad_token_id}
    out, loc, lp, name_ids, obj = [], [], [], [], [0.0]

    def flush():
        if len(loc) == 4:
            name = tok.decode(name_ids, skip_special_tokens=True).replace(";", " ").strip().lower()
            y1, x1, y2, x2 = (v / LOC_BINS for v in loc)
            if y2 > y1 and x2 > x1:
                conf = math.exp(sum(lp) / len(lp)) if lp else 1.0
                out.append({"loc": [y1, x1, y2, x2], "name": name, "score": float(obj[0] * conf),
                            "objectness": float(obj[0]), "name_conf": float(conf)})

    for t, pr, m in zip(ids, probs, mass):
        if t in stop:
            break
        if base <= t < base + LOC_BINS:
            if len(loc) == 4:                 # a new box starts
                flush()
                loc, lp, name_ids = [], [], []
            if not loc:
                obj[0] = m
            loc.append(t - base)
        elif len(loc) == 4:
            if ";" in tok.decode([t]):
                flush()
                loc, lp, name_ids = [], [], []
            else:
                name_ids.append(t)
                lp.append(math.log(max(pr, 1e-9)))
        else:                                  # text before / between incomplete boxes: start again
            loc, lp, name_ids = [], [], []
    flush()
    return out


def match_class(name: str, classes: list[str]) -> int:
    if name in classes:
        return classes.index(name)
    words = set(name.split())
    best = max(range(len(classes)), key=lambda i: len(words & set(classes[i].split())), default=-1)
    return best if best >= 0 and words & set(classes[best].split()) else -1


@torch.no_grad()
def predict(model, processor, img_bgr: np.ndarray, classes: list[str], score: float = 0.0, nms_iou: float = 0.4,
            batch: int = 3, max_new_tokens: int = 64, start: float = 0.15) -> np.ndarray:
    """Tiled detection on a BGR frame. Rows [x1, y1, x2, y2, score, class index (-1 = unknown name)] in the
    frame's own pixels, best first."""
    import torchvision
    from transformers import LogitsProcessorList
    img, _, f = to_ref(img_bgr)
    H, W = img.shape[:2]
    origins = tile_origins(H, W)
    base = loc_base(processor)
    prompt = prompt_text(classes)
    rows = []
    for i in range(0, len(origins), batch):
        chunk = origins[i:i + batch]
        tiles = [Image.fromarray(np.ascontiguousarray(img[y0:y0 + TILE, x0:x0 + TILE][:, :, ::-1])) for x0, y0 in chunk]
        inp = processor(text=[prompt] * len(tiles), images=tiles, return_tensors="pt").to(model.device)
        n_in = inp["input_ids"].shape[1]
        rule = LocChoice(base, start=start)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, output_scores=True,
                                 return_dict_in_generate=True, logits_processor=LogitsProcessorList([rule]))
        seq = gen.sequences[:, n_in:].cpu()
        mass = torch.stack(rule.mass, 1)                                                      # [B, T]
        for k, (x0, y0) in enumerate(chunk):
            ids = seq[k].tolist()
            ps = [float(torch.softmax(gen.scores[t][k].float(), -1)[ids[t]]) for t in range(len(ids))]
            tw, th = tiles[k].size
            for d in parse_generation(ids, ps, mass[k].tolist(), processor, base):
                y1, x1, y2, x2 = d["loc"]
                rows.append([x0 + x1 * tw, y0 + y1 * th, x0 + x2 * tw, y0 + y2 * th, d["score"],
                             match_class(d["name"], classes)])
    if not rows:
        return np.zeros((0, 6), np.float32)
    r = torch.tensor(rows, dtype=torch.float32)
    r = r[(r[:, 4] >= score) & (r[:, 2] - r[:, 0] > 2) & (r[:, 3] - r[:, 1] > 2)]
    r = r[torchvision.ops.nms(r[:, :4], r[:, 4], nms_iou)]
    r[:, :4] /= f
    return r.numpy()
