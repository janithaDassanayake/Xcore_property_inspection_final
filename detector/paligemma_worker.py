"""PaliGemma 2 defect detector as a worker process for the inspection app.

The app (its own Python environment, no transformers) starts this file with THIS folder's venv and talks to it
over stdin / stdout, one JSON object per line:

    app  -> {"image": "C:/.../frame.jpg", "score": 0.7}
    here -> {"boxes": [[x1, y1, x2, y2, score, "door scratch"], ...], "seconds": 6.4}
    app  -> {"quit": true}

First line printed when the model is on the GPU: {"ready": true, "classes": [...], "model": "..."}.
Everything the libraries print goes to stderr, so stdout only carries the protocol.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())      # prints of imported libraries -> stderr
sys.stdout = sys.stderr


def send(obj: dict) -> None:
    proto.write(json.dumps(obj) + "\n")
    proto.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="paligemma2_grades", help="adapter folder in models/")
    a = ap.parse_args()
    try:
        import cv2
        import torch

        import pg_common as pg
        adir = pg.HERE / "models" / a.name
        meta = json.loads((adir / "detector.json").read_text(encoding="utf-8"))
        classes = meta["classes"]
        model, processor = pg.load_model(adapter=adir, model_id=meta["model"])
        model.eval()
    except Exception as ex:  # noqa: BLE001
        send({"ready": False, "error": f"{type(ex).__name__}: {ex}"})
        raise
    send({"ready": True, "classes": classes, "model": meta["model"]})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("quit"):
                break
            img = cv2.imread(req["image"])
            if img is None:
                raise RuntimeError("image could not be read")
            t0 = time.perf_counter()
            pred = pg.predict(model, processor, img, classes, score=float(req.get("score", 0.0)))
            torch.cuda.synchronize()
            send({"boxes": [[round(float(v), 1) for v in p[:4]] + [round(float(p[4]), 3),
                            classes[int(p[5])] if p[5] >= 0 else ""] for p in pred],
                  "seconds": round(time.perf_counter() - t0, 2)})
        except Exception as ex:  # noqa: BLE001
            send({"error": f"{type(ex).__name__}: {ex}"})


if __name__ == "__main__":
    main()
