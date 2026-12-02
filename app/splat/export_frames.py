"""HD video frames for the photoreal viewer.

For every camera of a run (05_trajectory/cameras.json) the matching frame of the source video is saved as a JPEG
(long side at most --max-side), plus frames.json with the distance at which the viewer hangs each photo in the
scene (median measured depth of that frame). The viewer shows the real photo when you stand where the camera stood.

    python export_frames.py --run data/slam/<name> --video <source video> --out <walkthrough>/slam/splat
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def export(run, video, out, max_side=1920, quality=88):
    run, out = Path(run), Path(out)
    cams = json.loads((run / "05_trajectory" / "cameras.json").read_text(encoding="utf-8"))["frames"]
    dist = [2.5] * len(cams)
    dp = run / "06_depth" / "depth_maps.npz"
    if dp.exists():
        d = np.load(dp)["depth_filtered_m"]
        for i in range(min(len(cams), len(d))):
            v = d[i][d[i] > 0].astype(np.float32)
            if v.size:
                dist[i] = round(float(np.clip(np.median(v), 0.8, 8.0)), 2)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    want = {int(c["video_frame"]): i for i, c in enumerate(cams)}
    last, n, size, k = max(want), 0, None, 0
    while k <= last:
        ok = cap.grab()
        if not ok:
            break
        if k in want:
            ok, img = cap.retrieve()
            if ok:
                s = max_side / max(img.shape[:2])
                if s < 1:
                    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                size = [img.shape[1], img.shape[0]]
                cv2.imwrite(str(out / "frames" / f"{want[k]:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
                n += 1
        k += 1
    cap.release()
    (out / "frames.json").write_text(json.dumps({"count": n, "size": size, "distance_m": dist}), encoding="utf-8")
    return n, size


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=1920)
    a = ap.parse_args()
    print("[frames] %d HD frames, %s" % export(a.run, a.video, a.out, a.max_side))
