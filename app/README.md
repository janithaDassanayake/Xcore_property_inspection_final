# XCORE Property Inspection — the app

Web app: a photo or a video walkthrough of a property → defects, defect grade A–E, risk and repair cost, a 3D model with the findings pinned on it, and a report.

The solution is described in `..\README.md`.

## Start

```
START_APP.bat            :: http://127.0.0.1:8000
START_APP.bat 8765       :: another port
```

From the package root, `START_APP.bat` starts it on port 8765.

## How an inspection runs

| Step | What happens | Model | Runs on |
|---|---|---|---|
| 1. Scene | names the room and the building parts in the frame | Gemini | cloud |
| 2. Locate | draws boxes around defects | PaliGemma 2 | this PC's GPU |
| 3. Verify | checks every box on a close-up | Gemma 4 E4B | this PC's GPU |
| 4. Rules | finding state, risk, repair cost | rule engine | this PC |
| 5. Grade | A–E, the worst grade among the findings | `backend\services\defect_grade.py` | this PC |
| 6. Report | summary, analysis, report files | Gemini | cloud |

For a video, the 3D engine first builds the room model and picks the keyframes to inspect; the findings are then placed in 3D.

## Pages

| Page | Use |
|---|---|
| **Dashboard** | walkthroughs by grade, recent work |
| **Video walkthroughs** | upload a video, follow progress, open the results page (grade banner, findings, 3D model, coverage, report) |
| **New inspection** | inspect a single photo |
| **Models & settings** | Gemini key, detector, thresholds |

## Folders

```
backend\      API (FastAPI) and services
frontend\     web pages
scripts\      inspect_walkthrough.py (video pipeline)
engine3d\  depth_anything_3\     3D engine (room measurements: backend\spatial\room_measure.py, wall_survey.py)
splat\        photoreal 3D (own environment splat\venv, packages: splat\requirements.txt)
models\  bin\  weights\     Gemma 4 E4B, llama.cpp, Depth Anything 3
data\         results, 3D builds, uploads
.env          settings (PI_<NAME>=value); requirements.txt = packages of the app environment (venv)
```

## Command line

```
venv\Scripts\python.exe scripts\inspect_walkthrough.py --video <file>      :: inspect a video without the web page
```
