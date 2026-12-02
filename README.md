# From a 20-second phone video to a fraud-checked property inspection

### How Team Xcore built Property Inspection AI with Gemini, PaliGemma 2, Gemma 4 and Google Cloud

*By Team Xcore — Thanveer Ahamed, Janitha Prathapa, Dinal Fernando*



![Concept: a phone walkthrough becomes a 3D model, a coverage map and a risk file](docs/media/01-concept-a-phone-walkthrough-becomes-a.png)

A lender is about to approve a home loan. An insurer is about to pay a water-damage claim. Both decisions rest on a handful of photos that somebody sent in. Nobody can say whether those photos show the whole property, whether they are recent, or whether they show this property at all.

We built **Property Inspection AI** to close that gap. You walk through a room with a phone for about 20 seconds. The system returns the visible defects, a condition grade, an indicative repair cost, a decision with its reasons, and a 3D model that shows **exactly which surfaces were inspected and which were not**.

This post is the story of how we built it: the problem, the models and what each one does, the Google Cloud setup, the hard parts, and what we think it can change.

**Want to run it?** Go to [section 11 — How to set up and run](#11-how-to-set-up-and-run).

---

## 1. The problem we chose

Property inspections today rely on site visits, photographs and videos. That creates five problems:

| Problem | What it means in practice |
|---|---|
| 🐢 **Slow site visits** | Days of waiting. Remote properties often go unchecked. |
| 🖼️ **Unverifiable photos** | Photos can be reused, edited, old, or taken at another property. |
| ❓ **No proof of coverage** | Nobody knows which walls the inspection actually saw. |
| 🎲 **Subjective grading** | Two inspectors give two answers, and the reasons are not recorded. |
| 💸 **Fraud and overvaluation** | The Coalition Against Insurance Fraud estimated US insurance fraud at \$308.6 billion a year (2022), about \$45 billion of it in property and casualty. |

The missing piece is **proof**. A damage list is not enough if you cannot show that the whole property was looked at.

**Our goal:** make property inspections reliable, transparent and verifiable for insurance, mortgage lending, insurance claims and property purchases.

---

## 2. What we built

Property Inspection AI is a web app. You upload room photos or a phone walkthrough video and get:

- 🔍 **Defects found and checked**: each one with a box, a close-up and a state (*Detected* or *Needs review*)
- 🅰️ **Condition grade A–E** from a 0–100 score with a published formula
- 💰 **Indicative repair cost**, valuation impact and premium loading
- ⚖️ **A decision with reasons**: Proceed, Proceed with conditions, or Refer
- 🛡️ **Evidence checks**: reused photos, edited photos, old photos, screens and AI-generated images
- 🧊 **A 3D model and floor plan** built from the video, with every finding pinned to a wall
- 🗺️ **A coverage map** that lists what to film again before leaving the site
- ✨ **A Gemini analysis** and a question-and-answer assistant grounded in the inspection record

### Why it is different

|  | Site visit or photo-only AI tools | Property Inspection AI |
|---|---|---|
| Turnaround | Days (visit) or minutes (tools) | Minutes |
| Proof of what was inspected | The inspector's word, or none | 10 cm coverage map and findings pinned in 3D |
| Evidence fraud checks | None or limited | Photo reuse (dHash), EXIF edits and age, Gemini authenticity check |
| How the decision is made | Subjective or a black-box score | Open YAML rules; Gemini only explains |
| False-alarm control | One human or one model | Find (PaliGemma 2) → verify (Gemma 4) → rules |

The video below is the heart of the product. On the left is the walkthrough. On the right the coverage map fills in as the camera moves: green is inspectable, amber is seen from too far or at too steep an angle, red is not seen.

![Live 2D coverage map for a 22-second walkthrough. Purple squares are the keyframes sent to the AI models.](docs/media/02-live-2d-coverage-map-building-up.gif)

*Live 2D coverage map for a 22-second walkthrough. Purple squares are the keyframes sent to the AI models.* ([full-quality video](docs/media/02-live-2d-coverage-map-building-up.mp4))

---

## 3. How it works: every model and its job

![Pipeline diagram](docs/media/03-pipeline-diagram.png)

We did not ask one large model to do everything. Each model has one job, and a plain rule engine makes the final call.

| Step | Job | Model | Where it runs |
|---|---|---|---|
| **1. Scene** | Names the room and its visible parts (walls, floor, door, window…) and checks whether the image is a real photo | **Gemini 3.8 Flash** | Google Cloud (Vertex AI) |
| **2. Locate** | Draws a box around every possible defect | **PaliGemma 2**, fine-tuned on our labels | GPU |
| **3. Verify** | Looks at each box close-up and answers: is this defect real? | **Gemma 4 E4B** | GPU |
| **4. Decide** | Detected or Needs review, grade, perils, repair cost, decision | Rule engine (no AI) | CPU |
| **5. Explain** | Writes the analysis and report, answers questions | **Gemini 3.8 Flash** | Google Cloud (Vertex AI) |
| **Video → 3D** | Depth, camera path, 3D model, floor plan, coverage map | **Depth Anything 3** + OpenCV SLAM | GPU |

**Every AI model in the inspection pipeline is a Google model**: Gemini, PaliGemma 2 and Gemma 4.

### Step 1 — Gemini reads the scene

Gemini 3.8 Flash looks at the frame and returns the room type and the components it can see. This tells the next step what to look for: there is no point searching for cracked floor tiles in a frame that shows only a ceiling. In the same call Gemini judges whether the image looks like a real photo, a photo of a screen, a render or an AI-generated image.

### Step 2 — PaliGemma 2 finds the defects

PaliGemma 2 is Google's open vision-language model. We fine-tuned it on our own labelled video frames, so it knows what *our* defects look like: a scratched door, a discoloured ceiling, a cracked floor tile. Section 4 explains how.

![Defect detection on every frame of the walkthrough video. Each box carries the name of the defect.](docs/media/04-defect-detections-on-the-walkthrough-video.gif)

*Defect detection on every frame of the walkthrough video. Each box carries the name of the defect.* ([full-quality video](docs/media/04-defect-detections-on-the-walkthrough-video.mp4))

### Step 3 — Gemma 4 double-checks each box

A detector that is tuned to miss nothing will also raise false alarms: wood grain looks like a scratch, a shadow looks like a stain. So every box is cropped at full resolution and shown to **Gemma 4 E4B**, which answers one narrow question: is the named defect visible in this crop? If Gemma agrees, the finding is *Detected*. If the detector is very confident and Gemma disagrees, the finding is kept as *Needs review* with both opinions shown. It is never silently dropped and never promoted.

### Step 4 — Rules decide, not a model

The final decision is made by a rule file that anyone can read and edit:

```
condition score = 100 − Σ (points × severity × state weight)
grade A ≥ 85 · B ≥ 70 · C ≥ 50 · D ≥ 30 · E below 30
AI-inspected coverage below 60%  → REFER: additional evidence required
any HIGH evidence-integrity flag → REFER: human review
```

This is what makes the result auditable. The same evidence always gives the same decision, and each decision lists its reasons.

### Step 5 — Gemini explains

Once the record is complete, Gemini writes a summary, possible causes for each finding, urgency, an insurance view, a lending view and a prioritised action plan. Gemini **only explains**. It cannot change a finding, the grade, the cost or the decision, and any issue ID it invents is dropped.

![Gemini property analysis](docs/media/05-gemini-property-analysis.jpg)

*Gemini analysis card from the prototype.*

---

## 4. Fine-tuning PaliGemma 2

![PaliGemma 2 training and inference](docs/media/06-paligemma-2-training-and-inference.png)

### Why PaliGemma 2

General-purpose detectors are trained on everyday objects like cars, people and animals. They don't know what a surface defect looks like, and they can't tell a scratch from normal texture such as wood grain. This solution needs a model that can learn new defect classes from a small number of labelled examples, for any product or material, and that can be freely adapted. PaliGemma 2 (`google/paligemma2-3b-pt-448`) fits these needs:

- **Open weights.** It can be fine-tuned, modified and deployed commercially under the Gemma terms of use.
- **Pre-trained for detection.** It already outputs bounding boxes, so fine-tuning only has to teach it the new defect classes.
- **Data-efficient.** It adapts well from small datasets, which matters because defect images are rare and costly to label.
- **Lightweight to train.** It can be fine-tuned on a laptop-class GPU, with no large compute cluster needed.

### How PaliGemma 2 detects

PaliGemma 2 does not have a detection head. It *writes* boxes as text. The prompt is `detect door scratch ; wall hole ; …` and the answer is four location tokens per box, followed by the name:

```
<loc0412><loc0188><loc0530><loc0260> door scratch ; <loc0101>…
```

Each location token is a number from 0 to 1023: a fraction of the image height or width.

### What it looks like

PaliGemma 2 is tuned to miss nothing, so it also marks some regions that are not defects. That is the reason step 3 exists: Gemma 4 and the rules remove what is not real.

![A hole in the window net and a door scratch, both marked](docs/media/07-a-hole-in-the-window-net.jpg)

*One frame of the walkthrough: the hole in the window net and the scratched door panel are both marked and named.*

![A door scratch marked on the door](docs/media/08-a-door-scratch-marked-on-the.jpg)

*A door scratch marked near the bottom of the door.*

---

## 5. From video to a 3D model and a coverage map

A list of defects says what was found. It does not say what was **never looked at**. That is the job of the 3D engine.

**1. Depth for every frame.** Depth Anything 3 estimates a depth map and a camera pose for each frame of an ordinary phone video. No LiDAR and no special app.

![Video frame, raw depth, and the filtered depth that goes into the 3D model.](docs/media/09-depth-anything-3-depth-maps.gif)

*Video frame, raw depth, and the filtered depth that goes into the 3D model.* ([full-quality video](docs/media/09-depth-anything-3-depth-maps.mp4))

**2. An independent check of the camera path.** We do not take the camera poses on trust. OpenCV matches SIFT features between frames and estimates the motion again with MAGSAC. Each pose is marked VALID, REFINED, UNCHECKED or LOW-CONF. Frames whose pose jumps are left out of the 3D model.

![Tracked features, depth, feature matches, camera path, occupancy grid and navigation map for each frame.](docs/media/10-slam-diagnostic-view.gif)

*Tracked features, depth, feature matches, camera path, occupancy grid and navigation map for each frame.* ([full-quality video](docs/media/10-slam-diagnostic-view.mp4))

**3. A clean 3D model.** The depth maps are fused into a surface (TSDF). Walls, floor and ceiling are fitted as planes, doors and openings are found, and the result is exported as a GLB model and a floor plan in PNG and SVG.

It starts with the walk itself. As the phone moves, every frame is tracked, and the camera path and the room's points build a top-down map.

![Step 1, the input: the phone video on the left, the live SLAM map and camera path on the right.](docs/media/11-phone-video-beside-the-live-slam.gif)

*Step 1, the input: the phone video on the left, the live SLAM map and camera path on the right.* ([full-quality video](docs/media/11-phone-video-beside-the-live-slam.mp4))

From the same 20-second walk we build two views of the room: a photoreal view (Gaussian splats) and a clean, solid 3D model.

!["X-ray scan": the same room rebuilt as a clean, solid 3D model.](docs/media/12-the-photoreal-view-is-rebuilt-as.gif)

*"X-ray scan": the same room rebuilt as a clean, solid 3D model.* ([full-quality video](docs/media/12-the-photoreal-view-is-rebuilt-as.mp4))

![Both views follow the phone's exact camera path. Left: photoreal view. Right: 3D model.](docs/media/13-photoreal-view-and-3d-model-on.gif)

*Both views follow the phone's exact camera path. Left: photoreal view. Right: 3D model.* ([full-quality video](docs/media/13-photoreal-view-and-3d-model-on.mp4))

![Both views can turn freely, not only where the phone pointed. Away from the phone's path the photoreal view breaks up; the 3D model stays solid. That is why the inspection is pinned to the 3D model.](docs/media/14-looking-around-freely-in-both-views.gif)

*Both views can turn freely, not only where the phone pointed. Away from the phone's path the photoreal view breaks up; the 3D model stays solid. That is why the inspection is pinned to the 3D model.* ([full-quality video](docs/media/14-looking-around-freely-in-both-views.mp4))

**4. Coverage, in 10 cm cells.** Every 10 cm of wall, floor and ceiling is given a state:

- **Seen**: it appeared in a frame.
- **Inspectable**: it was seen from 3 m or closer, at a reasonable angle, in a sharp frame with a trusted camera pose.
- **Inspected by AI**: it was inside a keyframe that went through the model pipeline.

**5. Keyframes and pins.** The system picks the smallest set of frames that covers the inspectable surface and sends only those to the AI pipeline. Each finding is then projected back into the 3D model as a pin on a wall. A defect seen in several keyframes becomes one finding, one pin and one repair cost.

![Coverage map](docs/media/15-coverage-map.png)

*Final coverage map: walk path in blue, AI keyframes in purple, findings as numbered circles, and a list of what to film again.*

### Explore the digital twin: five features

The result is a room you can open in a browser and walk through. These clips are recorded from the viewer.

#### 🚶 Walk the phone's path

![Walking the phone's path in the twin](docs/media/16-walking-the-phone-s-path-in.gif)

*Walking the phone's path in the twin* ([full-quality video](docs/media/16-walking-the-phone-s-path-in.mp4))

Replay the inspection from inside the room. The photoreal splats are drawn over the 3D mesh, and a mini-map shows where you are.

#### 👀 Free look

![Looking in every direction](docs/media/17-looking-in-every-direction.gif)

*Looking in every direction* ([full-quality video](docs/media/17-looking-in-every-direction.mp4))

Look in every direction, not only where the phone pointed. A reviewer can turn to the wall the inspector walked past.

#### 🩷 Seen vs. inferred

![Inferred surfaces shown in pink](docs/media/18-inferred-surfaces-shown-in-pink.gif)

*Inferred surfaces shown in pink* ([full-quality video](docs/media/18-inferred-surfaces-shown-in-pink.mp4))

One key shows what no frame saw. Surfaces that were filled in to complete the room are painted pink, so nobody mistakes a guess for evidence.

#### 🏷️ Labels

![Faces coloured by room element](docs/media/19-faces-coloured-by-room-element.gif)

*Faces coloured by room element* ([full-quality video](docs/media/19-faces-coloured-by-room-element.mp4))

Every face is coloured by its room-model element: walls, floor, ceiling, doors, furniture.

#### 🎯 Click to identify

![Clicking an object shows its details](docs/media/20-clicking-an-object-shows-its-details.gif)

*Clicking an object shows its details* ([full-quality video](docs/media/20-clicking-an-object-shows-its-details.mp4))

Click anything under the crosshair to get its name, its element in the room model, how much of its surface was seen, and its distance.

### Results on a real walkthrough

| Measured on a 22.3 s phone video | Value |
|---|---|
| Frames used for 3D | 224 (195 with a trusted pose) |
| AI keyframes | 16 |
| Room measured | 5.70 × 5.60 m, 22.2 m², ceiling 2.65 m, 7 wall segments |
| Reprojection error (median) | 1.84 px over 4,391 verified landmarks |
| Frame-to-model depth disagreement | 2.0 cm → 1.2 cm after alignment |
| Rendered model vs. video frames | PSNR 23.8 dB, SSIM 0.895 |
| Surface seen / inspectable / AI-inspected | 59.9% / 52.9% / 44.0% |
| 3D build time (RTX 3050 laptop) | 18.6 minutes |

Only 44% of the surface was AI-inspected, which is below the 60% minimum. So the system did what a careful inspector would do: it returned **REFER — additional evidence required** and listed the ceiling, the floor area and the wall stretches to film again. That is the product working as designed. A fast walkthrough that skips half the room cannot pass.

![Coverage screen](docs/media/21-coverage-screen.jpg)

*Coverage panel in the app (from an earlier walkthrough): coverage over time and the "film these again" list.*

![Risk and valuation panel](docs/media/22-risk-and-valuation-panel.jpg)

*Risk and valuation panel (same earlier walkthrough): grade A, yet the decision is REFER because coverage was too low.*

---

## 6. Google technology we used

Google technology does the main work in this product: three Google AI models do all the reasoning in the inspection pipeline, and Google Cloud runs, stores and connects everything.

### Google AI models

| Model | Role |
|---|---|
| ✨ **Gemini 3.8 Flash** (Vertex AI) | Scene and components, authenticity check, names of 3D objects, analysis, report, Q&A |
| 🎯 **PaliGemma 2** (3B, 448 px) | Defect boxes, fine-tuned with LoRA on our labels |
| ✅ **Gemma 4 E4B** | Close-up check of every defect box, and the offline fallback for scene reading |

### Google Cloud tools

![Google Cloud architecture](docs/media/23-google-cloud-architecture.png)

| Service | What we use it for |
|---|---|
| **Cloud Run + NVIDIA L4 GPU** | The whole app in one container; scales to zero when idle |
| **Vertex AI** | Gemini calls, authenticated by the service account |
| **Google AI Studio** | Gemini API key for local development and testing |
| **Cloud Storage** | Bucket mounted into the container for uploads, reports and 3D models |
| **BigQuery** | One row per inspection in `property_risk.inspections` for portfolio analytics |
| **Pub/Sub** | `inspection.completed` events for underwriting and claims systems |
| **Cloud Build + Artifact Registry** | Reproducible container build with the model weights inside |
| **IAM + Cloud Logging** | Least-privilege service account, no API keys in production |

### Google Cloud settings

These are the settings in our deployment script.

**Cloud Run service**

| Setting | Value |
|---|---|
| Region | `us-central1` (a Cloud Run GPU region) |
| CPU / memory | 8 vCPU, 32 GiB |
| GPU | 1 × `nvidia-l4`, zonal redundancy off |
| Execution environment | gen2 |
| Request timeout | 3600 s (a 3D build takes many minutes) |
| Concurrency | 20 |
| Instances | min 0, max 1 (set min 1 to avoid cold starts) |
| CPU throttling | off, so background jobs keep running |
| Volume | Cloud Storage bucket mounted at `/app/data` |

**Service account roles**

`roles/aiplatform.user`, `roles/storage.objectAdmin`, `roles/bigquery.dataEditor`, `roles/bigquery.jobUser`, `roles/pubsub.publisher`, `roles/logging.logWriter`

**APIs enabled**

`run`, `aiplatform`, `storage`, `bigquery`, `pubsub`, `artifactregistry`, `cloudbuild`

**Environment variables**

```
PI_GEMINI_VERTEX=1              # Gemini through Vertex AI, no API key
PI_GCP_PROJECT=


PI_GCP_LOCATION=global
PI_GEMINI_MODEL=gemini-3.8-flash
PI_LOCATE_BACKEND=paligemma # step 2 = fine-tuned PaliGemma 2
PI_PALIGEMMA_SCORE=0.7 # minimum box score
PI_GPU_RESIDENCY=coexist # L4 has 24 GB: keep the local models loaded together
PI_DATA_DIR=/app/data # the mounted bucket
PI_BQ_DATASET=property_risk
PI_PUBSUB_TOPIC=inspection-events
PI_DA3_MODEL=DA3-BASE
```

**Deploy command (short form)**

```
gcloud run deploy property-inspection-ai \
  --image us-central1-docker.pkg.dev/$PROJECT_ID/property-inspection/property-inspection-ai:latest \
  --region us-central1 --service-account property-inspection-ai-sa@$PROJECT_ID.iam.gserviceaccount.com \
  --cpu 8 --memory 32Gi --gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy \
  --execution-environment gen2 --timeout 3600 --concurrency 20 \
  --min-instances 0 --max-instances 1 --no-cpu-throttling \
  --add-volume name=data,type=cloud-storage,bucket=$PROJECT_ID-property-inspection \
  --add-volume-mount volume=data,mount-path=/app/data \
  --set-env-vars PI_GEMINI_VERTEX=1,PI_GCP_PROJECT=$PROJECT_ID,PI_LOCATE_BACKEND=paligemma
```

For local development the same app runs on a laptop with a Gemini API key from Google AI Studio instead of Vertex AI.

---

## 7. The rest of the technology stack

Everything outside Google is open source.

| Tool | What we use it for |
|---|---|
| **Depth Anything 3** | Depth map and first camera pose for every video frame |
| **OpenCV 5** | Independent camera-pose check (SIFT + MAGSAC), alignment |
| **Open3D** | TSDF surface fusion, meshes, GLB export |
| **gsplat** | Gaussian splats for the photoreal view of the room |
| **Hugging Face Transformers + PEFT + bitsandbytes** | Loading and fine-tuning PaliGemma 2 |
| **llama.cpp** | Runs Gemma 4 on the GPU |
| **FastAPI + Python** | REST API, background jobs and the web UI |
| **YAML rule files** | Risk rules, repair costs and the defect list |

---

## 8. Challenges and how we solved them

**1. PaliGemma 2 training needed 13 GB; we had 6.** 
The model's standard forward pass computes its 257,000-word output layer for all ~1,070 positions, and 1,024 of those are image tokens that have no label. We wrote our own loss that computes the output layer only for the handful of answer positions. It gives the same value and brought peak memory down to 3 GB.

**2. The model stopped answering too early.** 
A coordinate is one of 1,024 location tokens, and the model spreads its belief across neighbours, a few percent each. With plain greedy decoding, "end of answer" at 2% beat a 98% belief that a box starts here, and boxes were lost. Our decoding rule adds up the probability of all location tokens: if together they hold 15% or more, the answer continues at the peak. That same total becomes the score of the box, which gives PaliGemma 2 a confidence value it does not have by default.

**3. Small defects in large frames.** 
A scratch can be 60 pixels wide in a 1920-pixel frame, and the model's input is 448 pixels. We cut each frame into overlapping 800 px tiles, run the model on each tile and merge the boxes.

**4. Three models, one 6 GB GPU.** 
PaliGemma 2, Gemma 4 and Depth Anything 3 cannot be loaded together on a laptop. PaliGemma 2 runs as a separate worker process with its own Python environment, and the app hands the GPU from one model to the next. On the Cloud Run L4 (24 GB) they stay loaded together.

**5. Camera poses from a single camera can drift.** 
A wrong pose paints a doubled edge on a wall and marks a surface as covered when it was not. We check every pose with an independent method (SIFT + MAGSAC), drop frames with a confirmed jump, and count a surface as inspectable only when both its camera pose and its image quality are trusted.

**6. One defect, many frames.** 
The same door scratch shows up in six keyframes. Because each finding is located in 3D, sightings at the same spot are merged into one finding with its clearest picture.

**7. Keeping the AI honest.** 
A language model can write a confident sentence about anything. So models only supply evidence, rules make the decision, and Gemini writes its explanation from the finished record without being able to change it.

**8. When the cloud is not reachable.** 
If Gemini is unavailable (no quota, no network), the local Gemma 4 names the room and components, and the inspection still runs. Only the written analysis is skipped.

---

## 9. The impact we see

| Who | What changes |
|---|---|
| 🏠 **Insurance underwriting** | Verify the real condition of a property before a policy is issued; misrepresented risks show up as findings or coverage gaps. |
| 🏦 **Mortgage lending** | Check the collateral before disbursal: condition grade, valuation impact and a Refer flag when evidence is incomplete. |
| 🧾 **Insurance claims** | Compare the claimed damage with what the video shows; reused or edited photos are flagged before payment. |
| 🔑 **Property buyers** | See the actual condition, a floor plan and a 3D model before buying. |
| 👷 **Inspectors and valuers** | The report is drafted for them, and the re-film list means no second trip. |

What it costs: about US\$0.005 per Gemini call and about US\$0.35 of Gemini per video walkthrough. The Cloud Run GPU is billed only while a job runs.

Responsible use matters here. The system is decision support. It reports visible symptoms and does not make structural-safety claims; locks, fans and window operation are always marked for a manual check; repair costs are indicative ranges; and a qualified surveyor or underwriter makes the final call.

---

## 10. What comes next

- 📱 A guided capture app with **live coverage**, so gaps are filled before the inspector leaves the room
- 🧪 More labelled defect types for the PaliGemma 2 detector, from more properties
- 📄 Document AI to cross-check title deeds, valuation reports and repair invoices against the images
- 🔎 Vertex AI Search over policy wording and lending guidelines for the assistant
- 📈 BigQuery ML for claim-likelihood and collateral-risk scoring across a portfolio

---

## 11. How to set up and run

The app runs on a Windows PC with an NVIDIA GPU. Setup is done once; after that the app starts with one double-click.

### What you need

| | |
|---|---|
| PC | Windows 10 / 11, 64-bit |
| GPU | NVIDIA with 6 GB memory or more (built and tested on an RTX 3050 6 GB laptop), recent NVIDIA driver |
| Disk | about 50 GB free |
| Internet | for the setup, and for Gemini while a video is inspected |
| Gemini API key | from Google AI Studio: https://aistudio.google.com/apikey |
| `uv` | installs Python and the packages: https://docs.astral.sh/uv/ |

Python does not have to be installed first: `uv` downloads the versions it needs (3.11 and 3.10).

### Step 1 — Get the code

```
git clone https://github.com/janithaDassanayake/Xcore_property_inspection_final.git xcore-property-inspection
cd xcore-property-inspection
```

Use a short folder path without spaces, for example `D:\xcore-property-inspection`. All commands below are run from this folder in a Command Prompt.

### Step 2 — Build the three Python environments

Each part has its own environment, because each needs a different PyTorch version. The package lists hold exact versions.

| Environment | Folder | Python | Main packages | Package list |
|---|---|---|---|---|
| App + 3D engine | `app\venv` | 3.11 | PyTorch 2.5.1 + CUDA 12.4, OpenCV 5.0, Open3D 0.19 | `app\requirements.txt` |
| PaliGemma 2 detector | `detector\venv` | 3.11 | PyTorch 2.14.1 + CUDA 12.6, Transformers, PEFT, bitsandbytes | `detector\requirements.txt` |
| Photoreal 3D | `app\splat\venv` | 3.10 | PyTorch 2.4.1 + CUDA 12.4, gsplat 1.5.3 | `app\splat\requirements.txt` |

```
:: 1. App + 3D engine
uv venv --seed --python 3.11 app\venv
uv pip install --python app\venv\Scripts\python.exe --no-deps --index-strategy unsafe-best-match ^
  --extra-index-url https://download.pytorch.org/whl/cu124 -r app\requirements.txt

:: 2. PaliGemma 2 detector
uv venv --seed --python 3.11 detector\venv
uv pip install --python detector\venv\Scripts\python.exe --no-deps --index-strategy unsafe-best-match ^
  --extra-index-url https://download.pytorch.org/whl/cu126 -r detector\requirements.txt

:: 3. Photoreal 3D
uv venv --seed --python 3.10 app\splat\venv
uv pip install --python app\splat\venv\Scripts\python.exe --no-deps --index-strategy unsafe-best-match ^
  --extra-index-url https://download.pytorch.org/whl/cu124 -r app\splat\requirements.txt
uv pip install --python app\splat\venv\Scripts\python.exe --no-deps gsplat-1.5.3+pt24cu124-cp310-cp310-win_amd64.whl
```

The last line installs gsplat 1.5.3 from a wheel built for PyTorch 2.4.1 + CUDA 12.4 on Python 3.10. With the CUDA Toolkit and the Visual Studio C++ build tools installed, `gsplat==1.5.3` can be given in place of the wheel file and is compiled on the PC.

### Step 3 — Put the model files in place

The large model files are not stored in Git. The PaliGemma 2 defect adapter (`detector\models\paligemma2_grades`) is in the repository; the four folders below are added next to the code.

| Folder | What goes in it | Size |
|---|---|---|
| `detector\hf_cache\` | PaliGemma 2 base model `google/paligemma2-3b-pt-448` | 5.8 GB |
| `app\weights\huggingface\` | Depth Anything 3 `depth-anything/DA3-BASE` | 0.5 GB |
| `app\models\gemma4\` | `gemma-4-E4B-it-Q4_0.gguf` and `mmproj-gemma-4-E4B-it-Q8_0.gguf` | 4.9 GB |
| `app\bin\llama.cpp\` | llama.cpp for Windows with CUDA 12 (`llama-server.exe` and its DLLs) | 1.1 GB |

The two Hugging Face models are downloaded with the tool that Step 2 installed. PaliGemma 2 is a gated model: accept its terms on its Hugging Face page and log in first.

```
app\venv\Scripts\hf.exe auth login

set HF_HOME=%CD%\detector\hf_cache
app\venv\Scripts\hf.exe download google/paligemma2-3b-pt-448

set HF_HOME=%CD%\app\weights\huggingface
app\venv\Scripts\hf.exe download depth-anything/DA3-BASE
```

Gemma 4 (the two `.gguf` files) is downloaded from its Hugging Face page, and llama.cpp from its GitHub releases page (the Windows build for CUDA 12, together with its CUDA runtime DLLs).

After this the app uses all four models from these folders, offline.

### Step 4 — Add the Gemini key

```
copy app\.env.example app\.env
```

The key can be typed into `app\.env` (`PI_GEMINI_API_KEY=`) or, more easily, pasted in the app itself in Step 5.

### Step 5 — Start the app

Double-click **`START_APP.bat`** (or run it from the Command Prompt). Keep the black window open; the browser opens the app at http://127.0.0.1:8765. Closing the window stops the app.

On the first start, open **Models & settings**, paste the Gemini API key and press **Save**.

### Step 6 — Inspect a video

1. Open **Video walkthroughs → New walkthrough**.
2. Drop a phone video of a room (about 20 seconds; `sample_videos\` is the place for your test videos).
3. Keep **Advanced** selected and press **Map & inspect video**.
4. Follow the progress on the page. A new video goes through the 3D build (about 25 minutes), the photoreal 3D (about 35 minutes) and the AI inspection (5–20 minutes) on a 6 GB laptop GPU.
5. Click the walkthrough's card to open its results: the grade banner, the list of findings, the 3D model with the findings pinned on it, the coverage map and the report. Clicking a finding moves the 3D view to where the camera stood when it saw that defect and shows the real video frame.

**New inspection** inspects a single photo in the same way, without the 3D part.

### Run from the command line

The same video pipeline runs without the web page:

```
cd app
venv\Scripts\python.exe scripts\inspect_walkthrough.py --video ..\sample_videos\00002.mp4 --run-slam
```

The results are written to `app\data\` and appear in the app under **Video walkthroughs**.

### Settings

All settings are in `app\.env` (`PI_<NAME>=value`) or on the **Models & settings** page.

| Setting | Meaning | Default |
|---|---|---|
| `PI_GEMINI_API_KEY` | Gemini key | empty |
| `PI_GEMINI_MODEL` | Gemini model | `gemini-3.8-flash` |
| `PI_LOCATE_BACKEND` | detector for step 2 | `paligemma` |
| `PI_PALIGEMMA_ADAPTER` / `PI_PALIGEMMA_SCORE` | PaliGemma 2 adapter folder / lowest box score | `paligemma2_grades` / 0.7 |
| `PI_GPU_RESIDENCY` | `swap` = one local model on the GPU at a time (6–8 GB cards); `coexist` = all loaded together (16 GB or more) | `swap` |
| `PI_DA3_MODEL` | Depth Anything 3 model | `DA3-BASE` |
| `PI_DATA_DIR` | where results are stored | `data` |

To start on another port: `app\START_APP.bat 8770`.

### Folder map

```
README.md                  this document
START_APP.bat              starts the app on port 8765
app\                       the web app and the 3D engine
  backend\                 API (FastAPI), inspection pipeline, rules, 3D placement of findings
  frontend\                web pages
  scripts\                 inspect_walkthrough.py (the video pipeline)
  engine3d\                3D engine: depth, SLAM, room model, floor plan
  depth_anything_3\        Depth Anything 3 model code
  splat\                   photoreal 3D (Gaussian splats) and its viewer
  models\ bin\ weights\    Gemma 4, llama.cpp, Depth Anything 3 weights (Step 3)
  data\                    results, 3D builds, uploaded videos
detector\                  PaliGemma 2 defect detector (own environment)
  paligemma_worker.py      the process the app starts
  pg_common.py             model loading, tiled inference, box decoding
  models\paligemma2_grades\  the defect adapter
  hf_cache\                PaliGemma 2 base model (Step 3)
docs\                      pictures and videos of this document
sample_videos\             test videos
```

The `app` and `detector` folders stay next to each other with these names: the app starts the detector from the sibling folder.

---

## Closing

Every lender and insurer already asks for photos. We make those photos, or a short phone video, trustworthy, explainable and ready for a decision. The part we are most proud of is the simplest to describe: the system can say **"I did not see that wall — film it again."**

*Built by Team Xcore with Gemini, PaliGemma 2, Gemma 4 and Google Cloud.*
