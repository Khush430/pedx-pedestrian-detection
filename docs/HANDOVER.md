# PedX — Project Handover

**For:** anyone picking up this project on a new machine with no prior context — you on a
different computer, a teammate, or a supervisor/examiner who wants to run it.

**Last verified:** 29 September 2026, on macOS (Apple Silicon), Python 3.12.14, with all 90
tests passing and the dashboard serving on `http://localhost:8501`.

This document explains what PedX is, how to get it running on any computer, what every file
does, and how the files connect. It is deliberately long; use the table of contents.

---

## Table of contents

1. [What this project is](#1-what-this-project-is)
2. [Current state of the repository](#2-current-state-of-the-repository)
3. [Setting up on a new computer (step by step)](#3-setting-up-on-a-new-computer-step-by-step)
4. [Opening it on localhost](#4-opening-it-on-localhost)
5. [Everyday commands](#5-everyday-commands)
6. [How it was built — design principles](#6-how-it-was-built--design-principles)
7. [Architecture at a glance](#7-architecture-at-a-glance)
8. [Every file, what it does, and what it connects to](#8-every-file-what-it-does-and-what-it-connects-to)
9. [How the pieces connect — the main flows traced end to end](#9-how-the-pieces-connect--the-main-flows-traced-end-to-end)
10. [The research contribution in plain terms](#10-the-research-contribution-in-plain-terms)
11. [Known limitations and gotchas](#11-known-limitations-and-gotchas)
12. [What is not done yet](#12-what-is-not-done-yet)
13. [Troubleshooting](#13-troubleshooting)
14. [Glossary](#14-glossary)

---

## 1. What this project is

**PedX** is an MSc Data Science & AI dissertation project: *real-time pedestrian detection in
dense crowds* (railway stations, shopping centres, parks). Despite the folder being called
"Face detection", it detects **whole pedestrians**, not faces.

It is two things at once:

1. **A benchmark.** It compares one-stage (YOLO11), two-stage (Faster R-CNN) and transformer
   (RT-DETR) detectors on how they trade accuracy against speed in crowded, occluded scenes.
2. **A real-time system.** A webcam / video / RTSP pipeline with detection, ByteTrack identity
   tracking, footfall line-counting, zone occupancy, crowd-density alerts, and a Streamlit
   dashboard.

The research question, and the three sub-questions the code answers:

| | Question | Answered by |
|---|---|---|
| **RQ1** | How does accuracy degrade as crowd density and occlusion increase? | `pedx benchmark` — occlusion-stratified MR⁻² |
| **RQ2** | What is the real accuracy/latency trade-off on commodity hardware? | `pedx benchmark` — latency pass + Pareto plot |
| **RQ3** | Can a *crowd-aware* NMS recover the recall that greedy NMS destroys when people overlap? | `pedx nms-demo`, `pedx simulate-nms`, `pedx ablate-nms` |

### What "the model" actually is

There is **no custom-trained neural network** in this repository yet. Detection uses
off-the-shelf **COCO-pretrained YOLO11 weights** (`yolo11n.pt`, `yolo11s.pt`, downloaded
automatically by Ultralytics). The project's own contribution is not a network — it is:

- the **crowd-aware adaptive NMS** algorithm ([src/pedx/nms/adaptive.py](../src/pedx/nms/adaptive.py)),
  a post-processing step that replaces the standard "delete overlapping boxes" rule;
- a faithful implementation of the **pedestrian evaluation protocol** (MR⁻², Jaccard Index,
  occlusion subsets);
- the **real-time pipeline** (tracking, counting, alerts) and dashboard;
- a **controlled synthetic experiment** that isolates the effect of crowd overlap.

Fine-tuning a detector on CrowdHuman is supported (`pedx train`, Colab notebook) but has not
been run yet — see [§12](#12-what-is-not-done-yet).

---

## 2. Current state of the repository

As of the verification date:

| Item | State |
|---|---|
| Source code | 45 Python files under `src/pedx/` + 3 test files, ~10,700 lines total |
| Tests | `pytest -q` → **90 pass, 2 skip**. The skips are two detector-contract tests that skip when the pretrained YOLO finds nothing in the crude synthetic test frame — expected, not a failure |
| Linter | `ruff check src/` → clean |
| Git | **Zero commits. No remote.** Every file is still untracked (`??` in `git status`). See [§3.2](#32-get-the-code-onto-the-new-machine) — you must commit and push (or zip) before it can be opened elsewhere |
| Virtual env | `.venv/` created by **uv 0.12.5**, Python 3.12.14. Gitignored; recreate with `uv sync` |
| Weights | `yolo11n.pt` (5.6 MB) and `yolo11s.pt` (19.3 MB) sit at the repo root. Gitignored (`*.pt`). Ultralytics re-downloads them on first use |
| Datasets | None downloaded (`data/raw/` is empty). The **synthetic** set has been generated at `data/processed/synthetic/` (gitignored) |
| Reports | `reports/` does not exist yet — no benchmark or `simulate-nms` has been run to completion in this checkout |
| Trained model | None. `assets/` is empty |
| Notebooks | Three notebooks exist; none have saved outputs |

Installed library versions in the current `.venv` (from `pedx doctor`):

| Package | Version |
|---|---|
| Python | 3.12.14 |
| torch | 2.14.0 |
| numpy | 2.5.3 |
| ultralytics | 8.4.143 |
| opencv | 5.0.0 |
| streamlit | 1.63.0 |

Exact pinned versions of everything are in [uv.lock](../uv.lock).

---

## 3. Setting up on a new computer (step by step)

### 3.1 Prerequisites

| Need | Why | How to check |
|---|---|---|
| **Python 3.10, 3.11 or 3.12** | `pyproject.toml` says `>=3.10,<3.13`. **Python 3.13 will not work.** | `python3 --version` |
| **uv** (Python package manager) | Creates the venv and installs the exact locked versions | `uv --version` |
| **git** | To clone the repository | `git --version` |
| Internet on first run | Ultralytics downloads `yolo11s.pt` (~19 MB) if it is not present | — |
| A webcam (optional) | Only for `pedx detect --source 0` and the dashboard's Live tab | — |

Install **uv** if missing:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then close and reopen the terminal so `uv` is on your PATH. uv can also install Python for
you (`uv python install 3.12`) if the machine only has 3.13 or nothing at all.

### 3.2 Get the code onto the new machine

The repository currently has **no commits and no remote**, so it cannot be cloned yet. Do one
of the following **on the current Mac first**.

**Option A — push to GitHub (recommended).** Create an empty repository on GitHub (no README,
no .gitignore), then in the project folder:

```bash
cd "/Users/khush.joshi/Vs code/Face detection"
git status                    # review: .venv, *.pt, data/ must NOT appear (they are gitignored)
git add .
git commit -m "Initial commit: PedX pedestrian detection benchmark and real-time system"
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

Then on the new machine:

```bash
git clone https://github.com/<your-username>/<repo-name>.git pedx
cd pedx
```

> Before the first commit, consider adding `.claude/` to `.gitignore` — it holds local
> Claude Code permission settings that are specific to this Mac.

**Option B — copy the folder (USB / cloud drive).** Copy everything **except**:

- `.venv/` (hundreds of MB, machine-specific — recreate it with `uv sync`)
- `.pytest_cache/`, `.ruff_cache/`, `__pycache__/` (regenerated automatically)
- `data/` (regenerate the synthetic set with `pedx data synth`)
- `yolo11n.pt`, `yolo11s.pt` (optional to copy — they re-download automatically)

### 3.3 Create the environment

In the project folder on the new machine:

```bash
uv sync --extra dev
```

This reads `pyproject.toml` + `uv.lock`, creates `.venv/`, installs Python 3.12 if needed,
and installs every dependency at the exact locked version (torch, ultralytics, opencv,
streamlit, pytest, ruff, jupyter, …). First run takes a few minutes and ~3 GB of disk.

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (cmd)
.venv\Scripts\activate.bat
```

Your prompt should now show `(Face detection)` or `(pedx)`. If you prefer not to activate,
prefix every command with `uv run` — e.g. `uv run pedx doctor`.

> **Windows + NVIDIA GPU:** `uv sync` installs the default PyTorch wheel, which on Windows is
> **CPU-only**. To use the GPU, reinstall torch from PyTorch's CUDA index after syncing —
> pick the `cuXXX` tag that matches your driver from the selector at pytorch.org, e.g.:
>
> ```bash
> uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
> ```
>
> Then confirm `pedx doctor` reports `Compute device: CUDA`.

### 3.4 Verify the installation

Run these three, in order. Each should finish without a traceback.

```bash
pedx doctor        # environment check — device, versions, datasets, weights
pedx nms-demo      # the core research argument in ~2 seconds, no data or GPU needed
pytest -q          # 90 tests, ~1 minute; the first run downloads yolo11n.pt
```

`pedx doctor` prints which compute device was picked:

| Machine | Expected line |
|---|---|
| Apple Silicon Mac | `Compute device: MPS :: Apple arm64 (Metal)` |
| Windows/Linux + NVIDIA | `Compute device: CUDA :: <GPU name>, <N> GB` |
| Anything else | `Compute device: CPU :: …` (works, slower) |

The device is resolved automatically at runtime. Force one with `--device cuda|mps|cpu` on any
command, or set the environment variable `PEDX_DEVICE=cuda`.

### 3.5 Regenerate the synthetic dataset (optional but quick)

```bash
pedx data synth --n-images 200
```

Writes `data/processed/synthetic/` (images, YOLO labels, `annotations.pkl`). Needed for the
notebooks' fallback path and `configs/experiments/smoke.yaml`; not needed for the demos.

---

## 4. Opening it on localhost

The "localhost" part of the project is the **Streamlit dashboard**. It is a web app served by
your own machine; nothing is uploaded anywhere.

### 4.1 Start it

```bash
cd <project folder>
source .venv/bin/activate        # or .venv\Scripts\Activate.ps1 on Windows
pedx dashboard
```

You will see a banner `Launching the PedX dashboard  http://localhost:8501` followed by
Streamlit's own startup lines. A browser tab usually opens automatically. If it does not,
open **http://localhost:8501** yourself.

The terminal stays busy while the dashboard runs. **Stop it with `Ctrl+C`** in that terminal.

### 4.2 Change the port

If 8501 is already taken:

```bash
pedx dashboard --port 8502       # then open http://localhost:8502
```

### 4.3 Run it without the `pedx` wrapper

`pedx dashboard` is just a thin wrapper around Streamlit. The equivalent direct command is:

```bash
python -m streamlit run src/pedx/app/dashboard.py --server.port 8501
```

### 4.4 Run it in the background (advanced)

```bash
nohup pedx dashboard > dashboard.log 2>&1 &
# check it is up:
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8501     # expect 200
# stop it later:
pkill -f "streamlit run"
```

### 4.5 What you will see — the four tabs

| Tab | What it does | Needs |
|---|---|---|
| **Live** | Webcam / uploaded video / RTSP with tracking, counting line, crowd alerts, live FPS chart | Camera permission for webcam; a model download on first use |
| **Why NMS fails** | Interactive sliders: drag people closer together and watch greedy NMS delete one. The best 30-second explanation of RQ3 | Nothing — fully synthetic |
| **Compare on an image** | Upload a crowded photo; runs inference **once** and shows two NMS algorithms side by side on identical candidates | A model download on first use |
| **Results** | Shows the figures in `reports/figures/` if a benchmark / `simulate-nms` has been run; otherwise tells you the commands to generate them | `reports/` |

The sidebar chooses the detector (`yolo11n/s/m.pt`, `rtdetr-l.pt`, or a path to your own
weights), device, inference size, thresholds, NMS algorithm, and tracking options.

### 4.6 Harmless warnings you will see in the terminal

Streamlit 1.63 prints `Please replace use_container_width with width` several times. These are
deprecation warnings from five `st.image(..., use_container_width=True)` /
`st.dataframe(..., use_container_width=True)` calls in
[dashboard.py](../src/pedx/app/dashboard.py). They do not affect behaviour. The fix, when
someone wants it, is to replace `use_container_width=True` with `width="stretch"`.

---

## 5. Everyday commands

All commands assume the venv is activated (or prefix with `uv run`). Run `pedx --help` or
`pedx <command> --help` for every flag.

### Demos — need no dataset, no GPU, no download

```bash
pedx doctor                                  # environment check
pedx nms-demo                                # 2 people at IoU 0.65 through 7 NMS variants
pedx nms-demo --iou 0.75 --threshold 0.6     # change the geometry
pedx simulate-nms                            # the controlled RQ3 experiment (~90 s) -> reports/
pedx dashboard                               # localhost:8501
```

### Live detection

```bash
pedx detect --source 0                          # webcam, greedy NMS, ByteTrack on
pedx detect --source 0 --nms crowd-aware        # webcam with the proposed method
pedx detect --source 0 --heatmap                # add a crowd-density heatmap
pedx detect --source 0 --no-track               # detection only, no identities
pedx detect --source clip.mp4 --save out.mp4    # process a video file, write annotated output
pedx detect --source photo.jpg                  # a single still image
pedx detect --source frames_dir/                # a folder of images (how MOT sequences are stored)
pedx detect --source rtsp://user:pass@host/stream
pedx detect --source 0 --model yolo11n.pt --imgsz 416 --conf 0.4   # faster, less accurate
```

Press **`q`** or **Esc** in the video window to stop. On macOS the first run asks for camera
permission for your terminal app (System Settings › Privacy & Security › Camera).

### Data

```bash
pedx data list                                  # the four datasets, roles, download URLs
pedx data synth --n-images 200                  # generate the synthetic set
pedx data prepare --dataset crowdhuman          # convert a downloaded dataset -> YOLO + COCO
pedx data prepare --dataset mot --root data/raw/MOT20
pedx data stats --dataset crowdhuman --split val   # the crowd statistics that motivate the study
pedx data stats --dataset synthetic
```

Download instructions for real datasets are in [docs/DATASETS.md](DATASETS.md).
**MOT20 needs no registration**; CrowdHuman and WiderPerson do.

### Experiments (need a real dataset)

```bash
pedx benchmark  --config configs/experiments/benchmark_suite.yaml          # RQ1 + RQ2
pedx benchmark  --config configs/experiments/benchmark_suite.yaml --models yolo11n,yolo11s --max-images 200
pedx ablate-nms --config configs/experiments/nms_ablation.yaml             # RQ3 on real data
pedx ablate-nms --config configs/experiments/smoke.yaml                    # 1-minute smoke run on synthetic
```

### Training (use Colab/CUDA — see `notebooks/02_train_colab.ipynb`)

```bash
pedx train --data data/processed/crowdhuman/yolo/data.yaml --model yolo11s.pt --epochs 50
pedx train --config configs/experiments/benchmark_suite.yaml --model yolo11s --data <data.yaml>
pedx train ... --resume                          # continue an interrupted run
```

Best weights land in `runs/train/<name>/weights/best.pt` and are copied to
`assets/<name>_best.pt`. Use them with `pedx detect --model assets/<name>_best.pt`.

### Quality checks

```bash
pytest -q                     # 90 tests
ruff check src/ tests/        # lint
ruff check --fix src/ tests/  # auto-fix imports/formatting issues
```

---

## 6. How it was built — design principles

Understanding these makes every file below predictable.

1. **One shared data type.** Every detector returns a `Detections` object; every dataset
   converter produces `ImageAnnotation`/`GroundTruthBox` records
   ([core/types.py](../src/pedx/core/types.py)). Boxes are always `xyxy` pixels, origin
   top-left. Because of this, the NMS variants, evaluators, tracker and renderer compose with
   no adapter code.

2. **Detectors behind one interface, with two prediction paths.**
   `Detector.predict()` = normal inference with the framework's own NMS.
   `Detector.predict_raw()` = inference with suppression **disabled**, returning every candidate
   box. RQ3 needs the raw path: to compare NMS algorithms fairly, every algorithm must see the
   identical candidate set.

3. **Inference once, suppress many.** The ablation runs the network once per image, caches the
   raw candidates, and applies each NMS variant to the same cached input. Faster, and it stops
   non-determinism leaking into a comparison meant to isolate post-processing.

4. **Config-driven reproducibility.** Experiments are YAML files under `configs/`, with a
   `_base_` inheritance key so `yolo11m.yaml` can say "same as yolo11s but bigger" in three
   lines. Every run writes its fully resolved config next to its results.

5. **The pedestrian protocol, done correctly.** MR⁻² (log-average miss rate) rather than mAP,
   with the three details that reimplementations get wrong handled explicitly: ignore regions
   matched by IoA not IoU; out-of-subset ground truth *ignored* not deleted; greedy matching
   that prefers real ground truth over ignore regions. Each has a dedicated test.

6. **Honest speed measurement.** Device synchronisation before every timing sample, warm-up
   frames discarded, p50/p95/p99 reported (not just mean), NMS timed as its own stage.

7. **Live vs offline sources behave differently on purpose.** A camera drops stale frames so
   latency cannot pile up; a file processes every frame so metrics are exact.

8. **Own implementations of algorithms under study.** Greedy NMS, Soft-NMS, Cluster-NMS,
   ByteTrack and the Kalman filter are written in the repo (NumPy/SciPy) rather than imported,
   so all variants share one style, one input format, and no framework differences confound
   the comparison.

9. **Everything reachable from one CLI.** `pedx` (Typer) is the single entry point; the
   dashboard and notebooks call the same library functions the CLI does.

10. **Heavy dependencies imported lazily.** Inside CLI commands, `torch`/`ultralytics`/`cv2`
    are imported at call time so `pedx --help` and `pedx nms-demo` start instantly.

---

## 7. Architecture at a glance

### Package layers (arrows = "imports from")

```
                          ┌──────────────────────────┐
                          │   cli.py   (pedx command) │      app/dashboard.py (Streamlit)
                          └────────────┬─────────────┘             │
          ┌──────────┬──────────┬──────┴──────┬──────────┬─────────┘
          ▼          ▼          ▼             ▼          ▼
      ┌───────┐  ┌───────┐  ┌────────┐   ┌────────┐  ┌───────┐
      │ data/ │  │ eval/ │  │  rt/   │   │ train/ │  │ nms/  │
      └───┬───┘  └───┬───┘  └───┬────┘   └───┬────┘  └───┬───┘
          │          │          │  ┌──────────┘          │
          │          ▼          ▼  ▼                     │
          │      ┌─────────┐ ┌────────┐                  │
          │      │ models/ │ │ track/ │                  │
          │      └────┬────┘ └───┬────┘                  │
          └───────────┴──────────┴───────────────────────┘
                                 ▼
                          ┌────────────┐
                          │   core/    │   config, device, logging, types
                          └────────────┘
```

- **core/** depends on nothing internal. Everything depends on core.
- **nms/** depends only on `core.types` (and `nms/ops.py` depends on nothing but NumPy).
- **models/** depends on core.
- **track/** depends on core + `nms/ops.py` (for IoU).
- **data/** depends on core + `nms/ops.py` (box format conversion) + lazily `eval/coco_eval.py`.
- **eval/** depends on core, nms, models.
- **rt/** depends on core, models, nms, track.
- **train/** depends on core.
- **cli.py** and **app/** depend on everything, lazily.

### The real-time data flow

```
 camera / file / RTSP / image dir
          │  rt/source.py  (VideoSource, ImageDirectorySource, SingleImageSource)
          ▼
   _ThreadedReader  (background thread; drops stale frames if live)
          │
          ▼
   Detector.predict()            ──or──   Detector.predict_raw() ─► nms.apply_nms(variant)
   (framework NMS)                        (raw candidates)           (crowd-aware etc.)
          │                                                              │
          └──────────────────────────► Detections ◄──────────────────────┘
                                          │
                                          ▼
                           track/bytetrack.py  ByteTracker.update()   ─► track_ids
                                          │
                     ┌────────────────────┼────────────────────┐
                     ▼                    ▼                    ▼
              LineCounter           ZoneCounter        CrowdDensityMonitor
              (footfall in/out)     (occupancy/dwell)   (level + surge alerts)
                     └────────────────────┼────────────────────┘
                                          ▼
                              rt/viz.py  (boxes, trails, heatmap, HUD, banner)
                                          │
                                          ▼
                       cv2.imshow window  /  --save mp4  /  Streamlit image slot
```

### The evaluation data flow

```
 configs/experiments/*.yaml ─► core/config.py ExperimentConfig.from_yaml()
                                         │
 data/raw/<dataset> ─► data/registry.load_dataset() ─► data/converters/*.py ─► {image_id: ImageAnnotation}
                                         │
                       models/factory.build_detector() ─► Detector.load()
                                         │
                eval/benchmark.run_inference()  ─► {image_id: Detections}
                                         │
      ┌──────────────────────────────────┼─────────────────────────────────┐
      ▼                                  ▼                                 ▼
 eval/miss_rate.py                  eval/coco_eval.py                 eval/speed.py
 MR⁻² per subset, recall, JI        AP via pycocotools                p50/p95 latency, FPS
      └──────────────────────────────────┼─────────────────────────────────┘
                                         ▼
                 eval/report.py ─► reports/results.{json,md,tex}, reports/figures/*.{png,pdf,csv}
```

---

## 8. Every file, what it does, and what it connects to

Paths are relative to the project root. "Imports" lists internal PedX modules only;
"Used by" lists the internal callers.

### 8.1 Root files

| File | What it is |
|---|---|
| [README.md](../README.md) | Project overview, research question, metrics, headline RQ3 result, quick start, layout, hardware table, known limitations. Read this first after this handover. |
| [pyproject.toml](../pyproject.toml) | Package definition. Name `pedx`, version 0.1.0, Python `>=3.10,<3.13`. Lists runtime deps (torch, torchvision, numpy, opencv, pillow, scipy, ultralytics, pycocotools, lapx, pyyaml, typer, rich, tqdm, pandas, matplotlib, seaborn, tabulate, streamlit), optional `dev` (pytest, pytest-cov, ruff, ipykernel, jupyter) and `export` (onnx, onnxruntime, onnxslim) groups. Declares the console script **`pedx = "pedx.cli:app"`** — that is why typing `pedx` runs `src/pedx/cli.py`. Build backend hatchling; ruff config (line length 100); pytest config (`testpaths = tests`). |
| [uv.lock](../uv.lock) | Exact resolved versions of every dependency (517 KB). `uv sync` reads this so every machine gets identical packages. Do not edit by hand. |
| [.gitignore](../.gitignore) | Excludes `.venv/`, caches, `data/raw/`, `data/processed/`, all `*.pt/*.pth/*.onnx` weights (except `assets/*.pt`), `runs/`, `reports/**/*.png|pdf`, editor folders. |
| `yolo11n.pt`, `yolo11s.pt` | COCO-pretrained YOLO11 nano (5.6 MB) and small (19.3 MB) weights, auto-downloaded by Ultralytics on first use and cached here. Gitignored. `pedx doctor` lists them under "Local weights". |
| `.claude/settings.local.json` | Claude Code tool-permission allowlist for this Mac. Not part of the project; safe to ignore or gitignore. |
| `.venv/` | The virtual environment (uv-managed, Python 3.12.14). Gitignored; recreate with `uv sync --extra dev`. |
| `.pytest_cache/`, `.ruff_cache/` | Tool caches. Safe to delete. |
| `assets/` | Empty. Destination for fine-tuned weights (`<run>_best.pt`) copied by `pedx train`; `pedx doctor` and the detectors search it. `assets/*.pt` is **not** gitignored, so trained weights placed here would be committed. |
| `data/raw/` | Empty. Where downloaded datasets go (`data/raw/crowdhuman`, `data/raw/MOT20`, …). Gitignored. |
| `data/processed/synthetic/` | Generated by `pedx data synth`: `images/*.jpg`, `yolo/{images,labels}/{train,val}`, `yolo/data.yaml`, `annotations.pkl`. Gitignored. |

### 8.2 `src/pedx/` — package root

#### [src/pedx/\_\_init\_\_.py](../src/pedx/__init__.py) (23 lines)
Package docstring (research question and entry points) and `__version__ = "0.1.0"`.
`pedx doctor` reads `__version__`.

#### [src/pedx/cli.py](../src/pedx/cli.py) (1,111 lines) — **the hub**
The `pedx` command, built with Typer. Defines two Typer apps: `app` (top level) and
`data_app` (mounted as `pedx data`). Every command calls `setup_logging()` first and imports
its heavy dependencies lazily.

| Command | What it does | Calls into |
|---|---|---|
| `doctor` | Prints package versions, resolved device, dataset presence, local weights | `core.device.resolve_device`, `data.registry.DATASET_INFO` |
| `nms-demo` | Builds 2 people (100×300 px) at a chosen IoU each with a near-duplicate, runs 7 NMS variants, prints a verdict table | `nms.apply_nms`, `nms.adaptive.estimate_density`, `nms.ops.pairwise_iou` |
| `simulate-nms` | The controlled RQ3 experiment: for each designed overlap level, generate crowd annotations, **simulate** detector candidates, run every NMS configuration, compute MR⁻² on the Heavy subset, print 3 tables (full grid, ours-vs-best-fixed-greedy, regime analysis over γ), plot, write JSON | `data.synthetic.generate_crowd_image` / `simulate_dataset_detections`, `eval.miss_rate.evaluate_all_subsets`, `eval.report.plot_overlap_sensitivity`, `nms.apply_nms` |
| `data list` | Table of datasets + download URLs | `data.registry.describe_datasets` |
| `data synth` | Generate synthetic images, stats, YOLO export (75/25 split), `annotations.pkl` | `data.synthetic.generate_dataset`, `data.export.*` |
| `data prepare` | Load a downloaded dataset via its converter, print stats, export YOLO train/val + COCO val JSON | `data.registry.load_dataset`, `data.export.*` |
| `data stats` | Crowd statistics for a dataset split (persons/img, heights, visibility, overlapping pairs) | `data.registry.load_dataset`, `data.export.dataset_statistics` |
| `detect` | Real-time detection on camera/video/image/dir/RTSP with optional custom NMS, tracking, heatmap, save; prints a latency summary at the end | `models.factory.build_from_name`, `rt.pipeline.RealTimePipeline`, `rt.source.open_source` |
| `train` | Fine-tune an Ultralytics model from flags or an experiment YAML | `train.train_ultralytics.train_ultralytics` |
| `benchmark` | RQ1+RQ2: load dataset, benchmark each model in the config, print results table, write report | `data.registry.load_dataset`, `eval.benchmark.benchmark_model`, `eval.report.write_report` |
| `ablate-nms` | RQ3 on real data: raw inference once, every NMS variant, density-proxy validation, figure + md/tex/json | `eval.benchmark.run_nms_ablation` / `validate_density_proxy`, `eval.report.plot_nms_ablation` / `to_markdown_table` / `to_latex_table` |
| `dashboard` | `subprocess.run([python, "-m", "streamlit", "run", "src/pedx/app/dashboard.py", "--server.port", port, ...])` | `app/dashboard.py` |

### 8.3 `src/pedx/core/` — foundations (no internal dependencies)

#### [core/\_\_init\_\_.py](../src/pedx/core/__init__.py)
Re-exports the public names of the four modules below.

#### [core/config.py](../src/pedx/core/config.py) (238 lines)
YAML-backed configuration.
- Path constants: `PROJECT_ROOT` (three levels above this file), `CONFIG_DIR = configs/`,
  `DATA_DIR = data/`, `RUNS_DIR = runs/`.
- `load_yaml()`, `_deep_merge()`, **`resolve_yaml()`** — loads a YAML and honours a top-level
  `_base_:` key (string or list) for inheritance, resolved relative to the child file.
- **`from_dict(cls, data)`** — builds a (nested) dataclass from a dict; unknown keys are
  collected into the dataclass's `extra` dict instead of being dropped. Uses
  `typing.get_type_hints` because `from __future__ import annotations` makes annotations
  strings.
- Dataclasses: **`ModelConfig`** (name, backend `ultralytics|torchvision`, weights, imgsz,
  conf=0.001, iou=0.65, max_det=300, half, family, extra), **`TrainConfig`** (epochs, batch,
  lr, augmentation knobs, seed…), **`DatasetConfig`** (name, converter, root, box_source
  `full|visible`, min_height=20, url, notes, extra), **`EvalConfig`** (fppi_range=(1e-2,1),
  n_fppi_points=9, iou_threshold=0.5, subsets), **`ExperimentConfig`** (name, dataset, models,
  train, eval, device, seed, extra) with `from_yaml()` (accepts `dataset: crowdhuman` and
  `models: [yolo11s, …]` shorthands that resolve to `configs/datasets/*.yaml` and
  `configs/models/*.yaml`), `to_dict()`, `save()`.
- **Used by:** cli, models, eval, train, data.

#### [core/device.py](../src/pedx/core/device.py) (133 lines)
Device resolution that behaves identically on Apple Silicon (MPS), NVIDIA (CUDA) and CPU.
- **`DeviceInfo`** frozen dataclass: `torch_device`, `ultralytics_arg` (`"0"`, `"mps"`, `"cpu"`),
  name, backend, `supports_amp`, `supports_half`, `total_memory_gb`.
- **`resolve_device(prefer=None)`** — `None`/`"auto"` picks CUDA → MPS → CPU; explicit
  `"cuda"`, `"cuda:1"`, `"mps"`, `"cpu"` raise if unavailable (fail loudly rather than silently
  train on CPU). Env var **`PEDX_DEVICE`** is the default when not given.
- **`synchronize(device)`** — blocks until queued GPU work finishes; essential for honest
  latency numbers. **`empty_cache(device)`**.
- MPS is marked `supports_amp=False, supports_half=False` on purpose (fp16 produces NaNs in
  torchvision Faster R-CNN on Metal).
- **Used by:** cli, models, eval.speed, eval.benchmark, train, app.

#### [core/logging.py](../src/pedx/core/logging.py) (139 lines)
One shared Rich console and logging setup.
- `console` — a Rich `Console` with a theme (`info`, `good`, `warn`, `bad`, `metric`, `dim`).
- **`setup_logging(level, log_file)`** — configures root logging once with a `RichHandler`
  (markup **off** for log records so `[train]` is not eaten as a style tag), quiets
  ultralytics/matplotlib/PIL, optionally adds a file handler.
- `get_logger(name)`, **`banner(title, subtitle)`** (a rule + subtitle), **`print_table(title,
  columns, rows, highlight_col, higher_is_better)`** (right-aligns numeric columns, bolds the
  best row), **`die(message)`** (print error + `sys.exit`).
- **Used by:** every module that logs; cli uses `banner`, `print_table`, `die`, `console`.

#### [core/types.py](../src/pedx/core/types.py) (153 lines)
The shared data structures. Box convention everywhere: `xyxy`, absolute pixels, origin top-left.
- **`Detections`** — `boxes (N,4) float32`, `scores (N,)`, `labels (N,) int32` (always 0:
  single class), optional `track_ids (N,) int64`. Validates shapes in `__post_init__`. Methods:
  `empty()`, `filter_by_score()`, `top_k()`, `__getitem__` (boolean/index mask → new
  Detections), `areas`, `heights`, `clip_to_image()`.
- **`GroundTruthBox`** — `box`, optional `visible_box`, `ignore` flag, `occlusion` (visibility
  fraction, 1.0 = fully visible), `label`, `extra` dict; `height`, `width`.
- **`ImageAnnotation`** — `image_id`, `file_name`, `width`, `height`, `boxes: list[GroundTruthBox]`,
  `source`; `n_valid` (non-ignore count), `crowd_density`.
- **Used by:** everything.

### 8.4 `src/pedx/nms/` — the suppression variants (RQ3's subject)

#### [nms/\_\_init\_\_.py](../src/pedx/nms/__init__.py) (156 lines) — the dispatcher
- **`NMS_VARIANTS`** dict of key → human label: `greedy`, `soft-gaussian`, `soft-linear`,
  `cluster`, `cluster-diou`, `crowd-aware` (ours), `crowd-aware-hard` (ours, no soft decay),
  `none` (upper-bound recall).
- **`apply_nms(detections, variant, iou_threshold=0.65, max_det=300, score_threshold=0.001,
  **kwargs) -> (Detections, extras)`** — the single entry point every caller uses. Routes to
  the right implementation, re-attaches rescored confidences for Soft-NMS/crowd-aware, and
  returns diagnostics (`n_in`, `n_out`, and for crowd-aware `mean_density`, `crowded_fraction`).
  Unknown variant → `ValueError` (never silently falls back to greedy).
- **Used by:** cli (`nms-demo`, `simulate-nms`), eval.benchmark, eval.speed, rt.pipeline,
  app.dashboard, tests.

#### [nms/ops.py](../src/pedx/nms/ops.py) (137 lines)
Pure-NumPy box geometry, no torch.
`box_areas`, **`pairwise_iou(a, b)`**, **`pairwise_ioa(a, b)`** (intersection over area of *a*,
asymmetric — the right measure for ignore regions), `pairwise_diou_penalty` (centre-distance
term for DIoU), `xywh_to_xyxy`, `xyxy_to_xywh` (COCO), **`xyxy_to_cxcywh_norm`** (YOLO label
format, clipped to the image), `occlusion_ratio(full, visible)`.
**Used by:** every nms module, eval.miss_rate, eval.coco_eval, data.export, track.bytetrack.

#### [nms/greedy.py](../src/pedx/nms/greedy.py) (63 lines)
**`greedy_nms(boxes, scores, iou_threshold=0.65, max_det=300) -> keep indices`** — the classic
baseline: take the top-scoring box, delete everything overlapping it above the threshold,
repeat. Written explicitly (not `torchvision.ops.nms`) so all variants share one style.

#### [nms/soft.py](../src/pedx/nms/soft.py) (84 lines)
**`soft_nms(boxes, scores, method="gaussian"|"linear", sigma=0.5, iou_threshold=0.3,
score_threshold, max_det) -> (keep, decayed_scores)`** — Bodla et al. 2017: decay overlapping
scores instead of deleting. Callers **must** use the returned scores.

#### [nms/cluster.py](../src/pedx/nms/cluster.py) (79 lines)
**`cluster_nms(boxes, scores, iou_threshold, max_det, n_iter=10, use_diou=True, diou_beta=0.6,
use_spm=False)`** — Zheng et al. 2020 matrix formulation; converges to greedy's answer, with
optional DIoU (centre-distance penalty preserves side-by-side people) and score-penalty terms.

#### [nms/adaptive.py](../src/pedx/nms/adaptive.py) (308 lines) — **the contribution**
- **`estimate_density(boxes, scores, centre_sep_threshold=0.12, min_neighbour_score=0.05,
  reduce="max")`** — per-box local crowd density estimated *geometrically from the pre-NMS
  candidates* (no extra network): the max IoU with any neighbour whose centre is displaced by
  more than τc, **normalised per axis** by the box's own width/height (crucial for tall thin
  pedestrian boxes), and whose score is credible. Concentric duplicates are excluded from the
  estimate.
- **`crowd_aware_nms(boxes, scores, iou_threshold=0.55, max_iou_threshold=0.90, max_det,
  centre_sep_threshold, min_neighbour_score, soft_decay_in_crowds=True, sigma=0.5,
  score_threshold, density_gate=0.45, return_density=False)`** — greedy NMS whose threshold
  for each retained box is `clip(max(iou_threshold, density), iou_threshold, max_iou_threshold)`
  (Adaptive-NMS, Liu et al. 2019, but training-free). Where density exceeds `density_gate`,
  overlapping boxes are Gaussian-decayed instead of deleted (`crowd-aware`); with
  `soft_decay_in_crowds=False` they are deleted (`crowd-aware-hard`).
- **`density_estimate_quality(pred_boxes, pred_scores, gt_boxes)`** — Pearson/Spearman/MAE of
  the estimated density vs true ground-truth density, so the dissertation can *report* rather
  than assert that the proxy is valid.
- **Used by:** nms dispatcher, cli `nms-demo`, eval.benchmark.validate_density_proxy,
  app.dashboard, tests.

### 8.5 `src/pedx/models/` — detectors behind one interface

#### [models/\_\_init\_\_.py](../src/pedx/models/__init__.py)
Re-exports `Detector`, `ModelMeta`, `resolve_weights`, `BACKENDS`, `build_detector`,
`build_from_name`, `TorchvisionDetector`, `UltralyticsDetector`.

#### [models/base.py](../src/pedx/models/base.py) (141 lines)
- **`ModelMeta`** — name, family (`one-stage|two-stage|transformer`), backend, weights,
  `n_params_m`, input_size, notes. Shown in results tables.
- **`Detector`** (ABC) — constructor takes `ModelConfig` + `DeviceInfo`. Abstract:
  **`load()`** (separate from `__init__` so a benchmark can construct all wrappers cheaply and
  load one at a time), **`unload()`**, **`predict(image_bgr, **overrides)`** (framework NMS on),
  **`predict_raw(image_bgr, **overrides)`** (suppression disabled), `_build_meta()`. Concrete:
  `predict_batch()` (loops by default), `meta`, `name`, context-manager support.
- **`resolve_weights(weights, search_dirs)`** — existing path → file found in `runs/`,
  `assets/`, `weights/` → bare name passed through (Ultralytics downloads it).
- **Used by:** both adapters, factory, eval.benchmark, rt.pipeline.

#### [models/factory.py](../src/pedx/models/factory.py) (85 lines)
- `BACKENDS = {"ultralytics": UltralyticsDetector, "torchvision": TorchvisionDetector}`.
- **`build_detector(config, device_info=None, load=True)`** — instantiate (and optionally load)
  from a `ModelConfig`; logs the parameter count.
- **`build_from_name(name, device, imgsz, conf, iou, max_det)`** — ad-hoc builder used by
  `pedx detect` and the dashboard; routes torchvision architecture names to torchvision,
  everything else to Ultralytics.
- **Used by:** cli `detect`, eval.benchmark, app.dashboard, tests.

#### [models/ultralytics_adapter.py](../src/pedx/models/ultralytics_adapter.py) (186 lines)
**`UltralyticsDetector`** — wraps `ultralytics.YOLO` or `ultralytics.RTDETR` (chosen by
`"rtdetr"` in the weights/name).
- `load()` resolves weights, moves the model to the device once, and inspects the class names:
  ≤2 classes → our own single-class fine-tune (no filtering); otherwise filter to the `person`
  class (COCO id 0).
- `_run()` is the shared inference path; `predict()` pops `iou` from overrides (a real bug fix —
  see tests/test_models.py); **`predict_raw()`** sets `iou=1.0` (`NO_NMS_IOU`, never fires),
  `conf=0.001`, `max_det≥1000`. RT-DETR is NMS-free so its "raw" output is just its query set.
- `predict_batch()` — genuine batched inference. `_build_meta()` counts parameters.

#### [models/torchvision_adapter.py](../src/pedx/models/torchvision_adapter.py) (210 lines)
**`TorchvisionDetector`** — wraps torchvision detection models: `SUPPORTED` covers
`fasterrcnn_resnet50_fpn_v2`, `fasterrcnn_resnet50_fpn`, `fasterrcnn_mobilenet_v3_large_fpn`,
`retinanet_resnet50_fpn_v2`, `fcos_resnet50_fpn`, `ssd300_vgg16`,
`ssdlite320_mobilenet_v3_large`. `FAMILY` maps prefixes to one-/two-stage.
- `load()` builds with COCO `DEFAULT` weights, or a fine-tuned checkpoint from
  `config.extra["checkpoint"]`; widens `detections_per_img` to `max_det` (torchvision's default
  100 is below a crowded frame's person count).
- `_configure_postprocessing()` sets score/NMS thresholds across the differing torchvision APIs
  (`roi_heads` for Faster R-CNN, attributes on the model for RetinaNet/SSD).
- `_to_tensor()` BGR→RGB float CHW; deliberately no pre-resize/normalise (torchvision does it).
- `_run()` filters to COCO label **1** (person; torchvision is 1-based). `predict_raw()` sets
  `nms_thresh=1.0` — but **cannot disable the RPN's own NMS** in Faster R-CNN (a documented
  limitation).

### 8.6 `src/pedx/data/` — datasets in, unified annotations out

#### [data/\_\_init\_\_.py](../src/pedx/data/__init__.py)
Re-exports converters, export helpers, registry and synthetic functions.

#### [data/registry.py](../src/pedx/data/registry.py) (171 lines)
- **`load_synthetic(root, …)`** — reads `annotations.pkl` written by `pedx data synth` (never
  regenerates, so boxes match the JPEGs on disk).
- **`CONVERTERS`** = `{crowdhuman, widerperson, mot, synthetic}` → callables.
- **`DATASET_INFO`** — role, persons/img, download URL, manual?, size, note for each dataset;
  printed by `pedx doctor` and `pedx data list`.
- **`load_dataset(config: DatasetConfig, split, max_images, **overrides)`** — the one entry
  point: checks the root exists (raises with download instructions), assembles kwargs from the
  config (`min_height`, `extra`, `box_source` for CrowdHuman only), drops kwargs the chosen
  converter does not accept, calls it.
- `describe_datasets()` rows for the CLI table.
- **Used by:** cli (`doctor`, `data *`, `benchmark`, `ablate-nms`), notebooks.

#### [data/export.py](../src/pedx/data/export.py) (270 lines)
- `_link_or_copy()` — hard-links images into the YOLO layout (CrowdHuman is ~3 GB per split;
  copying would double it), falls back to copy across filesystems.
- **`export_yolo(annotations, source_root, output_root, split, include_ignore_as_background=True,
  class_id=0)`** — writes `images/<split>/` + `labels/<split>/*.txt` in normalised centre format.
  Ignore regions are omitted from labels (YOLO has no "ignore" — a documented compromise).
- **`write_yolo_dataset_yaml(output_root, splits, class_names, name)`** — writes `data.yaml`
  with an **absolute** `path` (relative paths are the usual "dataset not found" on Colab).
- **`export_coco(annotations, output_path, include_ignore=True)`** — COCO JSON via
  `eval.coco_eval.annotations_to_coco`.
- **`split_annotations(annotations, val_fraction, seed)`** — reproducible train/val split
  (keys sorted before shuffling). Note: for video (MOT) split by *sequence*, not frame.
- **`dataset_statistics(annotations)`** — n_images, n_boxes, persons/img (mean/median/max),
  height stats, `frac_height_under_50px`, `mean_visibility`, `frac_heavily_occluded`,
  **`mean_overlapping_pairs`** (pairs at IoU>0.5 per image — the number that motivates the
  study), `mean_max_pair_iou`.
- **Used by:** cli `data synth/prepare/stats`, notebooks.

#### [data/synthetic.py](../src/pedx/data/synthetic.py) (400 lines)
The controlled-density synthetic benchmark.
- `_draw_figure()` — a crude head/torso/legs figure; returns its tight box.
- **`generate_crowd_image(width, height, n_people, target_overlap, person_height_range, rng)
  -> (bgr_image, [GroundTruthBox])`** — places figures so each overlaps its predecessor by
  roughly `target_overlap` IoU (`overlap_w = 2·w·IoU/(1+IoU)`). Visibility is *emergent*:
  `_assign_visibility()` rasterises later figures over earlier ones. `visible_box` is
  deliberately left `None` (setting it would silently empty the Heavy subset).
- **`generate_dataset(output_root, n_images, overlap_levels=(0,0.3,0.5,0.7), people_range,
  width, height, seed)`** — writes JPEGs and returns annotations tagged with
  `extra["overlap_level"]`.
- **`simulate_detections(annotation, n_candidates=4, localisation_sigma=0.02,
  cloud_spread_growth=0.4, peak_score=0.92, occlusion_penalty=1.1, miss_probability=0.03,
  n_false_positives=2, rng)`** — simulates a detector's **pre-NMS candidate cloud** for one
  image: per person, 4 jittered candidates whose top score is `peak · visibility^γ`
  (`occlusion_penalty` = γ), plus background false positives. This is what `simulate-nms` and
  the dashboard's NMS explorer use instead of a real network — see limitation 1 in
  [§11](#11-known-limitations-and-gotchas).
- `simulate_dataset_detections(annotations, seed, **kwargs)`, `group_by_overlap_level()`.
- **Used by:** cli (`data synth`, `simulate-nms`), app.dashboard, tests, notebooks.

#### [data/converters/\_\_init\_\_.py](../src/pedx/data/converters/__init__.py)
Re-exports the three converters.

#### [data/converters/crowdhuman.py](../src/pedx/data/converters/crowdhuman.py) (221 lines)
**`convert_crowdhuman(root, split, box_source="full"|"visible", min_height, max_images)`** —
parses `annotation_<split>.odgt` (one JSON per line) into `ImageAnnotation`s. Handles: amodal
`fbox` (kept intact, not clipped), `vbox` as `visible_box`, occlusion = `area(vbox)/area(fbox)`,
`tag=="mask"` and `extra.ignore` → ignore regions, boxes under `min_height` → ignore (not
deleted). Reads image size via PIL header only. Raises `FileNotFoundError` with download
instructions.

#### [data/converters/widerperson.py](../src/pedx/data/converters/widerperson.py) (189 lines)
**`convert_widerperson(root, split, min_height, rider_policy="ignore"|"person"|"drop",
max_images)`** — parses `Annotations/<image>.jpg.txt`. Class codes 1 pedestrian, 2 rider,
3 partially-visible (assigned visibility 0.42, mid-Heavy band), 4/5 ignore/crowd. Riders are
ignored by default because CrowdHuman labels cyclists as persons and WiderPerson does not.

#### [data/converters/mot.py](../src/pedx/data/converters/mot.py) (232 lines)
- `read_sequence_info()` — parses `seqinfo.ini` (frame size, rate).
- **`convert_mot_sequence(sequence_dir, min_height, min_visibility, frame_stride)`** — parses
  `gt/gt.txt` rows `frame, track_id, x, y, w, h, conf, class, visibility`; only class 1 is a
  target, all other classes (`CLASS_MAP`) are ignore regions; visibility is used directly.
- **`convert_mot(root, split, sequences, min_height, frame_stride, max_images)`** — all
  sequences in `root/<split>/`.

### 8.7 `src/pedx/eval/` — metrics, speed, reporting

#### [eval/\_\_init\_\_.py](../src/pedx/eval/__init__.py)
Re-exports the public API of the modules below.

#### [eval/miss_rate.py](../src/pedx/eval/miss_rate.py) (400 lines) — **the primary metric**
- **`STANDARD_SUBSETS`** = Reasonable (h≥50, vis≥0.65), Small (50–75 px), Heavy (vis 0.20–0.65),
  All (h≥20, vis≥0.20).
- `MatchResult` — pooled scores, is_tp flags, `n_gt`, `n_images`.
- **`build_subset_masks(annotation, min_h, max_h, min_vis, max_vis) -> (gt_boxes, ignore_flags)`**
  — out-of-subset boxes become *ignore*, never deleted. Visibility comes from `visible_box`
  area ratio when present, else `occlusion`.
- **`match_detections(detections, gt_boxes, gt_ignore, iou_threshold=0.5) -> (outcomes,
  n_required)`** — Dollár's greedy matching: score-descending, real GT first, IoU for real GT,
  **IoA for ignore regions**; outcome 1 TP / 0 FP / −1 matched-ignore (excluded).
- `accumulate()` pools a whole dataset; missing image ids count as misses.
- `miss_rate_fppi_curve()`, **`log_average_miss_rate(result, fppi_range=(1e-2,1), n_points=9)`**
  = MR⁻² (geometric mean of miss rate at 9 log-spaced FPPI points; unreached FPPI takes the
  lowest achieved miss rate, not 1.0), `recall_at_fppi()`.
- **`jaccard_index(predictions, annotations, subset, iou_threshold, score_thresholds)`** —
  best one-to-one matching (Hungarian) swept over score thresholds; returns `(best_ji, thr)`.
- **`evaluate_all_subsets(predictions, annotations, subsets, …) -> {subset: {mr2,
  recall@0.1fppi, recall@1.0fppi, n_gt, n_images}}`** — the main results table.
- **Used by:** cli `simulate-nms`, eval.benchmark, tests, notebooks.

#### [eval/coco_eval.py](../src/pedx/eval/coco_eval.py) (213 lines)
- **`annotations_to_coco(annotations, include_ignore=True)`** — COCO dict; ignore regions become
  `iscrowd=1` (COCOeval already treats those as non-penalising, matched by IoA). Carries a
  `_pedx_id_map` (string id → int id).
- `detections_to_coco_results()`, **`coco_evaluate(predictions, annotations, max_dets=(1,10,300))
  -> {AP, AP50, AP75, AP_small, AP_medium, AP_large, AR_max}`** via pycocotools (upper cap 300,
  not 100), `save_coco_results()`.
- **Used by:** eval.benchmark, data.export.

#### [eval/speed.py](../src/pedx/eval/speed.py) (249 lines)
- **`LatencyStats`** (n, mean, std, p50, p90, p95, p99, min, max ms; `fps` from the **median**,
  `worst_case_fps` from p95), **`SpeedReport`**.
- `hardware_fingerprint(device_info)` — device, platform, torch version (an examiner's first
  question about any FPS claim).
- **`time_callable(fn, device_info, n_warmup=10, n_runs=100)`** — warm up, synchronise, time
  each call with a synchronise after it.
- `benchmark_nms_variants(candidate_sets, variants)` — times NMS on real crowded candidate sets.
- `count_parameters()`, `summarise_speed_table()`, `geometric_mean()`.
- **Used by:** eval.benchmark.

#### [eval/benchmark.py](../src/pedx/eval/benchmark.py) (465 lines) — orchestration
- `_load_image()`, **`run_inference(detector, annotations, dataset_root, raw=False, conf=0.001,
  max_det=300) -> {image_id: Detections}`**.
- **`measure_speed(detector, annotations, root, device_info, n_images=20, n_warmup=10,
  n_runs=50, deployment_conf=0.35, deployment_max_det=100)`** — times at *deployment* settings
  on pre-loaded real frames (separate from the accuracy pass on purpose).
- **`benchmark_model(model_config, annotations, dataset_root, eval_config, device_info,
  measure_latency, compute_coco, compute_ji)`** — one model end to end: build/load, inference,
  subsets MR⁻², COCO AP, JI, miss-rate curve, speed; always `unload()`s in `finally`. Returns a
  flat result dict.
- **`run_nms_ablation(model_config, annotations, root, variants, eval_config, device_info,
  iou_threshold=0.6, crowd_aware_iou=0.5)`** — `predict_raw` **once**, then each variant on the
  cached candidates; MR⁻² per subset, recall, JI, mean detections, NMS ms. Warns loudly if the
  detector barely fires (e.g. on synthetic renders).
- **`validate_density_proxy(model_config, annotations, root, device_info, max_images=200)`** —
  pooled Pearson/Spearman/MAE of estimated vs true density, weighted by matches per image.
- **Used by:** cli `benchmark` / `ablate-nms`, notebooks.

#### [eval/report.py](../src/pedx/eval/report.py) (780 lines) — figures and tables
Every figure writes `.png` + `.pdf` + a companion `.csv` (the accessible table view).
- **`plot_pareto(results, output, mode, accuracy_key="mr2_reasonable", speed_key="fps_p50")`** —
  RQ2 scatter with Pareto frontier, real-time (25 FPS) boundary, colour by family, direct labels.
- **`plot_miss_rate_curves(curves, …)`** — log-log miss rate vs FPPI with the MR⁻² window shaded.
- **`plot_subset_breakdown(results, …)`** — RQ1 grouped bars per subset per model.
- **`plot_nms_ablation(ablation, …)`** — RQ3 horizontal bars, "ours" in the accent colour,
  deltas vs greedy annotated.
- **`plot_overlap_sensitivity(by_variant, …)`** — the controlled experiment: MR⁻² vs designed
  overlap, one line per variant.
- `results_dataframe()`, **`to_markdown_table()`**, **`to_latex_table(df, caption, label)`**
  (booktabs, best value per column bolded), **`write_report(results, ablation, output_dir,
  hardware)`** → `results.json`, `results.md`, `results.tex`, `ablation.md/.tex`, figures.
- **Used by:** cli `simulate-nms` / `benchmark` / `ablate-nms`.

#### [eval/style.py](../src/pedx/eval/style.py) (320 lines)
Shared matplotlib styling: `SERIES_LIGHT`/`SERIES_DARK` (5 colour-vision-safe slots, never
cycled), `SCATTER_SLOT_CAP=3`, `SEQUENTIAL_BLUE`, `Theme` dataclass (`LIGHT`, `DARK`),
`apply_style(mode)`, `draw_bars()` (rounded ends in data coordinates), `set_title()` (title +
subtitle), `annotate_value()`, `series_colour()` (raises past the cap rather than repeating a
colour), `pareto_frontier(x, y)`.
**Used by:** eval.report, notebooks.

### 8.8 `src/pedx/track/` — multi-object tracking and crowd analytics

#### [track/\_\_init\_\_.py](../src/pedx/track/__init__.py)
Re-exports `ByteTracker`, `Track`, `TrackState`, counters, Kalman helpers.

#### [track/kalman.py](../src/pedx/track/kalman.py) (181 lines)
**`KalmanBoxFilter`** — constant-velocity filter over state `[cx, cy, aspect, height, vcx, vcy,
va, vh]` (SORT/ByteTrack parameterisation; uncertainty scales with height). `initiate()`,
`predict()`, `project()`, `update()` (Cholesky solve, not matrix inverse), `gating_distance()`
(Mahalanobis). Helpers **`xyxy_to_xyah()`**, **`xyah_to_xyxy()`**.
**Used by:** track.bytetrack.

#### [track/bytetrack.py](../src/pedx/track/bytetrack.py) (324 lines)
ByteTrack (Zhang et al. 2022) implemented directly.
- `TrackState` enum: TENTATIVE → CONFIRMED / LOST → REMOVED.
- **`Track`** dataclass — id, Kalman mean/covariance, score, state, hits, age,
  `time_since_update`, frame ids, `history` (recent centres for trails); properties `xyxy`,
  `centre`, **`foot_point`** (bottom-centre — used for lines/zones because it does not jump when
  a person is occluded from below), `is_active`.
- **`ByteTracker(high_threshold=0.5, low_threshold=0.1, match_threshold=0.8,
  second_match_threshold=0.5, max_age=30, min_hits=3, frame_rate=30)`** with
  **`update(detections) -> Detections`** (confirmed tracks only, `track_ids` populated). Two
  association passes via Hungarian assignment on IoU distance: (1) high-confidence detections
  vs all tracks; (2) *remaining* tracks vs low-confidence detections (rescues occluded people
  — low detections never *start* a track). Then mark lost/removed, create new tracks.
  `reset()`, `n_confirmed`, **`total_identities`** (cumulative footfall), `get_track()`.
- **Used by:** rt.pipeline, rt.viz (type), track.counters (type).

#### [track/counters.py](../src/pedx/track/counters.py) (309 lines)
- `_side_of_line()`, `_point_in_polygon()` (ray casting).
- **`LineCounter(name, start, end, min_margin=8)`** — `update(tracks) -> [(track_id, "in"|"out")]`;
  uses foot points, a dead band around the line, and counts each identity once per direction.
  `count_in`, `count_out`, `net`, `total`, `reset()`.
- **`ZoneCounter(name, polygon, capacity)`** — `update(tracks, frame_id) -> ids inside`;
  `occupancy`, `is_over_capacity`, `dwell_frames()`, `max_dwell_frames()`, `unique_visitors`.
- **`CrowdDensityMonitor(alert_threshold=50, critical_threshold=100, window_frames=30,
  surge_rate=5.0, frame_rate)`** — `update(count) -> {count, smoothed, rate_per_second, level
  normal|elevated|alert|critical, surging, peak}`; rate is the slope of a least-squares line
  over the smoothing window.
- **`density_heatmap(tracks, width, height, sigma=40, downscale=8)`** — Gaussian-blurred foot
  point density map in [0, 1].
- **Used by:** rt.pipeline, app.dashboard.

### 8.9 `src/pedx/rt/` — the real-time system

#### [rt/\_\_init\_\_.py](../src/pedx/rt/__init__.py)
Re-exports `FrameResult`, `PipelineConfig`, `RealTimePipeline`, the sources, `open_source`, `viz`.

#### [rt/source.py](../src/pedx/rt/source.py) (275 lines)
- **`FrameSource`** (ABC) — iterates `(frame_index, bgr_frame)`; `release()`, **`is_live`**,
  `frame_rate`, `size`, `n_frames`.
- **`VideoSource(source, target_fps=None)`** — webcam index, file path or URL via
  `cv2.VideoCapture`; live if an int/digit string or contains `://`; shallow driver buffer for
  cameras; optional playback throttling for files. Gives a camera-permission hint on failure.
- **`ImageDirectorySource(directory, frame_rate)`** — sorted images as a sequence (how MOT is stored).
- **`SingleImageSource(path)`** — one still.
- **`open_source(source, target_fps)`** — picks the right class from the argument.
- **Used by:** cli `detect`, rt.pipeline.

#### [rt/pipeline.py](../src/pedx/rt/pipeline.py) (426 lines)
- **`PipelineConfig`** — conf 0.35, iou 0.6, imgsz 640, max_det 300, **`nms_variant`** (None =
  framework NMS; otherwise `predict_raw` + `apply_nms`), `nms_kwargs`, tracking thresholds,
  `show_trails/heatmap/hud`, `draw_boxes`, crowd alert/critical thresholds (50/100),
  `lines: [LineCounter]`, `zones: [ZoneCounter]`, `frame_stride`.
- **`FrameResult`** — frame_index, annotated frame, detections, tracks, stats, timings_ms, events.
- `_ThreadedReader(source, drop_stale)` — background capture thread; queue depth 1 for live
  (newest frame only, counts drops) or 8 for files (blocks, never drops); sentinel on end.
- **`RealTimePipeline(detector, config)`** — `_detect()` (framework NMS *or* raw + custom NMS,
  timed per stage), `_render()` (heatmap → zones → trails → boxes → lines → HUD → alert banner),
  **`run(source, max_frames, threaded=True)`** generator yielding `FrameResult`s (creates the
  `ByteTracker` with the source's frame rate, updates lines/zones/density monitor, computes
  rolling FPS over the last 30 frames), **`summary()`** (p50/p95 latency and FPS, excluding the
  first 5 warm-up frames).
- **Used by:** cli `detect`, app.dashboard.

#### [rt/viz.py](../src/pedx/rt/viz.py) (345 lines)
OpenCV rendering. `colour_for_id()` (golden-ratio hue → same person same colour across runs),
`score_colour()`, **`draw_detections(frame, detections, thickness, show_scores, colour_by)`**
(labels suppressed above 40 boxes or on small boxes), `_draw_label()` (backing plate,
luminance-chosen text colour), `draw_trails()`, `overlay_heatmap()`, `draw_line_counter()`,
`draw_zone()`, `draw_hud()`, `draw_alert_banner()`. All return a new frame; input untouched.
**Used by:** rt.pipeline, app.dashboard.

### 8.10 `src/pedx/train/` — fine-tuning

#### [train/\_\_init\_\_.py](../src/pedx/train/__init__.py)
Re-exports `train_ultralytics`, `export_model`.

#### [train/train_ultralytics.py](../src/pedx/train/train_ultralytics.py) (199 lines)
- **`train_ultralytics(model_config, train_config, data_yaml, output_dir="runs/train",
  device_info, resume, extra) -> Path to best.pt`** — fine-tunes YOLO/RT-DETR with a fixed,
  pedestrian-specific recipe: `single_cls=True`, mosaic closed for the last N epochs, mixup/
  copy_paste/rotation/shear/perspective/flipud all 0, AMP only where supported. On MPS caps
  batch to 8 and workers to 2 with a warning (train on CUDA for real results). Copies `best.pt`
  to `assets/<run_name>_best.pt`.
- **`export_model(weights, formats=("onnx",), imgsz, half, device)`** — Ultralytics export,
  per-format failures logged rather than fatal. (Needs the `export` optional dependency group.)
- **Used by:** cli `train`, notebook 02.

### 8.11 `src/pedx/app/` — the dashboard

#### [app/\_\_init\_\_.py](../src/pedx/app/__init__.py)
One-line docstring.

#### [app/dashboard.py](../src/pedx/app/dashboard.py) (477 lines)
A Streamlit script (runs top-to-bottom on every widget interaction; `main()` is called at the
bottom).
- `st.set_page_config(...)` wide layout.
- **`load_detector(model, device, imgsz)`** — `@st.cache_resource` so the model loads once.
- **`make_demo_frame(overlap, n_people, seed)`** — `@st.cache_data` synthetic frame.
- **`sidebar()`** → settings dict (model, device, imgsz, conf, iou, nms variant or None,
  track, trails, heatmap, alert threshold).
- **`tab_live(settings)`** — source selection (webcam index / uploaded video written to a temp
  file / RTSP URL), optional footfall line at y=260, builds `PipelineConfig` +
  `RealTimePipeline`, streams frames into an image slot with 5 metric tiles and a people-count
  chart redrawn every 15 frames; prints the latency summary.
- **`tab_nms_explorer()`** — sliders for overlap, threshold, people count and γ; simulates
  candidates; shows each selected NMS variant's kept boxes side by side with a "boxes kept vs
  people" delta.
- **`tab_compare(settings)`** — upload an image; `predict_raw` **once**; two variants applied to
  the identical candidates.
- **`tab_results()`** — shows `reports/figures/*.png` with CSV table expanders and
  `results.md`/`ablation.md`, or instructions if `reports/` is missing.
- **Launched by:** `pedx dashboard` (cli) or `python -m streamlit run src/pedx/app/dashboard.py`.

### 8.12 `tests/`

| File | Covers | Notes |
|---|---|---|
| [tests/test_nms.py](../tests/test_nms.py) (319 lines) | Geometry (IoU/IoA), greedy, Soft-NMS, Cluster-NMS, density estimate, crowd-aware NMS, the dispatcher (every variant, empty input, unknown variant, "none" is an upper bound) | **`test_crowd_aware_keeps_both_overlapping_people`** is the regression test for the dissertation's claim; `test_fails_on_overlapping_pedestrians` asserts the baseline *does* fail |
| [tests/test_metrics.py](../tests/test_metrics.py) (313 lines) | Subset masks, matching (IoA for ignore, prefer real GT, one GT once), miss-rate curve, MR⁻² edge cases, recall@FPPI, end-to-end, Jaccard Index | Hand-computed expected values |
| [tests/test_models.py](../tests/test_models.py) (149 lines) | Detector contract with a real `yolo11n.pt`: well-formed output, `iou` override regression (a real bug that broke the live path), `predict_raw ≥ predict`, metadata, unload behaviour, factory routing | Skips (not fails) if weights cannot be downloaded; two tests skip when the synthetic frame yields no detections |

### 8.13 `configs/` — the reproducibility contract

| File | Purpose |
|---|---|
| [configs/models/_base.yaml](../configs/models/_base.yaml) | Shared evaluation settings every model inherits: `backend: ultralytics`, `conf: 0.001` (full PR curve), `iou: 0.65`, `max_det: 300`, `imgsz: 640`, `half: false` |
| `configs/models/yolo11n.yaml`, `yolo11s.yaml`, `yolo11m.yaml` | `_base_: _base.yaml` + name/weights/family one-stage |
| [configs/models/yolo11s_1280.yaml](../configs/models/yolo11s_1280.yaml) | `_base_: yolo11s.yaml`, `imgsz: 1280` — isolates resolution from capacity |
| [configs/models/rtdetr-l.yaml](../configs/models/rtdetr-l.yaml) | RT-DETR-L, family transformer (NMS-free control for RQ3) |
| [configs/models/fasterrcnn_r50.yaml](../configs/models/fasterrcnn_r50.yaml) | torchvision `fasterrcnn_resnet50_fpn_v2`, two-stage, imgsz 800 |
| [configs/models/ssdlite.yaml](../configs/models/ssdlite.yaml) | torchvision `ssdlite320_mobilenet_v3_large`, the edge-hardware reference, imgsz 320 |
| [configs/datasets/crowdhuman.yaml](../configs/datasets/crowdhuman.yaml) | root `data/raw/crowdhuman`, `box_source: full`, min_height 20 |
| [configs/datasets/widerperson.yaml](../configs/datasets/widerperson.yaml) | root `data/raw/widerperson`, `extra.rider_policy: ignore` |
| [configs/datasets/mot20.yaml](../configs/datasets/mot20.yaml) | converter `mot`, root `data/raw/MOT20`, `extra.frame_stride: 5`, `extra.sequences: null` |
| [configs/datasets/synthetic.yaml](../configs/datasets/synthetic.yaml) | root `data/processed/synthetic` |
| [configs/experiments/benchmark_suite.yaml](../configs/experiments/benchmark_suite.yaml) | RQ1+RQ2: dataset crowdhuman; models yolo11n, yolo11s, yolo11m, yolo11s_1280, rtdetr-l, fasterrcnn_r50; train recipe; eval protocol with the four subsets |
| [configs/experiments/nms_ablation.yaml](../configs/experiments/nms_ablation.yaml) | RQ3: model yolo11s; `extra.nms_variants` (all 8); `iou_threshold 0.60`, `crowd_aware_iou 0.50` |
| [configs/experiments/smoke.yaml](../configs/experiments/smoke.yaml) | 1-minute end-to-end check on the synthetic set with yolo11n and 5 variants |

### 8.14 `notebooks/`

| Notebook | Purpose |
|---|---|
| [01_dataset_eda.ipynb](../notebooks/01_dataset_eda.ipynb) | Dataset statistics and plots: people per image, height and visibility histograms, and the motivating "max IoU with another person" distribution. Falls back to the synthetic set if CrowdHuman is absent. |
| [02_train_colab.ipynb](../notebooks/02_train_colab.ipynb) | **The training recipe.** Mount Drive, install, choose synthetic smoke test or CrowdHuman, `train_ultralytics(...)` on a T4, evaluate with the project's MR⁻² evaluator, run the NMS ablation and density-proxy validation on the fine-tuned model, copy weights to `assets/`. Resumable after a Colab disconnect. |
| [03_results_analysis.ipynb](../notebooks/03_results_analysis.ipynb) | Loads `reports/results.json`; sensitivity sweeps for `centre_sep_threshold` (τc) and `density_gate`; the identifiability-limit plot; reloads the regime analysis from `reports/overlap_sensitivity.json`. |

Run them with `jupyter lab` from the activated venv (the `dev` extra installs Jupyter). Notebooks
use `%autoreload` and import `pedx` directly, so run them with the project root as the working
directory.

### 8.15 `docs/`

| File | Purpose |
|---|---|
| [docs/DATASETS.md](DATASETS.md) | Download and layout instructions for CrowdHuman, WiderPerson, MOT20 and the synthetic set; the `full` vs `visible` box decision; the rider-class problem; MOT split-by-sequence rule; disk/time budget; troubleshooting. |
| `docs/HANDOVER.md` | This document. |

---

## 9. How the pieces connect — the main flows traced end to end

### 9.1 `pedx detect --source 0 --nms crowd-aware`

1. [cli.py](../src/pedx/cli.py) `detect()` → `resolve_device()` → `banner`.
2. `models.factory.build_from_name("yolo11s.pt", …)` → `UltralyticsDetector(config, device)` →
   `.load()` → `resolve_weights()` finds `./yolo11s.pt` (or Ultralytics downloads it) → model
   moved to MPS/CUDA/CPU → person class id determined.
3. `PipelineConfig(nms_variant="crowd-aware", track=True, …)` → `RealTimePipeline(detector, config)`.
4. `rt.source.open_source("0")` → `VideoSource(0)` (live).
5. `pipeline.run(frame_source)`:
   - creates `ByteTracker(frame_rate=camera fps)`; starts `_ThreadedReader(drop_stale=True)`.
   - per frame: `_detect()` → because `nms_variant` is set, `detector.predict_raw(frame)` →
     `nms.apply_nms(dets, "crowd-aware", iou_threshold=0.6, score_threshold=0.35)` →
     `crowd_aware_nms()` → `estimate_density()` → kept `Detections`.
   - `tracker.update(detections)` → Kalman predict → Hungarian match (2 passes) → confirmed
     tracks with ids.
   - `LineCounter.update`, `ZoneCounter.update` (none configured by default),
     `CrowdDensityMonitor.update(len(detections))`.
   - `_render()` → `viz.draw_trails`, `viz.draw_detections`, `viz.draw_hud` (People, Latency,
     Tracked, Total seen, NMS), alert banner if level ≥ alert.
   - yields `FrameResult`.
6. `cli.detect` shows the frame with `cv2.imshow`; `q`/Esc stops; `pipeline.summary()` prints
   p50/p95 latency and FPS.

### 9.2 `pedx nms-demo`

`cli.nms_demo()` constructs 4 boxes (A, B at IoU 0.65; duplicates of each) → for each of 7
variants `nms.apply_nms(...)` → maps survivors back to A/B/duplicates → verdict per variant →
`print_table`. Pure NumPy; ~2 s.

### 9.3 `pedx simulate-nms` (the controlled RQ3 experiment)

1. For each overlap level in `0.0,0.2,0.4,0.55,0.7,0.8`: 60 × `data.synthetic.generate_crowd_image(1280×720, 14 people, target_overlap=level)` → `ImageAnnotation`s (pixels discarded; only boxes matter).
2. `data.synthetic.simulate_dataset_detections(annotations, occlusion_penalty=γ=0.4)` → candidate clouds.
3. For each configuration (greedy at 0.60 plus a sweep at 0.50/0.70/0.80, soft-gaussian, cluster-diou, crowd-aware-hard, crowd-aware): `nms.apply_nms` per image → `eval.miss_rate.evaluate_all_subsets` → MR⁻² on **Heavy** (the primary subset here) and All.
4. Regime analysis at the hardest overlap for γ ∈ {0.0, 0.4, 1.1}.
5. Three tables to the console; `eval.report.plot_overlap_sensitivity` →
   `reports/figures/overlap_sensitivity.{png,pdf,csv}`; `reports/overlap_sensitivity.json`.
6. Notebook 03 and the dashboard's Results tab read those outputs.

### 9.4 `pedx benchmark --config configs/experiments/benchmark_suite.yaml`

1. `ExperimentConfig.from_yaml` → resolves `dataset: crowdhuman` and each model name to its YAML (with `_base_` inheritance).
2. `data.registry.load_dataset(experiment.dataset, split="val")` → `convert_crowdhuman(...)`.
3. For each `ModelConfig`: `eval.benchmark.benchmark_model` → `build_detector` → `run_inference` (framework NMS, conf 0.001, max_det 300) → `evaluate_all_subsets` → `coco_evaluate` → `jaccard_index` → miss-rate curve → `measure_speed` (deployment settings) → `unload`.
4. Results table (best MR⁻² Reasonable bolded); `experiment.save(reports/experiment_config.yaml)`; `eval.report.write_report` → `reports/results.{json,md,tex}`, `reports/figures/pareto.*`, `subset_breakdown.*`.

### 9.5 `pedx ablate-nms --config configs/experiments/nms_ablation.yaml`

1. Config + dataset as above; model = first in the list (`yolo11s`), variants from `extra.nms_variants`.
2. `eval.benchmark.run_nms_ablation` → `predict_raw` once per image (conf 0.001, max_det ≥1000) → for each variant `apply_nms` (crowd-aware variants use `crowd_aware_iou=0.50`, others `0.60`) → metrics + NMS latency.
3. `validate_density_proxy` → Pearson/Spearman of estimated vs true density.
4. `plot_nms_ablation` → `reports/figures/nms_ablation.*`; `reports/ablation.{md,tex,json}`.

### 9.6 `pedx data prepare --dataset crowdhuman` → `pedx train`

`load_dataset` (train and val) → `dataset_statistics` → `export_yolo` (hard-links images,
writes labels) → `write_yolo_dataset_yaml` → `export_coco` (val). Then `pedx train --data
data/processed/crowdhuman/yolo/data.yaml` → `train.train_ultralytics` → `ultralytics
YOLO.train(**args)` → `runs/train/<name>/weights/best.pt` → copied to `assets/<name>_best.pt`
→ usable via `pedx detect --model assets/<name>_best.pt` (the adapter sees ≤2 classes and skips
class filtering).

### 9.7 `pedx dashboard`

`cli.dashboard` → `subprocess.run(streamlit run src/pedx/app/dashboard.py)` → Streamlit serves
`http://localhost:8501` → `dashboard.py` `main()` → sidebar + 4 tabs, which call
`models.factory.build_from_name` (cached), `rt.pipeline.RealTimePipeline`,
`data.synthetic.generate_crowd_image` / `simulate_detections`, `nms.apply_nms`,
`nms.adaptive.estimate_density`, `rt.viz.draw_detections`, and read `reports/`.

---

## 10. The research contribution in plain terms

**The problem.** Standard greedy NMS assumes that two boxes with high overlap (IoU) must be
duplicate detections of the *same* object, so it deletes the lower-scoring one. In a crowd,
two *different* people standing shoulder to shoulder genuinely produce boxes at IoU 0.65–0.7.
Greedy NMS deletes one of them — a miss that no amount of training can fix, because the
failure happens *after* the network.

**Prior fix (Adaptive-NMS, CVPR 2019).** Raise the threshold where the scene is dense. But it
needs a *density-prediction sub-network* trained into the detector — invasive, and it rules
out off-the-shelf weights.

**This project's idea.** Estimate density **geometrically from the candidate boxes themselves**:
duplicates of one person are near-concentric, while two different people have centres that are
clearly displaced. Measure displacement per axis (pedestrian boxes are tall and thin), count
only displaced neighbours toward density, raise the suppression threshold accordingly, and —
where it is crowded — demote overlapping boxes instead of deleting them. No retraining; drop-in
replacement for any detector's NMS block.

**The honest finding** (README "Headline result"): it works **only while the network still
scores occluded people reasonably** (low γ). When confidence collapses with occlusion (high γ),
the occluded person is ranked too low for *any* suppression rule to save — recall lost in
post-processing and recall lost in the network are separate problems. Soft-NMS is consistently
*worse* than greedy on MR⁻² because it keeps the second person but demotes them below any
usable confidence.

**The identifiability wall.** For two equal boxes at IoU *t*, the normalised centre gap is
(1−t)/(1+t): 0.21 at IoU 0.65 but 0.05 at IoU 0.90 — inside duplicate jitter. Above roughly
IoU 0.85 the two cases cannot be told apart from boxes alone. The default τc = 0.12 is chosen
to sit inside the usable window; notebook 03 sweeps it.

---

## 11. Known limitations and gotchas

From the README and code comments — state these in any write-up.

1. **`simulate-nms` simulates detector output; it does not run a network.** The synthetic
   figures are too crude for a COCO-pretrained model to detect. Simulating is defensible
   because RQ3 is a post-processing question, but it is a simulation. Assumptions are in
   `pedx.data.synthetic.simulate_detections`.
2. **The density proxy has a hard identifiability limit** above roughly IoU 0.85 (see §10).
3. **YOLO labels cannot express "ignore".** Ignore regions become background in training.
   The evaluator handles them correctly (IoA); the training format cannot.
4. **Faster R-CNN applies NMS twice** (RPN then head), so `predict_raw` cannot fully disable
   its suppression; its ablation is not directly comparable to YOLO's.
5. **Only Ultralytics models can be fine-tuned** by `pedx train`; torchvision models are
   evaluated with COCO-pretrained weights.
6. **RT-DETR is NMS-free**, so its "raw" output is just its query set; applying external NMS to
   it is not comparable to YOLO's dense candidates.
7. **MPS (Apple Silicon)** is for demos and inference benchmarks only — no AMP, no fp16, batch
   capped at 8 for training. Train on CUDA (Colab).
8. **Running `ablate-nms` on the synthetic images is meaningless** (the detector barely fires);
   the code warns loudly. Use `simulate-nms` for the controlled experiment or real data for the
   ablation.
9. **A random frame split on MOT leaks near-duplicate frames**; split by sequence.
10. **Uploaded videos in the dashboard** are written to `_pedx_upload_<name>` in the current
    working directory and not cleaned up.

---

## 12. What is not done yet

Things the next person will likely need to do:

- [ ] **Commit and push.** No git history exists. Review `git status`, add `.claude/` to
      `.gitignore` if desired, make the first commit, add a remote.
- [ ] **Download at least one real dataset** (MOT20 needs no registration; CrowdHuman is the
      primary benchmark) and run `pedx data prepare`.
- [ ] **Run `pedx simulate-nms`** to produce `reports/` so the dashboard's Results tab and
      notebook 03 have something to show.
- [ ] **Run `pedx benchmark` and `pedx ablate-nms`** on CrowdHuman val for the real RQ1–RQ3
      numbers (GPU strongly recommended).
- [ ] **Fine-tune a model** on Colab via `notebooks/02_train_colab.ipynb`; bring
      `assets/<name>_best.pt` back.
- [ ] **Silence Streamlit deprecation warnings**: replace the five `use_container_width=True`
      with `width="stretch"` in [dashboard.py](../src/pedx/app/dashboard.py).
- [ ] Optionally add a dedicated unit test for `ByteTracker` (it is currently exercised only
      through the pipeline).
- [ ] Optionally install the `export` extra (`uv sync --extra dev --extra export`) if ONNX export
      via `train.export_model` is wanted.

---

## 13. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `pedx: command not found` | The venv is not activated. `source .venv/bin/activate` (or `.venv\Scripts\Activate.ps1`), or prefix commands with `uv run`. |
| `uv sync` complains about Python version | Python 3.13+ is unsupported. `uv python install 3.12` then `uv sync` again. |
| Dashboard: nothing opens in the browser | Open http://localhost:8501 manually. Check the terminal for `You can now view your Streamlit app`. |
| `Port 8501 is already in use` | `pedx dashboard --port 8502`, or stop the old one: `pkill -f "streamlit run"` (macOS/Linux). |
| Many `use_container_width` lines in the terminal | Harmless Streamlit deprecation warnings. See §4.6. |
| `Could not open video source 0` | Camera permission (macOS: System Settings › Privacy & Security › Camera → allow your terminal app), or another app holds the camera. Try `--source 1`. |
| Model download hangs / offline | Place `yolo11s.pt` / `yolo11n.pt` at the project root or in `assets/`. `resolve_weights` searches `runs/`, `assets/`, `weights/` and the CWD. |
| `pedx doctor` shows CPU on a Windows NVIDIA machine | The default torch wheel is CPU-only on Windows. Reinstall torch from the PyTorch CUDA index (§3.3), then re-check. |
| `Dataset root … does not exist` | Nothing downloaded. See [docs/DATASETS.md](DATASETS.md). `pedx data list` prints the URLs. |
| `N annotated images not found on disk` (CrowdHuman) | A train zip part was not extracted into the shared `Images/` folder. |
| Ultralytics "dataset not found" | `data.yaml` is written with an absolute path — re-run `pedx data prepare` on this machine. |
| `pytest` skips 2 tests | Expected: the pretrained YOLO finds no people in the crude synthetic test frame. |
| Training crawls on a Mac | Expected. Use Colab (`notebooks/02_train_colab.ipynb`). |
| `CUDA out of memory` while training | Halve `--batch`; restart the process first (a dead run holds VRAM). |

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **NMS** (non-maximum suppression) | Post-processing that removes duplicate boxes for the same object by deleting boxes overlapping a higher-scoring box beyond an IoU threshold. |
| **Greedy NMS** | The standard NMS algorithm every detector ships with. The baseline this project argues fails in crowds. |
| **Soft-NMS** | Decays overlapping scores instead of deleting boxes (Bodla et al. 2017). |
| **Cluster-NMS** | Matrix formulation of NMS (Zheng et al. 2020); optional DIoU and score-penalty terms. |
| **Crowd-aware adaptive NMS** | This project's method: per-box threshold raised by a geometrically estimated local density; soft decay in crowded regions. |
| **IoU** (intersection over union) | Overlap between two boxes, 0–1. |
| **IoA** (intersection over area) | Intersection divided by the area of one box only; asymmetric. Used for ignore regions. |
| **Ignore region** | Annotated area to neither reward nor penalise (crowds behind barriers, reflections, posters). Detections inside are discarded, not counted as false positives. |
| **MR⁻²** (log-average miss rate) | The standard pedestrian metric: miss rate averaged (geometric mean) over 9 log-spaced FPPI points in [10⁻², 10⁰]. **Lower is better.** |
| **FPPI** | False positives per image. |
| **AP / AP₅₀** | COCO average precision. Reported for comparability with general detection papers. |
| **JI** (Jaccard Index) | Best one-to-one match between predictions and ground truth at one threshold; rewards getting the *count* right. |
| **Reasonable / Small / Heavy / All** | Evaluation subsets by pedestrian height and visibility. "Reasonable" is the headline; "Heavy" is the crowd case. |
| **Amodal box (`fbox`)** | Full-body box including the occluded part; may extend past the image edge. The benchmark standard. |
| **Visible box (`vbox`)** | Only the visible region. Visibility = area(vbox)/area(fbox). |
| **γ (occlusion penalty)** | In the simulation, how steeply detector confidence falls with occlusion: score = peak · visibility^γ. |
| **τc (`centre_sep_threshold`)** | Minimum normalised centre displacement for a neighbour to count as a different person (default 0.12). |
| **`density_gate`** | Density above which crowd-aware NMS switches from deletion to soft decay (default 0.45). |
| **ByteTrack** | Tracking-by-detection with two association passes (high then low confidence); low-confidence detections rescue occluded people but never start tracks. |
| **Kalman filter** | Constant-velocity motion model predicting where each tracked box will be next frame. |
| **Hungarian algorithm** | Optimal one-to-one assignment (`scipy.optimize.linear_sum_assignment`); used for track–detection matching and JI. |
| **MPS** | Apple's Metal Performance Shaders — PyTorch's GPU backend on Apple Silicon. |
| **CUDA** | NVIDIA's GPU backend. Needed for training. |
| **Ultralytics** | The library providing YOLO11 and RT-DETR models. |
| **torchvision** | PyTorch's vision library providing Faster R-CNN, RetinaNet, FCOS, SSD. |
| **uv** | The Python package/environment manager used by this project. |
| **Typer** | The library that turns `cli.py` functions into the `pedx` command. |
| **Streamlit** | The library that serves the dashboard on localhost. |
| **Rich** | Console formatting library (tables, colours, banners). |
| **CrowdHuman / WiderPerson / MOT20** | The three real datasets: primary dense-crowd benchmark; cross-dataset generalisation; video with tracking labels (MOT20-01 is a railway station). |
