# PedX — Pedestrian Detection in Dense Crowds

A benchmark and real-time system for detecting people in crowded, heavily-occluded scenes
(railway stations, shopping centres, concourses). Built as an MSc Data Science & AI
dissertation project.

> The folder may be called "Face detection" — this project detects **whole pedestrians**, not faces.

## What's in here

This is two things at once:

1. **A benchmark.** It compares one-stage (YOLO11), two-stage (Faster R-CNN) and
   transformer (RT-DETR) detectors on how they trade accuracy for speed as crowd density
   and occlusion increase.
2. **A real-time pipeline.** Webcam / video / RTSP input, with detection, ByteTrack
   identity tracking, footfall line-counting, zone occupancy, crowd-density alerts, and a
   Streamlit dashboard to see it all running.

The research questions:

| | Question | Answered by |
|---|---|---|
| **RQ1** | How does accuracy degrade as crowd density and occlusion increase? | `pedx benchmark` — occlusion-stratified MR⁻² |
| **RQ2** | What's the real accuracy/latency trade-off on commodity hardware? | `pedx benchmark` — latency pass + Pareto plot |
| **RQ3** | Can a *crowd-aware* NMS recover the recall that standard NMS destroys when people overlap? | `pedx nms-demo`, `pedx simulate-nms`, `pedx ablate-nms` |

### The actual contribution

Detection itself uses off-the-shelf **COCO-pretrained YOLO11** weights — there's no
custom-trained network here (yet; fine-tuning on CrowdHuman is wired up but hasn't been
run — see [docs/HANDOVER.md](docs/HANDOVER.md)). The contribution is:

- a **crowd-aware adaptive NMS** ([`src/pedx/nms/adaptive.py`](src/pedx/nms/adaptive.py))
  that estimates local crowd density geometrically from the raw candidate boxes — no
  extra network, no retraining — and raises the suppression threshold only where it's
  actually crowded, instead of deleting real neighbouring people;
- a faithful implementation of the pedestrian evaluation protocol (MR⁻², Jaccard Index,
  occlusion-stratified subsets — the details most reimplementations get wrong);
- the real-time tracking/counting/alerting pipeline and dashboard;
- a controlled synthetic experiment that isolates the effect of crowd overlap from
  everything else that normally moves with it (scale, lighting, pose).

**The honest finding:** the adaptive rule recovers recall only while the detector still
scores occluded people reasonably. Once confidence collapses with heavy occlusion, no
suppression rule can save a person who was never ranked highly enough to begin with —
recall lost in the network and recall lost in post-processing are different problems.

## Quick start

```bash
# requires Python 3.10–3.12 and uv (https://astral.sh/uv)
uv sync --extra dev
source .venv/bin/activate

pedx doctor        # check device, versions, datasets, weights
pedx nms-demo       # the core argument in ~2 seconds, no data or GPU needed
pedx detect --source 0        # live webcam detection + tracking
pedx dashboard                # interactive dashboard on localhost:8501
```

Full setup, every CLI command, architecture notes, and troubleshooting:
see **[docs/HANDOVER.md](docs/HANDOVER.md)**.

## Layout

```
src/pedx/
  core/     config, device resolution, logging, shared types
  nms/      greedy / soft / cluster / crowd-aware NMS implementations
  models/   one interface over Ultralytics (YOLO11, RT-DETR) and torchvision detectors
  data/     dataset converters (CrowdHuman, WiderPerson, MOT20) + synthetic generator
  eval/     MR⁻², COCO AP, speed benchmarking, report/figure generation
  track/    ByteTrack, Kalman filter, line/zone counters, crowd-density monitor
  rt/       the real-time pipeline (sources, pipeline, rendering)
  train/    Ultralytics fine-tuning
  app/      the Streamlit dashboard
  cli.py    the `pedx` command — every experiment is reachable from here

configs/    YAML configs for models, datasets and experiments (with _base_ inheritance)
notebooks/  dataset EDA, Colab training recipe, results analysis
tests/      pytest suite (NMS geometry, MR⁻² metrics, detector contract)
docs/       dataset download instructions, full project handover
```

## Known limitations

- `simulate-nms` simulates detector output rather than running a real network — see
  [docs/HANDOVER.md §11](docs/HANDOVER.md#11-known-limitations-and-gotchas).
- The crowd-aware density proxy has a hard identifiability limit above roughly IoU 0.85.
- Training is CPU/MPS-impractical; use Colab/CUDA (`notebooks/02_train_colab.ipynb`).

## License

MIT
