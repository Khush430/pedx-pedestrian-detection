# Datasets

Four datasets, each earning its place in the study. None is redistributed here — download
them yourself and accept the licences.

| Dataset | Role | Persons/img | Size | Registration |
|---|---|---|---|---|
| **CrowdHuman** | Primary benchmark — dense crowds with occlusion labels | 22.6 | ~4.5 GB | Yes |
| **WiderPerson** | Cross-dataset generalisation — malls, parks, streets | 29.9 | ~1.5 GB | Yes (form) |
| **MOT20** | Video + tracking; MOT20-01 is a railway station | up to 246 | ~5 GB | **No** |
| **Synthetic** | Controlled experiment — occlusion as an independent variable | ~13 | 50 MB | Generated locally |

> **Start here.** `pedx data synth` and `pedx simulate-nms` need no download at all and give
> you a working pipeline plus the RQ3 result in about a minute. Get those running before you
> commit to a 5 GB download.

---

## 1. CrowdHuman — the primary benchmark

**Why this one.** It averages **22.6 persons per image** and **2.4 genuinely overlapping
pairs per image** (IoU > 0.5), against roughly 0.02 for COCO. That is two orders of magnitude
more of the exact configuration that breaks greedy NMS, which is why it, and not COCO, is the
right place to test RQ3. It also ships **both** a full-body and a visible box per person, so
occlusion is measurable rather than guessed.

### Download

1. Go to <https://www.crowdhuman.org/download.html> and accept the licence.
2. Fetch:
   - `CrowdHuman_train01.zip`, `train02.zip`, `train03.zip`
   - `CrowdHuman_val.zip`
   - `annotation_train.odgt`, `annotation_val.odgt`
3. Extract so the layout is:

```
data/raw/crowdhuman/
├── annotation_train.odgt
├── annotation_val.odgt
└── Images/
    ├── 273271,c9db000d5146c15.jpg
    └── ...
```

**All three train zips extract into the same `Images/` directory.** They are parts of one
split, not three separate splits — the most common setup mistake, and it shows up as
"N annotated images not found on disk".

### Prepare

```bash
pedx data prepare --dataset crowdhuman
pedx data stats   --dataset crowdhuman --split val
```

### The `full` vs `visible` decision

CrowdHuman gives three boxes per person: `fbox` (full body, **amodal** — includes the
occluded part and may extend past the image edge), `vbox` (visible region), and `hbox` (head).

This project uses `fbox` by default. That is the benchmark standard and what every published
MR⁻² number refers to. Training on `vbox` is an easier task and produces better-looking
numbers that **are not comparable to the literature** — if you switch, say so explicitly in
your write-up.

---

## 2. WiderPerson — the generalisation test

**Why this one.** CrowdHuman's images come from web search, which skews towards photogenic
crowds. WiderPerson is surveillance-style imagery from malls, parks, plazas and stations —
much closer to the deployment setting. Training on CrowdHuman and evaluating here is a
**cross-dataset generalisation test**, and it pre-empts the obvious viva question: "how do you
know this isn't an artefact of one dataset?"

### Download

Request access at <http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson/>, then extract:

```
data/raw/widerperson/
├── train.txt
├── val.txt
├── Images/
└── Annotations/       # one <image>.jpg.txt per image
```

### The rider problem — read this before reporting numbers

WiderPerson has five classes: pedestrian, **rider**, partially-visible person, ignore region,
crowd. CrowdHuman labels cyclists as ordinary persons; WiderPerson gives them their own class.

Left unhandled, a model trained on CrowdHuman is **penalised for correctly finding a
cyclist**. The converter therefore maps riders to *ignore* by default, so a labelling
disagreement cannot masquerade as a generalisation failure. Change it explicitly if you want
the other convention:

```yaml
# configs/datasets/widerperson.yaml
extra:
  rider_policy: ignore   # ignore | person | drop
```

State whichever you chose in the write-up. This is exactly the kind of detail an examiner
probes.

---

## 3. MOT20 — video and tracking

**Why this one.** It is the closest public data to the stated use case: **MOT20-01 is a
crowded indoor railway station concourse**, and MOT20-02/03 reach 246 people per frame. It
contributes three things still images cannot — real video (so "real-time" means something),
identity labels (so tracking metrics are computable), and directly annotated visibility.

### Download — no registration

```bash
mkdir -p data/raw && cd data/raw
curl -L -O https://motchallenge.net/data/MOT20.zip
unzip MOT20.zip
```

```
data/raw/MOT20/
├── train/
│   ├── MOT20-01/        # railway station concourse
│   │   ├── img1/
│   │   ├── gt/gt.txt
│   │   └── seqinfo.ini
│   ├── MOT20-02/ MOT20-03/ MOT20-05/
└── test/                # no public ground truth
```

Only **train** has public labels; the test server is for leaderboard submissions.

### Splitting — by sequence, never by frame

A random *frame* split leaks near-duplicate frames across the boundary (at 25 FPS, adjacent
frames are almost identical) and inflates validation scores dramatically. Hold out whole
sequences:

```yaml
extra:
  sequences: ["MOT20-01"]   # e.g. train on 02/03/05, evaluate on 01
  frame_stride: 5           # sequences are highly redundant
```

---

## 4. Synthetic — the controlled experiment

**Why this one.** On every real dataset, density moves together with scale, lighting, pose and
background clutter, so an observed correlation between crowding and miss rate is confounded.
Here overlap is a **dial**, and everything else is held fixed.

```bash
pedx data synth --n-images 200      # renders images + annotations
pedx simulate-nms                   # the controlled RQ3 experiment
```

### An honest limitation

The rendered figures are crude (torso, head, legs on a gradient). **A COCO-pretrained detector
does not reliably fire on them** — measuring a real network here yields a ~100% miss rate that
reflects the renderer, not the algorithm.

So `pedx simulate-nms` does not run a network at all. It **simulates the pre-NMS candidate
cloud** directly from the ground truth, modelling the three properties that actually matter to
suppression: how many candidates cluster per object, how tightly they localise, and how
confidence falls with visibility. That is legitimate precisely because RQ3 is a question about
*post-processing* — a real backbone would reintroduce the confounds the experiment exists to
remove — but it is a simulation, and the write-up must present it as one. See
`pedx.data.synthetic.simulate_detections` for the model and every assumption in it.

The rendered *images* remain useful for pipeline smoke tests and for the dashboard's visual
explainer.

---

## Disk and time budget

| Step | Disk | Time |
|---|---|---|
| Synthetic + controlled experiment | 50 MB | ~2 min |
| CrowdHuman download + extract | ~9 GB peak, 4.5 GB after | 20–60 min |
| CrowdHuman prepare (YOLO export) | +100 MB* | ~5 min |
| MOT20 | ~5 GB | 15–40 min |

\* The YOLO export **hard-links** images rather than copying them, so a second dataset variant
costs kilobytes, not gigabytes. Links fall back to copies across filesystems.

## Troubleshooting

**"N annotated images not found on disk"** — a CrowdHuman train zip part wasn't extracted, or
went to its own directory. All parts share one `Images/`.

**"No usable WiderPerson images found"** — check `Images/` and `Annotations/` are siblings and
that `train.txt` holds bare ids (no `.jpg`).

**Ultralytics: "dataset not found"** — `data.yaml` is written with an absolute `path`, so this
usually means `pedx data prepare` hasn't run. Re-run it and pass the printed `data.yaml`.

**Training is impossibly slow on the Mac** — expected. MPS is for demos and inference
benchmarks; train on CUDA via `notebooks/02_train_colab.ipynb`.
