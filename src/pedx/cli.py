"""The ``pedx`` command line.

Every experiment in the dissertation is reachable from here, and each command writes its
resolved configuration alongside its results, so a number in the write-up can always be
traced back to the exact invocation that produced it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .core.config import CONFIG_DIR, DATA_DIR, RUNS_DIR, ExperimentConfig
from .core.device import resolve_device
from .core.logging import banner, console, die, print_table, setup_logging

app = typer.Typer(
    name="pedx",
    help="Real-time pedestrian detection in dense crowds — benchmark and system.",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
)

data_app = typer.Typer(help="Dataset download, conversion and inspection.", no_args_is_help=True)
app.add_typer(data_app, name="data")


# ---------------------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------------------


@app.command()
def doctor() -> None:
    """Check the environment: device, versions, datasets and weights.

    Run this first. It is the fastest way to find out whether a problem is your code or
    your environment.
    """
    setup_logging()
    banner("PedX environment check")

    import numpy
    import torch

    from . import __version__

    device = resolve_device()

    rows: list[list[object]] = [
        ["pedx", __version__, "ok"],
        ["python", __import__("platform").python_version(), "ok"],
        ["torch", torch.__version__, "ok"],
        ["numpy", numpy.__version__, "ok"],
    ]

    for name, module in (("ultralytics", "ultralytics"), ("opencv", "cv2"), ("streamlit", "streamlit")):
        try:
            mod = __import__(module)
            rows.append([name, getattr(mod, "__version__", "?"), "ok"])
        except ImportError:
            rows.append([name, "-", "MISSING"])

    print_table("Packages", ["Component", "Version", "Status"], rows)

    console.print(f"\n  Compute device: [good]{device}[/good]")
    console.print(f"  AMP supported:  {device.supports_amp}")
    if device.backend == "cpu":
        console.print("  [warn]No GPU detected. Inference will be slow; training impractical.[/warn]")
    elif device.backend == "mps":
        console.print(
            "  [info]Apple Metal is good for demos and inference benchmarks. "
            "Use CUDA (Colab) for training.[/info]"
        )

    # --- datasets ---
    from .data.registry import DATASET_INFO

    dataset_rows: list[list[object]] = []
    for name, info in DATASET_INFO.items():
        # The synthetic set is generated, not downloaded, so it lives under processed/.
        root = (
            DATA_DIR / "processed" / name if name == "synthetic" else DATA_DIR / "raw" / name
        )
        present = root.exists() and any(root.iterdir())
        if name == "synthetic":
            status = "generated" if (root / "annotations.pkl").exists() else "run `pedx data synth`"
        else:
            status = "present" if present else "not downloaded"
        dataset_rows.append(
            [name, info["role"], status, str(root.relative_to(DATA_DIR.parent))]
        )
    print_table("Datasets", ["Name", "Role in this study", "Status", "Path"], dataset_rows)

    # --- weights ---
    weights = sorted(Path("assets").glob("*.pt")) + sorted(Path(".").glob("*.pt"))
    if weights:
        print_table(
            "Local weights",
            ["File", "Size (MB)"],
            [[w.name, f"{w.stat().st_size / 1e6:.1f}"] for w in weights],
        )
    else:
        console.print(
            "\n  [dim]No local weights. Pretrained models download automatically on "
            "first use.[/dim]"
        )

    console.print("\n  [good]Ready.[/good] Try: [bold]pedx nms-demo[/bold] or [bold]pedx detect --source 0[/bold]\n")


# ---------------------------------------------------------------------------------------
# nms-demo — the core argument, in one command
# ---------------------------------------------------------------------------------------


@app.command("nms-demo")
def nms_demo(
    iou: Annotated[float, typer.Option(help="Designed IoU between the two people.")] = 0.65,
    threshold: Annotated[float, typer.Option(help="Baseline NMS IoU threshold.")] = 0.55,
) -> None:
    """Demonstrate the greedy-NMS failure that motivates this project.

    Constructs two pedestrians overlapping at a chosen IoU, each with a duplicate detection,
    then runs every suppression variant. The ideal output keeps exactly two boxes.

    This is the fastest way to explain the dissertation's premise, and it needs no dataset,
    no weights and no GPU.
    """
    import numpy as np

    from .core.types import Detections
    from .nms import NMS_VARIANTS, apply_nms
    from .nms.adaptive import estimate_density
    from .nms.ops import pairwise_iou

    setup_logging()
    banner(
        "The greedy-NMS failure in crowds",
        f"Two people at IoU {iou:.2f}, each with a duplicate detection",
    )

    # For two equal boxes at the same vertical extent: IoU = ov / (2w - ov).
    w, h = 100.0, 300.0
    overlap_w = 2.0 * w * iou / (1.0 + iou)
    shift = w - overlap_w

    boxes = np.array(
        [
            [100.0, 100.0, 100.0 + w, 100.0 + h],
            [100.0 + shift, 100.0, 100.0 + shift + w, 100.0 + h],
            [102.0, 103.0, 101.0 + w, 99.0 + h],
            [102.0 + shift, 102.0, 101.0 + shift + w, 101.0 + h],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.90, 0.88, 0.82], dtype=np.float32)
    detections = Detections(boxes, scores, np.zeros(4, np.int32))

    actual_iou = pairwise_iou(boxes, boxes)
    density = estimate_density(boxes, scores)

    console.print(
        f"  IoU(person A, person B)      = [metric]{actual_iou[0, 1]:.3f}[/metric]  "
        "[dim]two different people[/dim]"
    )
    console.print(
        f"  IoU(person A, duplicate A)   = [metric]{actual_iou[0, 2]:.3f}[/metric]  "
        "[dim]the same person twice[/dim]"
    )
    console.print(f"  Estimated local density      = [metric]{density[0]:.3f}[/metric]\n")
    console.print("  [bold]Ideal result: keep 2 boxes (A and B), drop both duplicates.[/bold]\n")

    rows: list[list[object]] = []
    for variant in ("none", "greedy", "cluster", "cluster-diou", "soft-gaussian", "crowd-aware-hard", "crowd-aware"):
        kept, _ = apply_nms(
            detections, variant=variant, iou_threshold=threshold, score_threshold=0.05
        )
        # Map survivors back to their original index by x-coordinate.
        indices = [int(np.argmin(np.abs(boxes[:, 0] - b[0]))) for b in kept.boxes]
        person_scores = {
            i: float(kept.scores[k]) for k, i in enumerate(indices) if i in (0, 1)
        }
        dupe_scores = [float(kept.scores[k]) for k, i in enumerate(indices) if i in (2, 3)]

        # A "usable" detection is one that survives a realistic deployment threshold. Keeping
        # a person at 0.39 while the operator's threshold is 0.5 is a miss in practice, so
        # counting raw survivors would overstate what Soft-NMS achieves.
        usable_people = sorted(i for i, s in person_scores.items() if s >= 0.5)
        missing = [i for i in (0, 1) if i not in person_scores]
        strong_dupes = [s for s in dupe_scores if s > 0.3]

        if missing:
            verdict = f"MISSED person {'A' if missing[0] == 0 else 'B'}"
        elif len(usable_people) < 2:
            weak = min(person_scores.items(), key=lambda kv: kv[1])
            verdict = f"person {'A' if weak[0] == 0 else 'B'} demoted to {weak[1]:.2f}"
        elif strong_dupes:
            verdict = f"kept duplicate at {max(strong_dupes):.2f}"
        else:
            verdict = "correct"

        rows.append(
            [
                NMS_VARIANTS[variant],
                len(kept),
                f"{len(usable_people)}/2",
                ", ".join(f"{person_scores.get(i, 0.0):.2f}" for i in (0, 1)),
                ", ".join(f"{s:.2f}" for s in sorted(dupe_scores, reverse=True)) or "none",
                verdict,
            ]
        )

    print_table(
        "Suppression variants on the same candidates",
        [
            "Variant",
            "Kept",
            "People usable (>=0.50)",
            "Person A, B scores",
            "Duplicate scores",
            "Verdict",
        ],
        rows,
    )
    console.print(
        "\n  [dim]Greedy NMS cannot separate 'two people overlapping' from 'one person\n"
        "  detected twice' using a single IoU threshold — it deletes one of the two people.\n"
        "  Soft-NMS keeps both but demotes the second below a usable confidence.\n"
        "  The crowd-aware variant keeps both at full confidence and still drops the\n"
        "  duplicates, because it raises the threshold only where density says it should.[/dim]\n"
    )


@app.command("simulate-nms")
def simulate_nms(
    overlap_levels: Annotated[str, typer.Option(help="Comma-separated designed IoU levels.")] = "0.0,0.2,0.4,0.55,0.7,0.8",
    n_images: Annotated[int, typer.Option(help="Images per overlap level.")] = 60,
    people: Annotated[int, typer.Option(help="People per image.")] = 14,
    iou_threshold: Annotated[float, typer.Option(help="Shared baseline NMS IoU threshold.")] = 0.60,
    greedy_sweep: Annotated[str, typer.Option(help="Extra greedy thresholds to sweep, as the control.")] = "0.50,0.70,0.80",
    occlusion_penalty: Annotated[float, typer.Option(help="How steeply detector confidence falls with occlusion (gamma).")] = 0.4,
    regime_sweep: Annotated[str, typer.Option(help="Gamma values for the regime analysis; empty to skip.")] = "0.0,0.4,1.1",
    seed: Annotated[int, typer.Option()] = 42,
    output: Annotated[Path, typer.Option()] = Path("reports"),
) -> None:
    """The controlled RQ3 experiment: sweep crowd overlap and compare NMS variants.

    Overlap is the **only** variable that changes, so a difference in miss rate is
    attributable to overlap alone — which no real dataset can give you, because there
    density, scale, lighting and pose all move together.

    Detector output is *simulated* rather than produced by a network, deliberately. RQ3 is a
    question about post-processing, and involving a real backbone would reintroduce exactly
    the confounds this experiment exists to remove. See
    :func:`pedx.data.synthetic.simulate_detections` for the model and its assumptions.

    **Every variant gets the same baseline threshold.** An earlier version handicapped the
    crowd-aware variants with a lower baseline in the name of fairness, which was backwards:
    since the density term can only *raise* the threshold, a lower baseline makes them
    strictly stricter than greedy in sparse scenes, and they lose for a reason that has
    nothing to do with the idea being tested. The honest control is instead a **sweep of
    greedy over fixed thresholds** — if the adaptive rule is worth anything, it must beat the
    best single fixed threshold, not just one arbitrary choice.

    Needs no dataset, no weights and no GPU.
    """
    setup_logging()
    import numpy as np

    from .core.types import ImageAnnotation
    from .data.synthetic import generate_crowd_image, simulate_dataset_detections
    from .eval.miss_rate import STANDARD_SUBSETS, evaluate_all_subsets
    from .eval.report import plot_overlap_sensitivity
    from .nms import apply_nms

    levels = [float(v) for v in overlap_levels.split(",")]
    sweep = [float(v) for v in greedy_sweep.split(",") if v.strip()]

    # (series label, variant, threshold). The greedy sweep is the control; the five plotted
    # series are chosen to fit the validated 5-slot palette.
    configurations: list[tuple[str, str, float]] = [
        (f"greedy@{iou_threshold:.2f}", "greedy", iou_threshold),
        *[(f"greedy@{t:.2f}", "greedy", t) for t in sweep],
        (f"soft-gaussian@{iou_threshold:.2f}", "soft-gaussian", iou_threshold),
        (f"cluster-diou@{iou_threshold:.2f}", "cluster-diou", iou_threshold),
        (f"crowd-aware-hard@{iou_threshold:.2f}", "crowd-aware-hard", iou_threshold),
        (f"crowd-aware@{iou_threshold:.2f}", "crowd-aware", iou_threshold),
    ]

    banner(
        "Controlled experiment: NMS under increasing crowd overlap (RQ3)",
        f"{len(levels)} overlap levels x {n_images} images x {len(configurations)} configurations",
    )

    rng = np.random.default_rng(seed)
    # Annotations only: the rendered pixels are not needed, since detections are simulated.
    per_level: dict[float, dict[str, ImageAnnotation]] = {}
    for level in levels:
        annotations: dict[str, ImageAnnotation] = {}
        for i in range(n_images):
            _, boxes = generate_crowd_image(
                width=1280, height=720, n_people=people, target_overlap=level, rng=rng
            )
            image_id = f"ov{int(level * 100):03d}_{i:04d}"
            annotations[image_id] = ImageAnnotation(
                image_id=image_id,
                file_name=f"{image_id}.jpg",
                width=1280,
                height=720,
                boxes=boxes,
                source=f"simulated:ov{level}",
            )
        per_level[level] = annotations

    by_series: dict[str, dict[float, float]] = {label: {} for label, _, _ in configurations}
    all_subset: dict[str, dict[float, float]] = {label: {} for label, _, _ in configurations}
    density_seen: dict[float, float] = {}

    for level, annotations in per_level.items():
        candidates = simulate_dataset_detections(
            annotations, seed=seed, occlusion_penalty=occlusion_penalty
        )
        mean_candidates = float(np.mean([len(d) for d in candidates.values()]))

        for label, variant, threshold in configurations:
            suppressed = {}
            densities: list[float] = []
            for image_id, dets in candidates.items():
                kept, extras = apply_nms(
                    dets,
                    variant=variant,
                    iou_threshold=threshold,
                    max_det=300,
                    score_threshold=0.001,
                )
                suppressed[image_id] = kept
                if "mean_density" in extras:
                    densities.append(extras["mean_density"])

            metrics = evaluate_all_subsets(suppressed, annotations, subsets=STANDARD_SUBSETS)
            # "Heavy" is the primary subset for this experiment, not "Reasonable".
            #
            # This matters and is easy to get wrong. The people that crowd-aware suppression
            # rescues are by definition the heavily-occluded ones — and the Reasonable subset
            # *excludes* anything below 65% visibility, turning every rescued person into an
            # ignore region. Measured on Reasonable, the method can only ever look neutral or
            # slightly worse, because the boxes it saves are not counted while the duplicates
            # it risks keeping are.
            by_series[label][level] = metrics["Heavy"]["mr2"]
            all_subset[label][level] = metrics["All"]["mr2"]
            if densities:
                density_seen[level] = float(np.mean(densities))

        best = min(by_series, key=lambda label: by_series[label][level])
        console.print(
            f"  overlap [metric]{level:.2f}[/metric]  "
            f"{mean_candidates:.0f} cand/img  "
            f"est. density {density_seen.get(level, float('nan')):.2f}  "
            f"best: [good]{best}[/good] at {by_series[best][level] * 100:.1f}%"
        )

    # --- full table, every configuration ---
    print_table(
        "MR^-2 (%) by designed overlap  ·  lower is better  ·  HEAVY OCCLUSION subset",
        ["Configuration"] + [f"IoU {level:.2f}" for level in levels],
        [
            [label] + [f"{by_series[label][level] * 100:.1f}" for level in levels]
            for label, _, _ in configurations
        ],
    )

    # --- the control: does the adaptive rule beat the BEST fixed threshold? ---
    greedy_labels = [label for label, variant, _ in configurations if variant == "greedy"]
    ours = f"crowd-aware@{iou_threshold:.2f}"
    rows: list[list[object]] = []
    for level in levels:
        best_greedy = min(greedy_labels, key=lambda label: by_series[label][level])
        delta = (by_series[ours][level] - by_series[best_greedy][level]) * 100
        rows.append(
            [
                f"{level:.2f}",
                best_greedy,
                f"{by_series[best_greedy][level] * 100:.1f}",
                f"{by_series[ours][level] * 100:.1f}",
                f"{delta:+.1f}",
                "ours wins" if delta < -0.05 else ("tie" if abs(delta) <= 0.05 else "greedy wins"),
            ]
        )
    print_table(
        "The real control: ours vs the BEST fixed greedy threshold (Heavy subset)",
        ["Overlap", "Best fixed greedy", "Its MR^-2 %", "Ours MR^-2 %", "Delta (pp)", "Verdict"],
        rows,
    )

    # --- regime analysis: WHEN does adaptive suppression help at all? -------------------
    #
    # The most important result this command produces. gamma controls how steeply detector
    # confidence falls with occlusion. It separates two failure modes that are usually
    # conflated: recall lost in *post-processing* (which a better NMS can recover) from
    # recall lost in the *network*, where an occluded person is scored so low that no
    # suppression rule can bring them back.
    regime_gammas = [float(v) for v in regime_sweep.split(",") if v.strip()]
    regime: dict[float, dict[str, float]] = {}

    if regime_gammas:
        hardest = levels[-1]
        regime_annotations = per_level[hardest]
        regime_configs = [
            (f"greedy@{iou_threshold:.2f}", "greedy", iou_threshold),
            ("greedy@0.80", "greedy", 0.80),
            (f"soft-gaussian@{iou_threshold:.2f}", "soft-gaussian", iou_threshold),
            (f"crowd-aware@{iou_threshold:.2f}", "crowd-aware", iou_threshold),
        ]

        for gamma in regime_gammas:
            candidates = simulate_dataset_detections(
                regime_annotations, seed=seed, occlusion_penalty=gamma
            )
            scores: dict[str, float] = {}
            for label, variant, threshold in regime_configs:
                suppressed = {
                    image_id: apply_nms(
                        dets,
                        variant=variant,
                        iou_threshold=threshold,
                        max_det=300,
                        score_threshold=0.001,
                    )[0]
                    for image_id, dets in candidates.items()
                }
                metrics = evaluate_all_subsets(
                    suppressed, regime_annotations, subsets=STANDARD_SUBSETS
                )
                scores[label] = metrics["Heavy"]["mr2"]
            regime[gamma] = scores

        ours_label = f"crowd-aware@{iou_threshold:.2f}"
        greedy_label = f"greedy@{iou_threshold:.2f}"
        print_table(
            f"Regime analysis at overlap {hardest:.2f}: when can suppression help? "
            "(MR^-2 %, Heavy subset)",
            ["Confidence-vs-occlusion (gamma)", "Interpretation"]
            + [label for label, _, _ in regime_configs]
            + ["Ours vs greedy (pp)"],
            [
                [
                    f"{gamma:.2f}",
                    "network keeps confidence"
                    if gamma < 0.2
                    else ("moderate decay" if gamma < 0.8 else "confidence collapses"),
                    *[f"{scores[label] * 100:.1f}" for label, _, _ in regime_configs],
                    f"{(scores[ours_label] - scores[greedy_label]) * 100:+.1f}",
                ]
                for gamma, scores in regime.items()
            ],
        )
        console.print(
            "\n  [bold]Reading this table.[/bold] Adaptive suppression recovers recall only\n"
            "  while the network still scores occluded people usably (low gamma). Once\n"
            "  confidence collapses with occlusion (high gamma) every variant converges —\n"
            "  the person was never ranked highly enough for any suppression rule to save.\n"
            "  [dim]Recall lost in post-processing and recall lost in the network are separate\n"
            "  problems, and only the first is addressable by changing NMS.[/dim]"
        )

    output.mkdir(parents=True, exist_ok=True)

    # Plot five series: the best fixed greedy overall, plus the four adaptive alternatives.
    # Five is the validated palette cap for line charts.
    overall_best_greedy = min(
        greedy_labels, key=lambda label: float(np.mean(list(by_series[label].values())))
    )
    plotted = {
        label: by_series[label]
        for label in (
            overall_best_greedy,
            f"soft-gaussian@{iou_threshold:.2f}",
            f"cluster-diou@{iou_threshold:.2f}",
            f"crowd-aware-hard@{iou_threshold:.2f}",
            ours,
        )
    }
    plot_overlap_sensitivity(plotted, output / "figures" / "overlap_sensitivity")

    with (output / "overlap_sensitivity.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "levels": levels,
                "reasonable_mr2": by_series,
                "all_mr2": all_subset,
                "estimated_density_by_level": density_seen,
                "regime_analysis": {str(g): v for g, v in regime.items()},
                "settings": {
                    "n_images_per_level": n_images,
                    "people_per_image": people,
                    "iou_threshold": iou_threshold,
                    "greedy_sweep": sweep,
                    "occlusion_penalty": occlusion_penalty,
                    "primary_subset": "Heavy",
                    "seed": seed,
                },
            },
            fh,
            indent=2,
        )

    console.print(
        f"\n  [good]Done.[/good] Figure: "
        f"[bold]{output / 'figures' / 'overlap_sensitivity.png'}[/bold]\n"
    )


# ---------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------


@data_app.command("list")
def data_list() -> None:
    """Show the available datasets, their role in the study, and how to get them."""
    setup_logging()
    from .data.registry import DATASET_INFO, describe_datasets

    banner("Datasets")
    rows = [[r["Dataset"], r["Role"], r["Persons/img"], r["Size (GB)"], r["Manual?"]] for r in describe_datasets()]
    print_table(
        "Pedestrian datasets",
        ["Name", "Role in this study", "Persons/img", "Size (GB)", "Manual"],
        rows,
    )
    console.print()
    for name, info in DATASET_INFO.items():
        console.print(f"  [bold]{name}[/bold]: {info['download']}")
        console.print(f"    [dim]{info['note']}[/dim]")
    console.print("\n  Full instructions: [bold]docs/DATASETS.md[/bold]\n")


@data_app.command("synth")
def data_synth(
    output: Annotated[Path, typer.Option(help="Where to write the dataset.")] = DATA_DIR / "processed" / "synthetic",
    n_images: Annotated[int, typer.Option(help="Total images to generate.")] = 80,
    seed: Annotated[int, typer.Option()] = 42,
) -> None:
    """Generate the synthetic controlled-density benchmark.

    Needs no download. Produces matched image sets that differ *only* in how much the figures
    overlap, which is the cleanest available test of the RQ3 hypothesis.
    """
    setup_logging()
    from .data.export import (
        dataset_statistics,
        export_yolo,
        split_annotations,
        write_yolo_dataset_yaml,
    )
    from .data.synthetic import generate_dataset

    banner("Generating the synthetic crowd benchmark", str(output))

    annotations = generate_dataset(output, n_images=n_images, seed=seed)

    stats = dataset_statistics(annotations)
    print_table(
        "Dataset statistics",
        ["Metric", "Value"],
        [[k.replace("_", " "), f"{v:.2f}" if isinstance(v, float) else v] for k, v in stats.items()],
    )

    train, val = split_annotations(annotations, val_fraction=0.25, seed=seed)
    yolo_root = Path(output) / "yolo"
    export_yolo(train, output, yolo_root, split="train")
    export_yolo(val, output, yolo_root, split="val")
    yaml_path = write_yolo_dataset_yaml(yolo_root, name="synthetic")

    # Persist the annotations so evaluation does not have to regenerate (and re-randomise).
    import pickle

    with (Path(output) / "annotations.pkl").open("wb") as fh:
        pickle.dump(annotations, fh)

    console.print(f"\n  [good]Done.[/good] YOLO dataset: {yaml_path}")
    console.print(f"  Annotations: {Path(output) / 'annotations.pkl'}\n")


@data_app.command("prepare")
def data_prepare(
    dataset: Annotated[str, typer.Option(help="crowdhuman | widerperson | mot")],
    root: Annotated[Path | None, typer.Option(help="Dataset root; defaults to data/raw/<name>.")] = None,
    output: Annotated[Path | None, typer.Option(help="Where to write the YOLO export.")] = None,
    box_source: Annotated[str, typer.Option(help="CrowdHuman only: full | visible")] = "full",
    max_images: Annotated[int | None, typer.Option(help="Cap, for a fast smoke test.")] = None,
    val_fraction: Annotated[float, typer.Option(help="Used only if the dataset has no val split.")] = 0.1,
) -> None:
    """Convert a downloaded dataset into YOLO + COCO format and report its statistics."""
    setup_logging()
    from .core.config import DatasetConfig
    from .data.export import (
        dataset_statistics,
        export_coco,
        export_yolo,
        split_annotations,
        write_yolo_dataset_yaml,
    )
    from .data.registry import load_dataset

    config_path = CONFIG_DIR / "datasets" / f"{dataset}.yaml"
    if config_path.exists():
        from .core.config import from_dict, resolve_yaml

        config = from_dict(DatasetConfig, resolve_yaml(config_path))
    else:
        config = DatasetConfig(name=dataset, converter=dataset)

    config.root = str(root or config.root or (DATA_DIR / "raw" / dataset))
    config.box_source = box_source

    output = output or (DATA_DIR / "processed" / dataset)
    banner(f"Preparing {dataset}", f"{config.root} -> {output}")

    try:
        train = load_dataset(config, split="train", max_images=max_images)
    except FileNotFoundError as exc:
        die(str(exc))
        return

    try:
        val = load_dataset(config, split="val", max_images=max_images)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"  [warn]No val split ({exc}); splitting train {1 - val_fraction:.0%}/{val_fraction:.0%}.[/warn]")
        train, val = split_annotations(train, val_fraction=val_fraction)

    for label, split_annotations_ in (("train", train), ("val", val)):
        stats = dataset_statistics(split_annotations_)
        print_table(
            f"{dataset} {label}",
            ["Metric", "Value"],
            [[k.replace("_", " "), f"{v:.2f}" if isinstance(v, float) else v] for k, v in stats.items()],
        )

    yolo_root = output / "yolo"
    export_yolo(train, config.root, yolo_root, split="train")
    export_yolo(val, config.root, yolo_root, split="val")
    yaml_path = write_yolo_dataset_yaml(yolo_root, name=dataset)
    export_coco(val, output / "val_coco.json")

    console.print(f"\n  [good]Done.[/good] Train with: [bold]pedx train --data {yaml_path}[/bold]\n")


@data_app.command("stats")
def data_stats(
    dataset: Annotated[str, typer.Option(help="crowdhuman | widerperson | mot | synthetic")],
    root: Annotated[Path | None, typer.Option()] = None,
    split: Annotated[str, typer.Option()] = "val",
    max_images: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Report the crowd statistics that motivate the study.

    ``mean_overlapping_pairs`` is the key figure: it counts how often two annotated people
    genuinely overlap at IoU > 0.5 per image, which is exactly how often greedy NMS is
    forced into a decision it cannot make correctly.
    """
    setup_logging()
    from .core.config import DatasetConfig, from_dict, resolve_yaml
    from .data.export import dataset_statistics
    from .data.registry import load_dataset

    if dataset == "synthetic":
        import pickle

        path = (root or DATA_DIR / "processed" / "synthetic") / "annotations.pkl"
        if not path.exists():
            die(f"{path} not found. Run `pedx data synth` first.")
        with path.open("rb") as fh:
            annotations = pickle.load(fh)
    else:
        config_path = CONFIG_DIR / "datasets" / f"{dataset}.yaml"
        config = (
            from_dict(DatasetConfig, resolve_yaml(config_path))
            if config_path.exists()
            else DatasetConfig(name=dataset, converter=dataset)
        )
        config.root = str(root or config.root or (DATA_DIR / "raw" / dataset))
        try:
            annotations = load_dataset(config, split=split, max_images=max_images)
        except FileNotFoundError as exc:
            die(str(exc))
            return

    stats = dataset_statistics(annotations)
    print_table(
        f"{dataset} [{split}] crowd statistics",
        ["Metric", "Value"],
        [[k.replace("_", " "), f"{v:.3f}" if isinstance(v, float) else v] for k, v in stats.items()],
    )


# ---------------------------------------------------------------------------------------
# detect
# ---------------------------------------------------------------------------------------


@app.command()
def detect(
    source: Annotated[str, typer.Option(help="Camera index (0), video file, image, directory or RTSP URL.")] = "0",
    model: Annotated[str, typer.Option(help="Weights or architecture name.")] = "yolo11s.pt",
    device: Annotated[str | None, typer.Option(help="auto | cuda | mps | cpu")] = None,
    conf: Annotated[float, typer.Option(help="Confidence threshold.")] = 0.35,
    iou: Annotated[float, typer.Option(help="NMS IoU threshold.")] = 0.6,
    imgsz: Annotated[int, typer.Option(help="Inference size.")] = 640,
    nms: Annotated[str | None, typer.Option(help="Override NMS: greedy | soft-gaussian | crowd-aware | ...")] = None,
    track: Annotated[bool, typer.Option(help="Enable ByteTrack identity tracking.")] = True,
    heatmap: Annotated[bool, typer.Option(help="Overlay a crowd-density heatmap.")] = False,
    save: Annotated[Path | None, typer.Option(help="Write an annotated video here.")] = None,
    show: Annotated[bool, typer.Option(help="Open a preview window.")] = True,
    max_frames: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Run real-time detection on a camera, video or image.

    Works immediately with pretrained weights — no dataset needed.
    """
    setup_logging()
    import cv2

    from .models.factory import build_from_name
    from .rt.pipeline import PipelineConfig, RealTimePipeline
    from .rt.source import open_source

    device_info = resolve_device(device)
    banner("Real-time pedestrian detection", f"{model} on {device_info} | source {source}")

    try:
        detector = build_from_name(model, device=device, imgsz=imgsz, conf=conf, iou=iou)
    except Exception as exc:  # noqa: BLE001 - surface a clean message, not a traceback
        die(f"Could not load model {model!r}: {exc}")
        return

    config = PipelineConfig(
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        nms_variant=nms,
        track=track,
        show_heatmap=heatmap,
    )
    pipeline = RealTimePipeline(detector, config)

    try:
        frame_source = open_source(source)
    except (RuntimeError, FileNotFoundError) as exc:
        die(str(exc))
        return

    writer = None
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        width, height = frame_source.size
        writer = cv2.VideoWriter(
            str(save),
            cv2.VideoWriter_fourcc(*"mp4v"),
            frame_source.frame_rate or 25.0,
            (width, height),
        )

    window = "PedX — pedestrian detection"
    interrupted = False

    try:
        for result in pipeline.run(frame_source, max_frames=max_frames):
            if writer is not None:
                writer.write(result.frame)

            for track_id, direction in result.events:
                console.print(f"  [info]track {track_id} crossed {direction}[/info]")

            if show:
                cv2.imshow(window, result.frame)
                # 'q' or Esc to quit.
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    interrupted = True
                    break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        frame_source.release()

    summary = pipeline.summary()
    if summary:
        print_table(
            "Performance" + (" (interrupted)" if interrupted else ""),
            ["Metric", "Value"],
            [[k.replace("_", " "), f"{v:.1f}"] for k, v in summary.items()],
        )
    if save:
        console.print(f"\n  Saved to [bold]{save}[/bold]\n")


# ---------------------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------------------


@app.command()
def train(
    data: Annotated[Path | None, typer.Option(help="A YOLO data.yaml.")] = None,
    config: Annotated[Path | None, typer.Option(help="An experiment YAML.")] = None,
    model: Annotated[str, typer.Option(help="Model name from the config, or a weights file.")] = "yolo11s.pt",
    epochs: Annotated[int, typer.Option()] = 50,
    batch: Annotated[int, typer.Option()] = 16,
    imgsz: Annotated[int, typer.Option()] = 640,
    device: Annotated[str | None, typer.Option()] = None,
    resume: Annotated[bool, typer.Option(help="Continue an interrupted run.")] = False,
    output: Annotated[Path, typer.Option()] = RUNS_DIR / "train",
) -> None:
    """Fine-tune a detector on pedestrian data."""
    setup_logging(log_file=output / "train.log")
    from .core.config import ModelConfig, TrainConfig
    from .train.train_ultralytics import train_ultralytics

    device_info = resolve_device(device)

    if config is not None:
        experiment = ExperimentConfig.from_yaml(config)
        model_config = next((m for m in experiment.models if m.name == model), None)
        if model_config is None:
            available = ", ".join(m.name for m in experiment.models)
            die(f"Model {model!r} not in {config}. Available: {available}")
            return
        train_config = experiment.train
        data_yaml = data or Path(experiment.dataset.extra.get("data_yaml", ""))
    else:
        model_config = ModelConfig(name=Path(model).stem, weights=model, imgsz=imgsz)
        train_config = TrainConfig(epochs=epochs, batch=batch, imgsz=imgsz)
        data_yaml = data

    if not data_yaml or not Path(data_yaml).exists():
        die(
            "No dataset given. Pass --data path/to/data.yaml, or run "
            "`pedx data prepare --dataset crowdhuman` (or `pedx data synth`) first."
        )
        return

    if model_config.backend != "ultralytics":
        die(f"Training backend {model_config.backend!r} is not implemented; use an Ultralytics model.")
        return

    best = train_ultralytics(
        model_config,
        train_config,
        data_yaml,
        output_dir=output,
        device_info=device_info,
        resume=resume,
    )
    console.print(f"\n  [good]Training complete.[/good] Best weights: [bold]{best}[/bold]\n")


# ---------------------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------------------


@app.command()
def benchmark(
    config: Annotated[Path, typer.Option(help="An experiment YAML.")] = CONFIG_DIR / "experiments" / "benchmark_suite.yaml",
    dataset_root: Annotated[Path | None, typer.Option(help="Override the dataset root.")] = None,
    split: Annotated[str, typer.Option()] = "val",
    max_images: Annotated[int | None, typer.Option(help="Cap, for a fast run.")] = None,
    device: Annotated[str | None, typer.Option()] = None,
    output: Annotated[Path, typer.Option()] = Path("reports"),
    skip_latency: Annotated[bool, typer.Option(help="Skip the timing pass.")] = False,
    models: Annotated[str | None, typer.Option(help="Comma-separated subset of model names.")] = None,
) -> None:
    """Run the full model comparison and generate the report (RQ1 + RQ2)."""
    setup_logging(log_file=output / "benchmark.log")
    from .data.registry import load_dataset
    from .eval.benchmark import benchmark_model
    from .eval.report import write_report

    if not config.exists():
        die(f"Config not found: {config}")
        return

    experiment = ExperimentConfig.from_yaml(config)
    device_info = resolve_device(device or experiment.device)

    if dataset_root:
        experiment.dataset.root = str(dataset_root)
    if not experiment.dataset.root:
        experiment.dataset.root = str(DATA_DIR / "raw" / experiment.dataset.converter)

    selected = experiment.models
    if models:
        wanted = {m.strip() for m in models.split(",")}
        selected = [m for m in experiment.models if m.name in wanted]
        if not selected:
            die(f"No models matched {sorted(wanted)}.")
            return

    banner(
        f"Benchmark: {experiment.name}",
        f"{len(selected)} models | {experiment.dataset.name} [{split}] | {device_info}",
    )

    try:
        annotations = load_dataset(experiment.dataset, split=split, max_images=max_images)
    except FileNotFoundError as exc:
        die(str(exc))
        return

    results = []
    for model_config in selected:
        try:
            results.append(
                benchmark_model(
                    model_config,
                    annotations,
                    experiment.dataset.root,
                    eval_config=experiment.eval,
                    device_info=device_info,
                    measure_latency=not skip_latency,
                )
            )
        except Exception as exc:  # noqa: BLE001 - one bad model must not lose the whole suite
            console.print(f"  [bad]{model_config.name} failed: {exc}[/bad]")

    if not results:
        die("Every model failed; nothing to report.")
        return

    rows = [
        [
            r["name"],
            r.get("family", "-"),
            f"{r['n_params_m']:.1f}" if r.get("n_params_m") else "-",
            f"{(r.get('mr2_reasonable') or float('nan')) * 100:.1f}",
            f"{(r.get('subsets', {}).get('Heavy', {}).get('mr2') or float('nan')) * 100:.1f}",
            f"{r.get('AP', float('nan')):.3f}",
            f"{r.get('ji', float('nan')):.3f}",
            f"{r.get('fps_p50', float('nan')):.1f}",
        ]
        for r in results
    ]
    print_table(
        "Results",
        ["Model", "Family", "Params (M)", "MR2 Reasonable %", "MR2 Heavy %", "AP", "JI", "FPS"],
        rows,
        highlight_col=3,
        higher_is_better=False,
    )

    experiment.save(output / "experiment_config.yaml")
    written = write_report(results, output_dir=output, hardware=results[0].get("hardware"))
    console.print(f"\n  [good]Report written.[/good] See [bold]{written.get('results_md')}[/bold]\n")


# ---------------------------------------------------------------------------------------
# ablate-nms
# ---------------------------------------------------------------------------------------


@app.command("ablate-nms")
def ablate_nms(
    config: Annotated[Path, typer.Option()] = CONFIG_DIR / "experiments" / "nms_ablation.yaml",
    model: Annotated[str | None, typer.Option(help="Which model from the config to ablate.")] = None,
    dataset_root: Annotated[Path | None, typer.Option()] = None,
    split: Annotated[str, typer.Option()] = "val",
    max_images: Annotated[int | None, typer.Option()] = None,
    device: Annotated[str | None, typer.Option()] = None,
    output: Annotated[Path, typer.Option()] = Path("reports"),
    validate_density: Annotated[bool, typer.Option(help="Also check the density proxy against ground truth.")] = True,
) -> None:
    """Run the NMS ablation — the RQ3 experiment.

    Holds the detector fixed and varies only the suppression algorithm, so any difference is
    attributable to post-processing alone.
    """
    setup_logging(log_file=output / "ablation.log")
    import pandas as pd

    from .data.registry import load_dataset
    from .eval.benchmark import run_nms_ablation, validate_density_proxy
    from .eval.report import plot_nms_ablation, to_latex_table, to_markdown_table

    if not config.exists():
        die(f"Config not found: {config}")
        return

    experiment = ExperimentConfig.from_yaml(config)
    device_info = resolve_device(device or experiment.device)

    if dataset_root:
        experiment.dataset.root = str(dataset_root)
    if not experiment.dataset.root:
        experiment.dataset.root = str(DATA_DIR / "raw" / experiment.dataset.converter)

    if not experiment.models:
        die(f"{config} defines no models.")
        return
    model_config = (
        next((m for m in experiment.models if m.name == model), None) if model else experiment.models[0]
    )
    if model_config is None:
        die(f"Model {model!r} not found in {config}.")
        return

    variants = experiment.extra.get("nms_variants") or None

    try:
        annotations = load_dataset(experiment.dataset, split=split, max_images=max_images)
    except FileNotFoundError as exc:
        die(str(exc))
        return

    rows = run_nms_ablation(
        model_config,
        annotations,
        experiment.dataset.root,
        variants=variants,
        eval_config=experiment.eval,
        device_info=device_info,
    )

    print_table(
        f"NMS ablation — {model_config.name}",
        ["Variant", "MR2 Reasonable %", "MR2 Heavy %", "Recall@0.1", "JI", "Dets/img", "NMS ms"],
        [
            [
                r["label"],
                f"{(r['mr2'] or float('nan')) * 100:.2f}",
                f"{(r['mr2_heavy'] or float('nan')) * 100:.2f}",
                f"{(r['recall@0.1fppi'] or float('nan')):.3f}",
                f"{r['ji']:.3f}",
                f"{r['mean_detections']:.1f}",
                f"{(r['nms_ms_p50'] or float('nan')):.2f}",
            ]
            for r in rows
        ],
        highlight_col=1,
        higher_is_better=False,
    )

    density = None
    if validate_density:
        density = validate_density_proxy(
            model_config, annotations, experiment.dataset.root, device_info=device_info
        )
        print_table(
            "Density proxy validity (is the training-free estimate justified?)",
            ["Metric", "Value"],
            [[k.replace("_", " "), f"{v:.3f}" if isinstance(v, float) else v] for k, v in density.items()],
        )

    output.mkdir(parents=True, exist_ok=True)
    plot_nms_ablation(rows, output / "figures" / "nms_ablation")

    df = pd.DataFrame(rows)
    (output / "ablation.md").write_text(
        f"# NMS ablation (RQ3) — {model_config.name}\n\n" + to_markdown_table(df) + "\n",
        encoding="utf-8",
    )
    (output / "ablation.tex").write_text(
        to_latex_table(
            df,
            caption=f"Effect of the suppression algorithm on {model_config.name}.",
            label="nms-ablation",
        ),
        encoding="utf-8",
    )
    with (output / "ablation.json").open("w", encoding="utf-8") as fh:
        json.dump({"model": model_config.name, "rows": rows, "density_proxy": density}, fh, indent=2)

    console.print(f"\n  [good]Ablation complete.[/good] See [bold]{output / 'ablation.md'}[/bold]\n")


# ---------------------------------------------------------------------------------------
# dashboard
# ---------------------------------------------------------------------------------------


@app.command()
def dashboard(
    port: Annotated[int, typer.Option()] = 8501,
) -> None:
    """Launch the Streamlit dashboard."""
    import subprocess
    import sys

    app_path = Path(__file__).parent / "app" / "dashboard.py"
    banner("Launching the PedX dashboard", f"http://localhost:{port}")
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run", str(app_path),
            "--server.port", str(port),
            "--server.headless", "false",
            "--browser.gatherUsageStats", "false",
        ],
        check=False,
    )


if __name__ == "__main__":
    app()
