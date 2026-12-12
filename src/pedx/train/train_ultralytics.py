"""Fine-tuning YOLO / RT-DETR on pedestrian data.

Design principle: **the comparison must be fair.** Every model in the benchmark is trained
from the same config object, on the same exported dataset, with the same seed, schedule and
augmentation policy. Hand-tuning one model's hyper-parameters and not another's is the most
common way a detector comparison ends up measuring effort rather than architecture.

Pedestrian-specific choices that differ from Ultralytics' defaults, and why:

* **Mosaic is closed early.** Mosaic augmentation stitches four images into one, which
  fabricates crowd densities and person scales that never occur in real footage. It helps
  early (more gradient signal per image) and hurts late (the model calibrates its box
  regression to fake geometry), so ``close_mosaic`` disables it for the final epochs.
* **``mixup`` and ``copy_paste`` default to 0.** Blending two crowd scenes produces
  semi-transparent people, and the resulting ambiguous supervision is worse than no
  augmentation for a single-class task with heavy occlusion.
* **Rotation is not used.** Pedestrians are upright. Training the model to find rotated
  people spends capacity on a case that does not occur and measurably costs accuracy on
  the one that does.
* **``single_cls=True``.** The task is person-vs-background.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ..core.config import ModelConfig, TrainConfig
from ..core.device import DeviceInfo, resolve_device
from ..core.logging import banner, get_logger

logger = get_logger(__name__)


def train_ultralytics(
    model_config: ModelConfig,
    train_config: TrainConfig,
    data_yaml: str | Path,
    output_dir: str | Path = "runs/train",
    device_info: DeviceInfo | None = None,
    resume: bool = False,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Fine-tune an Ultralytics detector and return the best-weights path.

    Args:
        model_config: which architecture and starting weights.
        train_config: shared hyper-parameters.
        data_yaml: the ``data.yaml`` written by
            :func:`pedx.data.export.write_yolo_dataset_yaml`.
        output_dir: parent directory for the run.
        device_info: resolved automatically when omitted.
        resume: continue an interrupted run. Essential on Colab, where sessions are
            reclaimed without warning part-way through a long training job.
        extra: passthrough overrides for any Ultralytics argument.

    Returns:
        Path to ``best.pt``.
    """
    from ultralytics import RTDETR, YOLO

    device_info = device_info or resolve_device()
    data_yaml = Path(data_yaml).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Missing dataset file {data_yaml}. Run `pedx data prepare` first."
        )

    output_dir = Path(output_dir)
    run_name = model_config.name

    banner(
        f"Training {model_config.name}",
        f"{device_info} | {train_config.epochs} epochs | imgsz {train_config.imgsz} "
        f"| batch {train_config.batch}",
    )

    is_rtdetr = "rtdetr" in model_config.weights.lower()
    loader = RTDETR if is_rtdetr else YOLO
    model = loader(model_config.weights)

    batch = train_config.batch
    workers = train_config.workers
    if device_info.backend == "mps":
        # MPS has no independent VRAM pool and shares unified memory with the OS; large
        # batches thrash rather than fail cleanly. Multi-worker loading on macOS also
        # regularly deadlocks with the fork start method.
        batch = min(batch, 8)
        workers = min(workers, 2)
        logger.warning(
            "MPS detected: capping batch to %d and workers to %d. Train on CUDA "
            "(Colab notebook: notebooks/02_train_colab.ipynb) for the final results.",
            batch,
            workers,
        )
    elif device_info.backend == "cpu":
        logger.warning("Training on CPU will take many hours. This is for smoke tests only.")

    args: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": train_config.epochs,
        "imgsz": train_config.imgsz,
        "batch": batch,
        "device": device_info.ultralytics_arg,
        "workers": workers,
        "project": str(output_dir),
        "name": run_name,
        "exist_ok": True,
        "seed": train_config.seed,
        "deterministic": train_config.deterministic,
        "patience": train_config.patience,
        "optimizer": train_config.optimizer,
        "lr0": train_config.lr0,
        "lrf": train_config.lrf,
        "cos_lr": train_config.cos_lr,
        "warmup_epochs": train_config.warmup_epochs,
        "single_cls": True,
        "amp": device_info.supports_amp,
        # --- augmentation, per the module docstring ---
        "mosaic": train_config.mosaic,
        "close_mosaic": train_config.close_mosaic,
        "mixup": train_config.mixup,
        "copy_paste": 0.0,
        "degrees": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": train_config.fliplr,
        "scale": train_config.scale,
        "hsv_v": train_config.hsv_v,
        "plots": True,
        "val": True,
        "resume": resume,
        **(extra or {}),
        **train_config.extra,
    }

    logger.info("Ultralytics arguments: %s", json.dumps({k: str(v) for k, v in args.items()}))
    model.train(**args)

    run_dir = output_dir / run_name
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(
            f"Training finished but {best} is missing. Check {run_dir} for errors."
        )

    # Copy the winning weights somewhere stable and predictable, so downstream commands do
    # not have to know Ultralytics' directory conventions.
    assets = Path("assets")
    assets.mkdir(exist_ok=True)
    stable = assets / f"{run_name}_best.pt"
    shutil.copy2(best, stable)

    logger.info("Best weights: %s (copied to %s)", best, stable)
    return best


def export_model(
    weights: str | Path,
    formats: tuple[str, ...] = ("onnx",),
    imgsz: int = 640,
    half: bool = False,
    device: str | None = None,
) -> dict[str, Path]:
    """Export trained weights to deployment formats.

    Worth a paragraph in the write-up: ONNX Runtime is usually meaningfully faster than
    PyTorch eager mode on CPU, which is the realistic deployment target for edge hardware
    in a station or mall. Reporting both makes the deployment argument concrete rather than
    hypothetical.

    Returns:
        Mapping from format name to the exported file. Formats that fail are logged and
        omitted rather than aborting the whole export.
    """
    from ultralytics import YOLO

    device_info = resolve_device(device)
    model = YOLO(str(weights))
    exported: dict[str, Path] = {}

    for fmt in formats:
        try:
            path = model.export(
                format=fmt,
                imgsz=imgsz,
                half=half and device_info.supports_half,
                device=device_info.ultralytics_arg,
                simplify=True,
            )
            exported[fmt] = Path(path)
            logger.info("Exported %s -> %s", fmt, path)
        except Exception as exc:  # noqa: BLE001 - one bad format must not kill the rest
            logger.error("Export to %s failed: %s", fmt, exc)

    return exported
