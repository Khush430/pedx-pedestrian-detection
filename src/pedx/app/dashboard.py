"""Streamlit dashboard: the live demo and the interactive NMS explorer.

Launch with ``pedx dashboard``.

Four tabs, each doing a job the CLI cannot:

* **Live** — webcam or uploaded video with tracking, counting and crowd alerts. The viva demo.
* **NMS explorer** — drag the overlap and threshold sliders and watch greedy NMS delete a
  person in real time. The most persuasive way to explain RQ3 to someone in thirty seconds.
* **Compare** — the same frame under two different suppression algorithms, side by side.
* **Results** — the generated report figures, if a benchmark has been run.

Streamlit reruns the whole script on every widget interaction, so anything expensive
(loading a detector) is cached and anything stateful (the tracker, the counters) lives in
``st.session_state``. Without that, every slider drag would reload the model and reset every
identity.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

st.set_page_config(
    page_title="PedX — pedestrian detection in dense crowds",
    page_icon="🚶",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------------------
# cached resources
# ---------------------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading detector…")
def load_detector(model_name: str, device: str, imgsz: int) -> Any:
    """Load and cache a detector.

    Keyed on the arguments, so switching model or device builds a new one while repeated
    reruns with the same settings reuse it. Loading YOLO takes a few seconds; doing it on
    every slider drag would make the dashboard unusable.
    """
    from pedx.models.factory import build_from_name

    return build_from_name(model_name, device=None if device == "auto" else device, imgsz=imgsz)


@st.cache_data(show_spinner=False)
def make_demo_frame(overlap: float, n_people: int, seed: int) -> tuple[np.ndarray, list[Any]]:
    """Render a synthetic crowd frame at a designed overlap."""
    from pedx.data.synthetic import generate_crowd_image

    image, boxes = generate_crowd_image(
        width=900, height=520, n_people=n_people, target_overlap=overlap,
        rng=np.random.default_rng(seed),
    )
    return image, boxes


# ---------------------------------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------------------------------


def sidebar() -> dict[str, Any]:
    from pedx.core.device import resolve_device
    from pedx.nms import NMS_VARIANTS

    st.sidebar.title("PedX")
    st.sidebar.caption("Real-time pedestrian detection in dense crowds")

    try:
        device_info = resolve_device()
        st.sidebar.success(f"Device: {device_info}")
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Device error: {exc}")

    st.sidebar.header("Model")
    model = st.sidebar.selectbox(
        "Detector",
        ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "rtdetr-l.pt"],
        index=1,
        help="Downloads automatically on first use. Point at your own fine-tuned .pt for the trained model.",
    )
    custom = st.sidebar.text_input("…or a path to your own weights", value="")
    device = st.sidebar.selectbox("Device", ["auto", "mps", "cuda", "cpu"], index=0)
    imgsz = st.sidebar.select_slider("Inference size", [416, 512, 640, 960, 1280], value=640)

    st.sidebar.header("Detection")
    conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
    iou = st.sidebar.slider("NMS IoU threshold", 0.30, 0.95, 0.60, 0.05)

    nms_choice = st.sidebar.selectbox(
        "Suppression algorithm",
        ["framework default", *NMS_VARIANTS.keys()],
        index=0,
        help=(
            "'framework default' uses the detector's own NMS. Anything else disables it and "
            "applies the chosen variant to the raw candidates — this is how the RQ3 method "
            "is deployed, not just measured."
        ),
    )

    st.sidebar.header("Tracking & analytics")
    track = st.sidebar.checkbox("Track identities (ByteTrack)", value=True)
    trails = st.sidebar.checkbox("Motion trails", value=True, disabled=not track)
    heatmap = st.sidebar.checkbox("Crowd-density heatmap", value=False, disabled=not track)
    alert_threshold = st.sidebar.number_input("Crowd alert threshold (people)", 5, 500, 40, 5)

    return {
        "model": custom.strip() or model,
        "device": device,
        "imgsz": int(imgsz),
        "conf": conf,
        "iou": iou,
        "nms": None if nms_choice == "framework default" else nms_choice,
        "track": track,
        "trails": trails,
        "heatmap": heatmap,
        "alert_threshold": int(alert_threshold),
    }


# ---------------------------------------------------------------------------------------
# tab 1: live
# ---------------------------------------------------------------------------------------


def tab_live(settings: dict[str, Any]) -> None:
    from pedx.rt.pipeline import PipelineConfig, RealTimePipeline
    from pedx.track.counters import LineCounter

    st.subheader("Live detection")
    st.caption(
        "Point at a webcam, an uploaded video, or an RTSP stream. Latency, crowd level and "
        "footfall update per frame."
    )

    left, right = st.columns([2, 1])
    with left:
        source_kind = st.radio(
            "Source", ["Webcam", "Upload a video", "RTSP / URL"], horizontal=True
        )
    with right:
        max_frames = st.number_input("Stop after N frames (0 = unlimited)", 0, 100000, 300, 50)

    source: str | int | None = None
    if source_kind == "Webcam":
        source = int(st.number_input("Camera index", 0, 8, 0))
        st.info(
            "Browser-hosted Streamlit cannot reach your camera directly — this reads the "
            "camera of the machine running the server. On macOS, grant Terminal camera "
            "access in System Settings › Privacy & Security › Camera."
        )
    elif source_kind == "Upload a video":
        upload = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv", "webm"])
        if upload is not None:
            # Streamlit hands us bytes; OpenCV needs a real path.
            temp = Path(st.session_state.get("_upload_dir", ".")) / f"_pedx_upload_{upload.name}"
            temp.write_bytes(upload.getbuffer())
            source = str(temp)
    else:
        url = st.text_input("Stream URL", placeholder="rtsp://user:pass@host:554/stream")
        source = url.strip() or None

    add_line = st.checkbox("Add a footfall counting line across the middle", value=False)

    if not st.button("Start", type="primary", disabled=source is None):
        return

    try:
        detector = load_detector(settings["model"], settings["device"], settings["imgsz"])
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the model: {exc}")
        return

    lines = []
    if add_line:
        lines.append(LineCounter(name="gate", start=(0.0, 260.0), end=(900.0, 260.0)))

    config = PipelineConfig(
        conf=settings["conf"],
        iou=settings["iou"],
        imgsz=settings["imgsz"],
        nms_variant=settings["nms"],
        track=settings["track"],
        show_trails=settings["trails"],
        show_heatmap=settings["heatmap"],
        crowd_alert_threshold=settings["alert_threshold"],
        crowd_critical_threshold=settings["alert_threshold"] * 2,
        lines=lines,
    )
    pipeline = RealTimePipeline(detector, config)

    frame_slot = st.empty()
    metric_slots = st.columns(5)
    chart_slot = st.empty()

    history: list[dict[str, Any]] = []
    stop = st.button("Stop")

    try:
        for result in pipeline.run(source, max_frames=int(max_frames) or None):  # type: ignore[arg-type]
            # Streamlit expects RGB; the whole pipeline works in BGR.
            frame_slot.image(result.frame[:, :, ::-1], use_container_width=True)

            stats = result.stats
            for slot, (label, value) in zip(
                metric_slots,
                [
                    ("People", stats.get("n_detections", 0)),
                    ("Tracked", stats.get("n_tracks", 0)),
                    ("Total seen", stats.get("total_identities", 0)),
                    ("FPS", f"{stats.get('fps', 0):.1f}"),
                    ("Level", str(stats.get("level", "-")).upper()),
                ],
                strict=False,
            ):
                slot.metric(label, value)

            history.append(
                {
                    "frame": result.frame_index,
                    "people": stats.get("n_detections", 0),
                    "smoothed": stats.get("smoothed", 0),
                }
            )
            # Redraw the chart occasionally: doing it per frame dominates the frame budget
            # and makes the reported FPS a measure of Streamlit rather than the detector.
            if len(history) % 15 == 0:
                import pandas as pd

                chart_slot.line_chart(
                    pd.DataFrame(history).set_index("frame")[["people", "smoothed"]],
                    height=180,
                )
            if stop:
                break
    except Exception as exc:  # noqa: BLE001
        st.error(f"Pipeline failed: {exc}")

    summary = pipeline.summary()
    if summary:
        st.success(
            f"Processed {int(summary['n_frames'])} frames — "
            f"median {summary['p50_latency_ms']:.1f} ms ({summary['mean_fps']:.1f} FPS), "
            f"p95 {summary['p95_latency_ms']:.1f} ms"
        )
    for line in lines:
        st.write(f"**{line.name}** — in: {line.count_in}, out: {line.count_out}, net: {line.net}")


# ---------------------------------------------------------------------------------------
# tab 2: the NMS explorer
# ---------------------------------------------------------------------------------------


def tab_nms_explorer() -> None:
    from pedx.core.types import ImageAnnotation
    from pedx.data.synthetic import simulate_detections
    from pedx.nms import NMS_VARIANTS, apply_nms
    from pedx.nms.adaptive import estimate_density
    from pedx.rt import viz

    st.subheader("Why greedy NMS fails in crowds")
    st.caption(
        "Drag the overlap slider. As people move closer together, greedy NMS starts deleting "
        "real pedestrians — because it cannot tell 'two people overlapping' from "
        "'one person detected twice'."
    )

    c1, c2, c3 = st.columns(3)
    overlap = c1.slider("Designed overlap between people (IoU)", 0.0, 0.9, 0.65, 0.05)
    threshold = c2.slider("NMS IoU threshold", 0.3, 0.95, 0.6, 0.05)
    n_people = c3.slider("People in the scene", 2, 24, 10, 1)

    gamma = st.slider(
        "How steeply detector confidence falls with occlusion (γ)",
        0.0, 1.5, 0.4, 0.1,
        help=(
            "The regime parameter. At γ=0 the network still scores occluded people highly, so "
            "recall lost to suppression is recoverable. At high γ confidence collapses and no "
            "suppression rule can help — the information is gone before NMS runs."
        ),
    )

    image, boxes = make_demo_frame(overlap, n_people, seed=7)
    annotation = ImageAnnotation("demo", "demo.jpg", image.shape[1], image.shape[0], boxes, "demo")

    candidates = simulate_detections(
        annotation, rng=np.random.default_rng(11), occlusion_penalty=gamma
    )
    density = estimate_density(candidates.boxes, candidates.scores)
    n_required = annotation.n_valid

    st.write(
        f"**{n_required} people** in the scene · **{len(candidates)} raw candidates** · "
        f"mean estimated density **{density.mean():.2f}**"
    )

    variants = st.multiselect(
        "Suppression algorithms to compare",
        list(NMS_VARIANTS),
        default=["greedy", "soft-gaussian", "crowd-aware"],
    )

    columns = st.columns(max(len(variants), 1))
    for column, variant in zip(columns, variants, strict=False):
        kept, extras = apply_nms(
            candidates, variant=variant, iou_threshold=threshold, max_det=300, score_threshold=0.30
        )
        rendered = viz.draw_detections(image, kept, colour_by="score")
        with column:
            st.markdown(f"**{NMS_VARIANTS[variant]}**")
            st.image(rendered[:, :, ::-1], use_container_width=True)
            found = len(kept)
            delta = found - n_required
            st.metric(
                "Boxes kept",
                found,
                delta=f"{delta:+d} vs {n_required} people",
                delta_color="off" if delta == 0 else ("inverse" if delta < 0 else "normal"),
            )
            if "mean_density" in extras:
                st.caption(f"crowded fraction: {extras.get('crowded_fraction', 0):.0%}")

    st.info(
        "Boxes are drawn at a 0.30 display threshold and coloured by confidence "
        "(red = low, green = high). Detections here are **simulated** from the ground truth "
        "rather than produced by a network — the question is about post-processing, and a "
        "real backbone would add confounds. See `pedx.data.synthetic.simulate_detections`."
    )


# ---------------------------------------------------------------------------------------
# tab 3: side-by-side on a real image
# ---------------------------------------------------------------------------------------


def tab_compare(settings: dict[str, Any]) -> None:
    from pedx.nms import NMS_VARIANTS, apply_nms
    from pedx.rt import viz

    st.subheader("Compare suppression on a real image")
    st.caption("Upload a crowded photo and compare two algorithms on identical candidates.")

    upload = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"], key="compare_upload")
    if upload is None:
        return

    import cv2

    buffer = np.frombuffer(upload.getbuffer(), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not decode that image.")
        return

    try:
        detector = load_detector(settings["model"], settings["device"], settings["imgsz"])
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load the model: {exc}")
        return

    left, right = st.columns(2)
    variant_a = left.selectbox("Algorithm A", list(NMS_VARIANTS), index=list(NMS_VARIANTS).index("greedy"))
    variant_b = right.selectbox("Algorithm B", list(NMS_VARIANTS), index=list(NMS_VARIANTS).index("crowd-aware"))

    with st.spinner("Running inference once, then both algorithms…"):
        started = time.perf_counter()
        # Inference runs ONCE; both algorithms see identical candidates. Anything else would
        # compare two inferences rather than two suppression rules.
        candidates = detector.predict_raw(image, conf=0.01, imgsz=settings["imgsz"], max_det=2000)
        inference_ms = (time.perf_counter() - started) * 1000

    st.write(f"{len(candidates)} raw candidates in {inference_ms:.0f} ms")

    for column, variant in ((left, variant_a), (right, variant_b)):
        start = time.perf_counter()
        kept, _ = apply_nms(
            candidates,
            variant=variant,
            iou_threshold=settings["iou"],
            max_det=300,
            score_threshold=settings["conf"],
        )
        elapsed = (time.perf_counter() - start) * 1000
        with column:
            st.markdown(f"**{NMS_VARIANTS[variant]}**")
            st.image(viz.draw_detections(image, kept)[:, :, ::-1], use_container_width=True)
            st.metric("People detected", len(kept))
            st.caption(f"suppression cost: {elapsed:.1f} ms")


# ---------------------------------------------------------------------------------------
# tab 4: results
# ---------------------------------------------------------------------------------------


def tab_results() -> None:
    st.subheader("Benchmark results")

    reports = Path("reports")
    figures = reports / "figures"

    if not reports.exists():
        st.info(
            "No results yet. Generate them with:\n\n"
            "```bash\n"
            "pedx simulate-nms          # controlled RQ3 experiment, no dataset needed\n"
            "pedx benchmark --config configs/experiments/benchmark_suite.yaml\n"
            "pedx ablate-nms --config configs/experiments/nms_ablation.yaml\n"
            "```"
        )
        return

    for name, caption in (
        ("pareto", "RQ2 — accuracy vs speed. Bottom-right is best."),
        ("subset_breakdown", "RQ1 — where detectors fail, by scale and occlusion."),
        ("nms_ablation", "RQ3 — effect of the suppression algorithm."),
        ("overlap_sensitivity", "RQ3 controlled — miss rate as designed crowding increases."),
        ("miss_rate_fppi", "Miss-rate/FPPI curves underlying MR⁻²."),
    ):
        png = figures / f"{name}.png"
        if png.exists():
            st.markdown(f"**{caption}**")
            st.image(str(png), use_container_width=True)
            csv = figures / f"{name}.csv"
            if csv.exists():
                with st.expander("Table view (the numbers behind this figure)"):
                    import pandas as pd

                    st.dataframe(pd.read_csv(csv), use_container_width=True)

    for markdown_file in ("results.md", "ablation.md"):
        path = reports / markdown_file
        if path.exists():
            with st.expander(markdown_file):
                st.markdown(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------


def main() -> None:
    settings = sidebar()

    st.title("Pedestrian detection in dense crowds")
    st.markdown(
        "Comparative benchmark and real-time system. "
        "**Research question:** how do detectors trade accuracy against real-time throughput "
        "in dense, occluded crowds — and can crowd-aware NMS recover the recall greedy "
        "suppression destroys?"
    )

    live, explorer, compare, results = st.tabs(
        ["Live", "Why NMS fails", "Compare on an image", "Results"]
    )
    with live:
        tab_live(settings)
    with explorer:
        tab_nms_explorer()
    with compare:
        tab_compare(settings)
    with results:
        tab_results()


main()
