"""Streamlit web application for the Hybrid Facial Stress Detection System.

Features a 2-tab layout:
1. Image (Upload / Capture): single-image analysis with mesh overlay & charts.
2. Real-Time Live / Video: WebRTC live webcam monitoring and video file analysis.
"""

from __future__ import annotations

import os

# Must be set before TensorFlow/MediaPipe import to avoid oneDNN CPU contention
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_LABELS,
    DEFAULT_CNN_WEIGHT,
    DEFAULT_LANDMARK_WEIGHT,
)
from src.predictor import (
    HybridStressPredictor,
    SmoothStressTracker,
    annotate_frame,
    get_runtime_info,
    load_metrics,
)

st.set_page_config(
    page_title="Hybrid Facial Stress Detector",
    page_icon="🧠",
    layout="wide",
)

BADGE_STYLES = {
    "stress": ("#EF4444", "rgba(239, 68, 68, 0.14)", "Detected elevated facial stress cues"),
    "neutral": ("#F59E0B", "rgba(245, 158, 11, 0.14)", "Detected calm / neutral expression"),
    "non_stress": ("#10B981", "rgba(16, 185, 129, 0.14)", "Detected relaxed / positive expression"),
}

MODE_MAP = {
    "Hybrid Ensemble": "hybrid",
    "MediaPipe Landmarks": "landmark",
    "CNN (3-class)": "cnn",
}

DEFAULT_ICE_SERVERS = [{"urls": ["stun:stun.l.google.com:19302"]}]


@st.cache_data(ttl=3600, show_spinner=False)
def get_ice_servers() -> list[dict]:
    """Return Twilio TURN/STUN ICE servers if configured in st.secrets, else Google STUN.

    Supports both:
    1. Standard API Key auth: TWILIO_ACCOUNT_SID + TWILIO_API_KEY_SID + TWILIO_API_KEY_SECRET
    2. Auth Token fallback:   TWILIO_ACCOUNT_SID + TWILIO_AUTH_TOKEN
    """
    try:
        account_sid = st.secrets.get("TWILIO_ACCOUNT_SID")
        api_key_sid = st.secrets.get("TWILIO_API_KEY_SID")
        api_key_secret = st.secrets.get("TWILIO_API_KEY_SECRET")
        auth_token = st.secrets.get("TWILIO_AUTH_TOKEN")

        if account_sid and api_key_sid and api_key_secret:
            from twilio.rest import Client

            client = Client(api_key_sid, api_key_secret, account_sid)
            token = client.tokens.create()
            if token.ice_servers:
                return token.ice_servers
        elif account_sid and auth_token:
            from twilio.rest import Client

            client = Client(account_sid, auth_token)
            token = client.tokens.create()
            if token.ice_servers:
                return token.ice_servers
    except Exception:
        pass
    return DEFAULT_ICE_SERVERS

st.markdown(
    """
    <style>
    .prediction-card {
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .prediction-label {
        font-size: 2rem;
        font-weight: 700;
        margin: 0.15rem 0;
        letter-spacing: -0.02em;
    }
    .prediction-sub {
        font-size: 0.92rem;
        opacity: 0.85;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading Hybrid Stress Detection models...")
def get_predictor() -> HybridStressPredictor:
    predictor = HybridStressPredictor()
    predictor.preload()
    return predictor


@st.cache_data(show_spinner=False)
def cached_runtime_info() -> dict:
    return get_runtime_info()


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert an uploaded/camera PIL image to an upright OpenCV BGR array."""
    upright = ImageOps.exif_transpose(pil_image).convert("RGB")
    rgb = np.array(upright)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def create_video_writer(output_path: str, fps: float, width: int, height: int):
    """Open an MP4 VideoWriter, preferring H.264 (avc1) and falling back to mp4v."""
    safe_fps = fps if fps and fps > 1.0 else 24.0
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(output_path, fourcc, safe_fps, (width, height))
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError("Could not initialize OpenCV VideoWriter for MP4 output.")


class StressVideoProcessor(VideoProcessorBase):
    """WebRTC video processor applying SmoothStressTracker frame-by-frame."""

    def __init__(self) -> None:
        self._cfg_lock = threading.Lock()
        self.mode: str = "hybrid"
        self.landmark_weight: float = DEFAULT_LANDMARK_WEIGHT
        self.clahe_enabled: bool = True
        self.show_mesh: bool = False
        self.frame_skip: int = 3
        self.window_size: int = 5
        self._fps_ema: float = 0.0
        self._last_ts: float | None = None
        self.tracker = SmoothStressTracker(
            predictor=get_predictor(),
            frame_skip=self.frame_skip,
            window_size=self.window_size,
        )

    def update_config(
        self,
        *,
        mode: str,
        landmark_weight: float,
        clahe_enabled: bool,
        show_mesh: bool,
        frame_skip: int,
        window_size: int,
    ) -> None:
        with self._cfg_lock:
            self.mode = mode
            self.landmark_weight = landmark_weight
            self.clahe_enabled = clahe_enabled
            self.show_mesh = show_mesh
            self.frame_skip = max(1, int(frame_skip))
            self.window_size = max(1, int(window_size))
            self.tracker.frame_skip = self.frame_skip
            self.tracker.window_size = self.window_size

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        try:
            now = time.perf_counter()
            if self._last_ts is not None:
                dt = max(now - self._last_ts, 1e-4)
                inst_fps = 1.0 / dt
                self._fps_ema = (
                    inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)
                )
            self._last_ts = now

            with self._cfg_lock:
                mode = self.mode
                landmark_weight = self.landmark_weight
                clahe_enabled = self.clahe_enabled
                show_mesh = self.show_mesh

            img_bgr = frame.to_ndarray(format="bgr24")
            label, confidence, _probs, face_box, landmarks, _latency, _ran = (
                self.tracker.update(
                    img_bgr,
                    mode=mode,
                    landmark_weight=landmark_weight,
                    clahe_enabled=clahe_enabled,
                )
            )
            annotated = annotate_frame(
                img_bgr,
                label=label,
                confidence=confidence,
                face_box=face_box,
                landmarks=landmarks,
                fps=self._fps_ema if self._fps_ema > 0 else None,
                show_mesh=show_mesh,
            )
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")
        except Exception:
            # Never crash the WebRTC stream on an unexpected frame error
            return frame


def render_image_results(result: dict, original_bgr: np.ndarray, show_mesh: bool) -> None:
    col_img, col_out = st.columns([1.05, 1.0], gap="large")

    with col_img:
        display_bgr = result["annotated_image_bgr"] if show_mesh else original_bgr
        caption = "MediaPipe 468-point Face Mesh Overlay" if show_mesh else "Input Image"
        st.image(bgr_to_rgb(display_bgr), caption=caption, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.image(
                bgr_to_rgb(result["face_crop_bgr"]),
                caption="Cropped Face Region",
                use_container_width=True,
            )
        with c2:
            st.image(
                result["face_crop_48_gray"],
                caption="CNN Input (48×48 Grayscale)",
                use_container_width=True,
                clamp=True,
            )

    with col_out:
        label = result["label"]
        display_name = CLASS_DISPLAY_NAMES.get(label, label.title())
        accent, bg, subtitle = BADGE_STYLES.get(
            label, ("#6366F1", "rgba(99, 102, 241, 0.14)", "")
        )

        st.markdown(
            f"""
            <div class="prediction-card" style="background: {bg}; border-left: 5px solid {accent};">
                <div style="font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.75;">
                    Predicted State
                </div>
                <div class="prediction-label" style="color: {accent};">{display_name}</div>
                <p class="prediction-sub">{subtitle}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2 = st.columns(2)
        m1.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
        m2.metric("Inference Latency", f"{result['latency_ms']:.1f} ms")

        st.subheader("Class Probabilities")
        chart_data = {}
        index_labels = [CLASS_DISPLAY_NAMES[lbl] for lbl in CLASS_LABELS]

        if result["probs_landmark"] is not None:
            chart_data["Landmark RF"] = [
                round(result["probs_landmark"][lbl] * 100, 1) for lbl in CLASS_LABELS
            ]
        if result["probs_cnn"] is not None:
            chart_data["CNN (48×48)"] = [
                round(result["probs_cnn"][lbl] * 100, 1) for lbl in CLASS_LABELS
            ]
        if result["probs_hybrid"] is not None:
            chart_data["Hybrid Fusion"] = [
                round(result["probs_hybrid"][lbl] * 100, 1) for lbl in CLASS_LABELS
            ]

        df_probs = pd.DataFrame(chart_data, index=index_labels)
        st.bar_chart(df_probs, height=280)
        st.dataframe(df_probs.style.format("{:.1f}%"), use_container_width=True)


def render_metrics_section() -> None:
    with st.expander("Model Metrics & Confusion Matrix", expanded=False):
        st.markdown(
            """
            **Dual-Pipeline Late Fusion Architecture**

            1. **Geometric Branch (`Landmark RF`)**: Extracts 468 2D facial landmarks via MediaPipe,
               applies per-face centroid & isotropic RMS-radius normalization, scales with
               `StandardScaler`, and classifies using a balanced 200-tree `RandomForestClassifier`.
            2. **Appearance Branch (`CNN`)**: Crops the detected face (~10% padding), converts to
               grayscale (optional CLAHE when dim), resizes to `48×48×1` in `[0, 1]`, and runs direct
               forward-pass inference (`training=False`) on `cnn_stress_3class.h5`.
            3. **Late Fusion**: Weighted average across `neutral`, `non_stress`, and `stress`.
            """
        )

        metrics = load_metrics()
        if metrics:
            st.markdown("#### Landmark RandomForest Hold-Out Metrics (20% Stratified Split)")
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
            mc2.metric("Macro F1", f"{metrics['macro_f1'] * 100:.2f}%")
            mc3.metric("Train Samples", f"{metrics['train_samples']:,}")
            mc4.metric("Test Samples", f"{metrics['test_samples']:,}")

            cm_df = pd.DataFrame(
                metrics["confusion_matrix"],
                index=[f"True: {CLASS_DISPLAY_NAMES[c]}" for c in metrics["class_labels"]],
                columns=[f"Pred: {CLASS_DISPLAY_NAMES[c]}" for c in metrics["class_labels"]],
            )
            st.caption("Confusion Matrix")
            st.dataframe(cm_df, use_container_width=True)

            if metrics.get("notes"):
                st.info(metrics["notes"])
        else:
            st.caption("No `models/model_metrics.json` found yet. Run `python src/train_landmarks.py`.")


def process_uploaded_video(
    uploaded_file,
    predictor: HybridStressPredictor,
    *,
    mode: str,
    landmark_weight: float,
    clahe_enabled: bool,
    show_mesh: bool,
    frame_skip: int,
    window_size: int,
) -> None:
    """Process an uploaded video with live preview, summary charts, and download."""
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    input_path = None
    output_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as in_tmp:
            in_tmp.write(uploaded_file.getbuffer())
            input_path = in_tmp.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as out_tmp:
            output_path = out_tmp.name

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            st.error("Unable to open the uploaded video file. Please try another format.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if width <= 0 or height <= 0:
            cap.release()
            st.error("Uploaded video has invalid dimensions.")
            return

        writer, used_codec = create_video_writer(output_path, src_fps, width, height)
        tracker = SmoothStressTracker(
            predictor=predictor,
            frame_skip=frame_skip,
            window_size=window_size,
        )
        tracker.reset()

        progress_bar = st.progress(0.0, text="Starting video analysis...")
        status_placeholder = st.empty()
        preview_placeholder = st.empty()

        frame_idx = 0
        counts: Counter[str] = Counter()
        inference_latencies: list[float] = []
        timeline_rows: list[dict] = []
        preview_interval = max(1, min(6, int(frame_skip) + 1))

        t_start = time.perf_counter()
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            label, confidence, probs, face_box, landmarks, latency_ms, ran_inference = (
                tracker.update(
                    frame_bgr,
                    mode=mode,
                    landmark_weight=landmark_weight,
                    clahe_enabled=clahe_enabled,
                )
            )
            if ran_inference:
                inference_latencies.append(latency_ms)

            elapsed = max(time.perf_counter() - t_start, 1e-4)
            running_fps = (frame_idx + 1) / elapsed

            if label is not None and probs is not None:
                counts[label] += 1
                timeline_rows.append(
                    {
                        "Time (s)": round(frame_idx / src_fps, 2),
                        "Stress (%)": round(probs["stress"] * 100, 1),
                        "Neutral (%)": round(probs["neutral"] * 100, 1),
                        "Non-Stress (%)": round(probs["non_stress"] * 100, 1),
                    }
                )
            else:
                counts["no_face"] += 1

            annotated = annotate_frame(
                frame_bgr,
                label=label,
                confidence=confidence,
                face_box=face_box,
                landmarks=landmarks,
                fps=running_fps,
                show_mesh=show_mesh,
            )
            writer.write(annotated)

            if frame_idx % preview_interval == 0:
                if total_frames > 0:
                    frac = min(1.0, (frame_idx + 1) / total_frames)
                    progress_bar.progress(
                        frac,
                        text=f"Processing frame {frame_idx + 1} / {total_frames} ({frac * 100:.0f}%)",
                    )
                else:
                    progress_bar.progress(0.5, text=f"Processing frame {frame_idx + 1}...")

                state_text = (
                    f"{CLASS_DISPLAY_NAMES[label]} ({confidence * 100:.1f}%)"
                    if label is not None
                    else "No face detected"
                )
                status_placeholder.caption(
                    f"Live FPS: **{running_fps:.1f}** · Current state: **{state_text}**"
                )
                preview_placeholder.image(
                    bgr_to_rgb(annotated),
                    caption=f"Preview — Frame {frame_idx + 1}",
                    use_container_width=True,
                )

            frame_idx += 1

        cap.release()
        writer.release()

        total_elapsed = max(time.perf_counter() - t_start, 1e-4)
        avg_fps = frame_idx / total_elapsed if frame_idx > 0 else 0.0
        avg_inf_ms = (
            float(np.mean(inference_latencies)) if inference_latencies else 0.0
        )

        progress_bar.progress(1.0, text=f"Completed {frame_idx} frames!")
        status_placeholder.success(
            f"Finished processing **{frame_idx}** frames in **{total_elapsed:.1f}s** "
            f"(codec: `{used_codec}`)."
        )

        st.subheader("Video Analysis Summary")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Frames Processed", f"{frame_idx:,}")
        m2.metric("Average FPS", f"{avg_fps:.1f}")
        m3.metric("Avg Inference Latency", f"{avg_inf_ms:.1f} ms")

        detected_total = sum(counts[c] for c in CLASS_LABELS)
        c_dist, c_time = st.columns([1.0, 1.3], gap="large")

        with c_dist:
            st.markdown("#### Stress Distribution (% of Detected Frames)")
            if detected_total > 0:
                dist_df = pd.DataFrame(
                    {
                        "Share (%)": [
                            round(counts[lbl] / detected_total * 100, 1)
                            for lbl in CLASS_LABELS
                        ]
                    },
                    index=[CLASS_DISPLAY_NAMES[lbl] for lbl in CLASS_LABELS],
                )
                st.bar_chart(dist_df, height=260)
                st.caption(
                    f"Detected face frames: **{detected_total}** · No-face frames: **{counts['no_face']}**"
                )
            else:
                st.warning("No faces were detected in this video.")

        with c_time:
            st.markdown("#### Smoothed Stress Probability Over Time")
            if timeline_rows:
                tl_df = pd.DataFrame(timeline_rows).set_index("Time (s)")
                st.line_chart(tl_df[["Stress (%)"]], height=260)
            else:
                st.caption("Timeline unavailable because no faces were detected.")

        with open(output_path, "rb") as f:
            video_bytes = f.read()

        out_name = f"annotated_{Path(uploaded_file.name).stem}.mp4"
        st.download_button(
            label="⬇️ Download Annotated Video (.mp4)",
            data=video_bytes,
            file_name=out_name,
            mime="video/mp4",
            use_container_width=True,
        )
    finally:
        for path in (input_path, output_path):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass


def render_image_tab(
    predictor: HybridStressPredictor,
    *,
    mode: str,
    landmark_weight: float,
    cnn_weight: float,
    clahe_enabled: bool,
    show_mesh: bool,
) -> None:
    src_choice = st.radio(
        "Image Source",
        ["Upload Image", "Camera Snapshot"],
        horizontal=True,
        label_visibility="collapsed",
    )

    input_image: Image.Image | None = None
    if src_choice == "Upload Image":
        uploaded = st.file_uploader(
            "Upload a front-facing portrait image",
            type=["jpg", "jpeg", "png"],
            help="Max upload size: 10 MB",
        )
        if uploaded is not None:
            input_image = Image.open(uploaded)
    else:
        snapshot = st.camera_input("Take a snapshot using your webcam")
        if snapshot is not None:
            input_image = Image.open(snapshot)

    if input_image is not None:
        image_bgr = pil_to_bgr(input_image)
        with st.spinner("Analyzing facial landmarks and expression..."):
            result = predictor.predict(
                image_bgr,
                mode=mode,
                w_landmark=landmark_weight,
                w_cnn=cnn_weight,
                clahe_enabled=clahe_enabled,
                draw_overlay=show_mesh,
            )

        if result is None:
            st.warning("No face detected. Try a clearer, front-facing photo.")
            st.image(bgr_to_rgb(image_bgr), caption="Input Image", width=480)
        else:
            render_image_results(result, image_bgr, show_mesh=show_mesh)
    else:
        st.info("Upload an image or capture a camera snapshot above to run stress detection.")

    st.divider()
    render_metrics_section()


def render_realtime_tab(
    predictor: HybridStressPredictor,
    *,
    mode: str,
    landmark_weight: float,
    clahe_enabled: bool,
    show_mesh: bool,
    frame_skip: int,
    window_size: int,
) -> None:
    sub_mode = st.radio(
        "Real-Time Source",
        ["Live Webcam (Real-Time)", "Upload Video"],
        horizontal=True,
    )

    if sub_mode == "Live Webcam (Real-Time)":
        st.info(
            "Click **START** below and allow camera permission in your browser. "
            "Adjust **Frame Skip** and **Smoothing Window** in the sidebar for smoother FPS."
        )
        ctx = webrtc_streamer(
            key="facial-stress-live",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=StressVideoProcessor,
            async_processing=True,
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={"iceServers": get_ice_servers()},
        )
        if ctx.video_processor is not None:
            ctx.video_processor.update_config(
                mode=mode,
                landmark_weight=landmark_weight,
                clahe_enabled=clahe_enabled,
                show_mesh=show_mesh,
                frame_skip=frame_skip,
                window_size=window_size,
            )
    else:
        uploaded_video = st.file_uploader(
            "Upload a video file for stress detection",
            type=["mp4", "mov", "avi"],
            help="Annotated output will be available to download as .mp4",
        )
        if uploaded_video is not None:
            if st.button("▶ Analyze Video", type="primary"):
                process_uploaded_video(
                    uploaded_video,
                    predictor,
                    mode=mode,
                    landmark_weight=landmark_weight,
                    clahe_enabled=clahe_enabled,
                    show_mesh=show_mesh,
                    frame_skip=frame_skip,
                    window_size=window_size,
                )
        else:
            st.info("Upload an `.mp4`, `.mov`, or `.avi` file to run smoothed video analysis.")


def main() -> None:
    st.title("🧠 Hybrid Facial Stress Detection System")
    st.caption(
        "Real-time & image inference combining **MediaPipe 468-landmark geometry** "
        "and a **3-class facial expression CNN** (`Neutral` · `Non-Stress` · `Stress`)."
    )

    with st.sidebar:
        st.header("Inference Settings")
        mode_label = st.selectbox("Model Mode", list(MODE_MAP.keys()), index=0)
        mode = MODE_MAP[mode_label]

        if mode == "hybrid":
            landmark_weight = st.slider(
                "Landmark Weight (vs CNN)",
                min_value=0.0,
                max_value=1.0,
                value=float(DEFAULT_LANDMARK_WEIGHT),
                step=0.05,
                help="Balance between geometric Landmark RF and appearance CNN.",
            )
            cnn_weight = round(1.0 - landmark_weight, 2)
            st.caption(
                f"Active weights — **Landmark:** `{landmark_weight:.2f}` · **CNN:** `{cnn_weight:.2f}`"
            )
        else:
            landmark_weight = DEFAULT_LANDMARK_WEIGHT
            cnn_weight = DEFAULT_CNN_WEIGHT

        st.divider()
        st.header("Display & Enhancement")
        show_mesh = st.toggle("Show MediaPipe Face Mesh", value=True)
        clahe_enabled = st.toggle("Enable CLAHE (low-light boost)", value=True)

        st.divider()
        st.header("Real-Time Tuning")
        frame_skip = st.slider(
            "Frame Skip (Real-Time)",
            min_value=1,
            max_value=10,
            value=3,
            help="Higher = smoother FPS (runs full inference every Nth frame).",
        )
        window_size = st.slider(
            "Smoothing Window",
            min_value=1,
            max_value=10,
            value=5,
            help="Rolling average window over recent probability predictions.",
        )

        st.divider()
        with st.expander("Runtime Info", expanded=False):
            info = cached_runtime_info()
            st.markdown(f"- **Device:** `{info['device']}`")
            st.markdown(f"- **TensorFlow:** `{info['tensorflow_version']}`")
            st.markdown(f"- **Python:** `{info['python_version']}`")
            if info["model_sizes_mb"]:
                st.markdown("**Model Files:**")
                for fname, size_mb in info["model_sizes_mb"].items():
                    st.markdown(f"  - `{fname}`: `{size_mb:.2f} MB`")
            st.caption(info["device_note"])

        st.divider()
        st.caption("🔒 **Privacy Note:** Media is processed in memory / temp files and never stored.")

    try:
        predictor = get_predictor()
    except Exception as exc:
        st.error(f"Failed to load models: {exc}")
        st.stop()

    tab_image, tab_live = st.tabs(["Image (Upload / Capture)", "Real-Time Live / Video"])

    with tab_image:
        render_image_tab(
            predictor,
            mode=mode,
            landmark_weight=landmark_weight,
            cnn_weight=cnn_weight,
            clahe_enabled=clahe_enabled,
            show_mesh=show_mesh,
        )

    with tab_live:
        render_realtime_tab(
            predictor,
            mode=mode,
            landmark_weight=landmark_weight,
            clahe_enabled=clahe_enabled,
            show_mesh=show_mesh,
            frame_skip=frame_skip,
            window_size=window_size,
        )


if __name__ == "__main__":
    main()
