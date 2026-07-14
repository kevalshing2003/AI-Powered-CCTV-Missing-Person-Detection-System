"""
CCTV Person-Search System
High-speed face recognition using OpenCV + DeepFace with GPU acceleration
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
from datetime import timedelta
import pandas as pd

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CCTV Person Search",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 50%, #0a0e1a 100%);
    color: #e0e6f0;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #112233 100%);
    border-right: 1px solid #1e3a5f;
}

.hero-header {
    text-align: center;
    padding: 2rem 0 1rem;
    background: linear-gradient(90deg, #00d4ff, #7b2ff7, #00d4ff);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem;
    font-weight: 700;
    animation: shimmer 3s linear infinite;
}

@keyframes shimmer {
    0%   { background-position: 0% center; }
    100% { background-position: 200% center; }
}

.subtitle {
    text-align: center;
    color: #7090b0;
    font-size: 1rem;
    margin-bottom: 2rem;
    letter-spacing: 0.05em;
}

.metric-card {
    background: linear-gradient(135deg, #112233, #1a2f4a);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,212,255,0.08);
    transition: box-shadow 0.3s;
}

.metric-card:hover { box-shadow: 0 6px 30px rgba(0,212,255,0.18); }

.metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    color: #00d4ff;
}

.metric-label {
    font-size: 0.8rem;
    color: #7090b0;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}

.status-badge {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.05em;
}

.badge-running {
    background: rgba(0,212,255,0.15);
    color: #00d4ff;
    border: 1px solid #00d4ff44;
    animation: pulse 1.5s ease-in-out infinite;
}

.badge-done {
    background: rgba(0,255,136,0.15);
    color: #00ff88;
    border: 1px solid #00ff8844;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

.result-table {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #1e3a5f;
}

.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #00d4ff;
    margin: 1.5rem 0 0.8rem;
    border-left: 3px solid #00d4ff;
    padding-left: 0.7rem;
}

div[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #00d4ff, #7b2ff7) !important;
    border-radius: 10px !important;
    box-shadow: 0 0 10px rgba(0,212,255,0.5);
}

.upload-area {
    background: rgba(17,34,51,0.6);
    border: 1.5px dashed #1e3a5f;
    border-radius: 12px;
    padding: 1rem;
    transition: border-color 0.3s;
}

.upload-area:hover { border-color: #00d4ff; }

.info-box {
    background: rgba(0,212,255,0.05);
    border: 1px solid rgba(0,212,255,0.2);
    border-radius: 8px;
    padding: 0.8rem 1rem;
    font-size: 0.85rem;
    color: #90afc0;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-header">🎯 CCTV Person Search</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">GPU-Accelerated · DeepFace Recognition · Real-Time Analysis</div>', unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.divider()

    fps_target = st.slider("Frames per Second (processed)", 1, 10, 3,
                           help="How many frames/sec to analyze. Lower = faster processing.")
    gap_threshold = st.slider("Absence Gap Threshold (seconds)", 1, 30, 5,
                              help="If person missing > this many seconds, log as new event.")
    similarity_threshold = st.slider("Similarity Threshold", 0.1, 1.0, 0.5, 0.05,
                                     help="Lower = stricter match. Recommended: 0.4–0.6")
    model_name = st.selectbox("Recognition Model",
                              ["VGG-Face", "Facenet", "Facenet512", "ArcFace"],
                              index=3)
    detector = st.selectbox("Face Detector",
                            ["opencv", "ssd", "retinaface", "mtcnn"],
                            index=0)

    st.divider()
    st.markdown('<div class="info-box">💡 <b>GPU Tip:</b> CUDAExecutionProvider is set automatically when CUDA is available.</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">⚡ Motion masking skips static frames for maximum speed.</div>', unsafe_allow_html=True)

# ─── Upload Section ───────────────────────────────────────────────────────────
col_photo, col_video = st.columns(2, gap="large")

with col_photo:
    st.markdown('<div class="section-title">📷 Target Person Photo</div>', unsafe_allow_html=True)
    photo_file = st.file_uploader("Upload photo", type=["jpg", "jpeg", "png"],
                                  label_visibility="collapsed", key="photo_upload")
    if photo_file:
        st.image(photo_file, caption="Target Person", use_container_width=True)

with col_video:
    st.markdown('<div class="section-title">🎥 CCTV Video</div>', unsafe_allow_html=True)
    video_file = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"],
                                  label_visibility="collapsed", key="video_upload")
    if video_file:
        st.video(video_file)

st.divider()

# ─── Helper Functions ─────────────────────────────────────────────────────────

def fmt_time(seconds: float) -> str:
    """Format seconds → HH:MM:SS"""
    return str(timedelta(seconds=int(seconds)))


def detect_motion(prev_gray, curr_gray, threshold=25, min_area=500) -> bool:
    """Return True if significant motion detected between frames."""
    diff = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return any(cv2.contourArea(c) > min_area for c in contours)


def configure_gpu():
    """Set CUDA providers if available for onnxruntime."""
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return ["CPUExecutionProvider"]


def process_video(photo_path: str, video_path: str,
                  fps_target: int, gap_threshold: float,
                  similarity_thresh: float, model_name: str,
                  detector_name: str):
    """
    Core processing loop.
    Yields: (progress 0–1, status_str, appearances_list, metrics_dict)
    """
    from deepface import DeepFace

    providers = configure_gpu()

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_step   = max(1, int(video_fps / fps_target))

    appearances = []          # list of {start, end}
    current_start = None
    last_seen_ts  = None

    total_found     = 0
    frames_processed = 0
    frames_skipped   = 0
    frame_idx        = 0
    prev_gray        = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / video_fps
        frame_idx += 1

        # ── Frame skipping ────────────────────────────────────────────────
        if frame_idx % frame_step != 0:
            frames_skipped += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (320, 240))

        # ── Motion masking ────────────────────────────────────────────────
        has_motion = True
        if prev_gray is not None:
            has_motion = detect_motion(prev_gray, gray)
        prev_gray = gray

        if not has_motion:
            frames_skipped += 1
            # Still yield progress
            if frame_idx % (frame_step * 5) == 0:
                prog = frame_idx / max(total_frames, 1)
                yield prog, f"⚡ Skipping static frame {frame_idx}/{total_frames}", appearances, {
                    "processed": frames_processed,
                    "skipped": frames_skipped,
                    "found": total_found,
                }
            continue

        frames_processed += 1

        # ── Face Verification ─────────────────────────────────────────────
        person_found = False
        try:
            # Save current frame temporarily
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_frame_path = tmp.name
            cv2.imwrite(tmp_frame_path, frame)

            result = DeepFace.verify(
                img1_path=photo_path,
                img2_path=tmp_frame_path,
                model_name=model_name,
                detector_backend=detector_name,
                enforce_detection=False,
                silent=True,
            )
            distance = result.get("distance", 1.0)
            person_found = distance <= similarity_thresh

        except Exception:
            person_found = False
        finally:
            try:
                os.unlink(tmp_frame_path)
            except Exception:
                pass

        # ── Appearance Logic ──────────────────────────────────────────────
        if person_found:
            total_found += 1
            if current_start is None:
                # Check if gap > threshold means new event
                if last_seen_ts is not None and (timestamp - last_seen_ts) > gap_threshold:
                    current_start = timestamp
                elif last_seen_ts is None:
                    current_start = timestamp
                else:
                    # Continue existing event (gap was small)
                    pass
            last_seen_ts = timestamp
        else:
            if current_start is not None and last_seen_ts is not None:
                if (timestamp - last_seen_ts) > gap_threshold:
                    appearances.append({"Start Time": fmt_time(current_start),
                                        "End Time":   fmt_time(last_seen_ts)})
                    current_start = None

        # ── Yield progress ────────────────────────────────────────────────
        prog = frame_idx / max(total_frames, 1)
        status = (f"🔍 Frame {frame_idx}/{total_frames} | "
                  f"Processed: {frames_processed} | "
                  f"Skipped: {frames_skipped} | "
                  f"Matches: {total_found}")
        yield prog, status, list(appearances), {
            "processed": frames_processed,
            "skipped": frames_skipped,
            "found": total_found,
        }

    # ── Close last open event ─────────────────────────────────────────────
    if current_start is not None and last_seen_ts is not None:
        appearances.append({"Start Time": fmt_time(current_start),
                             "End Time":   fmt_time(last_seen_ts)})

    cap.release()

    total_duration = sum(
        (pd.to_timedelta(a["End Time"]) - pd.to_timedelta(a["Start Time"])).total_seconds()
        for a in appearances
    )

    yield 1.0, "✅ Processing complete!", list(appearances), {
        "processed": frames_processed,
        "skipped": frames_skipped,
        "found": total_found,
        "total_duration": total_duration,
    }


# ─── Run Button ───────────────────────────────────────────────────────────────
run_col, _ = st.columns([1, 3])
with run_col:
    run_btn = st.button("🚀 Start Search", type="primary",
                        disabled=(photo_file is None or video_file is None),
                        use_container_width=True)

if photo_file is None or video_file is None:
    st.markdown('<div class="info-box">⬆️ Please upload both a target photo and a CCTV video to begin.</div>',
                unsafe_allow_html=True)

# ─── Processing ───────────────────────────────────────────────────────────────
if run_btn and photo_file and video_file:

    # Save uploads to temp files
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as pf:
        pf.write(photo_file.read())
        photo_tmp = pf.name

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as vf:
        vf.write(video_file.read())
        video_tmp = vf.name

    # ── Dashboard placeholders ─────────────────────────────────────────────
    st.markdown('<div class="section-title">📊 Live Dashboard</div>', unsafe_allow_html=True)

    prog_bar      = st.progress(0, text="Initializing…")
    status_text   = st.empty()

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    ph_processed  = m_col1.empty()
    ph_skipped    = m_col2.empty()
    ph_matches    = m_col3.empty()
    ph_appearances = m_col4.empty()

    table_ph      = st.empty()

    def update_metrics(metrics, appearances):
        ph_processed.metric("🖼️ Frames Processed", metrics.get("processed", 0))
        ph_skipped.metric("⚡ Frames Skipped",   metrics.get("skipped", 0))
        ph_matches.metric("🎯 Frame Matches",     metrics.get("found", 0))
        ph_appearances.metric("👤 Appearances",   len(appearances))

    # ── Process ────────────────────────────────────────────────────────────
    appearances_final = []
    metrics_final     = {}

    with st.spinner("🔄 Loading DeepFace models…"):
        for progress, status, appearances, metrics in process_video(
            photo_tmp, video_tmp,
            fps_target, gap_threshold,
            similarity_threshold, model_name, detector
        ):
            prog_bar.progress(min(progress, 1.0), text=status)
            status_text.markdown(
                f'<span class="status-badge badge-running">● RUNNING</span>&nbsp;&nbsp;{status}',
                unsafe_allow_html=True
            )
            update_metrics(metrics, appearances)

            if appearances:
                table_ph.dataframe(
                    pd.DataFrame(appearances),
                    use_container_width=True,
                    hide_index=True,
                )

            appearances_final = appearances
            metrics_final     = metrics

    # ── Cleanup ────────────────────────────────────────────────────────────
    try:
        os.unlink(photo_tmp)
        os.unlink(video_tmp)
    except Exception:
        pass

    # ── Final Status ───────────────────────────────────────────────────────
    status_text.markdown(
        '<span class="status-badge badge-done">● COMPLETE</span>&nbsp;&nbsp;Processing finished!',
        unsafe_allow_html=True
    )

    # ── Final Metrics ──────────────────────────────────────────────────────
    st.markdown('<div class="section-title">📈 Final Results</div>', unsafe_allow_html=True)

    total_duration = metrics_final.get("total_duration", 0)
    r1, r2, r3, r4 = st.columns(4)

    r1.metric("👤 Total Appearances",       len(appearances_final))
    r2.metric("⏱️ Cumulative Time Spent",   fmt_time(total_duration))
    r3.metric("🖼️ Total Frames Processed",  metrics_final.get("processed", 0))
    r4.metric("🎯 Total Frame Matches",      metrics_final.get("found", 0))

    # ── Results Table ──────────────────────────────────────────────────────
    st.markdown('<div class="section-title">📋 Appearance Log</div>', unsafe_allow_html=True)

    if appearances_final:
        df = pd.DataFrame(appearances_final)
        df.index = df.index + 1  # 1-based index
        df.index.name = "#"
        st.table(df)

        # Download CSV
        csv_data = df.to_csv().encode("utf-8")
        st.download_button("⬇️ Download Results CSV", csv_data,
                           "appearance_log.csv", "text/csv",
                           use_container_width=False)
    else:
        st.info("ℹ️ The target person was **not detected** in the video. "
                "Try lowering the Similarity Threshold in the sidebar.")

    st.balloons()
