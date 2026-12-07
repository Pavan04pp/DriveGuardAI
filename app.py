import os
import tempfile
from pathlib import Path

import streamlit as st

from driveguard import process_video


st.set_page_config(
    page_title="DriveGuard AI",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    :root { --cyan: #50c8ff; --green: #55e5a2; --navy: #07111f; }
    .stApp { background: radial-gradient(circle at top right, #102a43 0, #07111f 48%, #040910 100%); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: rgba(5, 14, 25, 0.96); border-right: 1px solid #18364d; }
    .hero { padding: 1.2rem 1.4rem; border-radius: 18px; border: 1px solid #1d4d68; background: linear-gradient(135deg, rgba(20,49,73,.95), rgba(8,24,39,.96)); box-shadow: 0 14px 40px rgba(0,0,0,.28); }
    .eyebrow { color: #50c8ff; font-weight: 700; letter-spacing: .16em; font-size: .76rem; }
    .hero h1 { margin: .15rem 0 .35rem; font-size: 2.15rem; }
    .hero p { color: #bed0dc; margin: 0; }
    .metric-card { border: 1px solid #1b4662; background: rgba(12,31,48,.88); border-radius: 14px; padding: 1rem; min-height: 108px; }
    .metric-card span { color: #89a8bd; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }
    .metric-card strong { display:block; color: #ecf7ff; font-size: 1.55rem; margin-top:.35rem; }
    .status-ok { color: #55e5a2; } .status-warn { color: #ffc45c; }
    .footer { text-align:center; color:#7895a7; padding:1.5rem 0 .5rem; font-size:.82rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">AUTOMOTIVE COMPUTER VISION</div>
  <h1>DriveGuard <span style="color:#50c8ff">AI</span></h1>
  <p>Road lane perception and YOLOv8n vehicle detection in a single interactive dashboard.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Processing controls")
    uploaded_file = st.file_uploader("Upload road video", type=["mp4", "avi", "mov"])
    use_yolo = st.toggle("Vehicle detection", value=True)
    confidence = st.slider("YOLO confidence", 0.05, 0.95, 0.35, 0.05)
    max_width = st.select_slider("Output width", options=[640, 960, 1280], value=960)
    lane_thickness = st.select_slider("Lane line thickness", options=[2, 3, 4, 6], value=3)
    st.divider()
    st.caption("Lane detector: classical OpenCV Canny + Hough in the current build.")
    st.caption("Academic prototype — not certified safety equipment.")

left, right = st.columns([1.05, 0.95], gap="large")

if uploaded_file:
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    with tempfile.TemporaryDirectory(prefix="driveguard_") as temp_dir:
        input_path = os.path.join(temp_dir, "uploaded" + suffix)
        with open(input_path, "wb") as handle:
            handle.write(uploaded_file.getbuffer())

        with left:
            st.subheader("🎬 Input preview")
            st.video(uploaded_file.getvalue())

        if st.button("🚀 Analyze video", type="primary", use_container_width=True):
            output_dir = os.path.abspath("output")
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, "driveguard_web_output.mp4")

            progress = st.progress(0, text="Preparing the computer vision pipeline...")

            def update_progress(summary):
                return summary

            try:
                summary = process_video(
                    video_path=input_path,
                    use_yolo=use_yolo,
                    headless=True,
                    confidence=float(confidence),
                    max_width=int(max_width),
                    output_path=output_path,
                    lane_thickness=int(lane_thickness),
                )
                progress.progress(100, text="Processing complete")

                if summary:
                    vehicle_counts = summary["vehicle_class_counts"]
                    lane_ratio = (summary["lane_detected_frames"] / summary["processed_frames"] * 100
                                  if summary["processed_frames"] else 0)

                    with right:
                        st.subheader("📊 Detection summary")
                        m1, m2 = st.columns(2)
                        m1.markdown(f'<div class="metric-card"><span>Vehicles detected</span><strong>{summary["total_vehicle_detections"]}</strong></div>', unsafe_allow_html=True)
                        m2.markdown(f'<div class="metric-card"><span>Frames processed</span><strong>{summary["processed_frames"]}</strong></div>', unsafe_allow_html=True)
                        m3, m4 = st.columns(2)
                        m3.markdown(f'<div class="metric-card"><span>Lane confidence coverage</span><strong>{lane_ratio:.1f}%</strong></div>', unsafe_allow_html=True)
                        m4.markdown(f'<div class="metric-card"><span>Processing FPS</span><strong>{summary["processing_fps"]:.1f}</strong></div>', unsafe_allow_html=True)

                        st.markdown("### 🚗 Vehicle classes")
                        if vehicle_counts:
                            st.bar_chart(vehicle_counts)
                        else:
                            st.info("No vehicle detections were recorded.")

                        st.markdown("### ✅ Processed output")
                        if os.path.exists(output_path):
                            with open(output_path, "rb") as video:
                                st.video(video.read())
                            with open(output_path, "rb") as video:
                                st.download_button(
                                    "⬇️ Download processed video",
                                    data=video,
                                    file_name="driveguard_output.mp4",
                                    mime="video/mp4",
                                    use_container_width=True,
                                )
                        else:
                            st.error("The processed video could not be created.")

                    st.success("The analysis finished and the downloadable output is ready.")
            except Exception as exc:
                progress.empty()
                st.error(f"Processing failed: {exc}")
else:
    with left:
        st.subheader("📹 Input video")
        st.info("Upload an MP4, AVI, or MOV file from the sidebar to begin.")
    with right:
        st.subheader("How it works")
        st.markdown("1. Upload a front-facing road video\n2. Choose YOLO and confidence settings\n3. Run headless video processing\n4. Preview and download the annotated result")

st.markdown("<div class='footer'>DRIVEGUARD AI • Computer Vision ADAS Demonstration</div>", unsafe_allow_html=True)
