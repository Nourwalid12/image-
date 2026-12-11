"""
dashboard_app.py - live Streamlit dashboard for the tracker.

Run it with:   streamlit run dashboard_app.py
Shows the camera feed with boxes + IDs (one color per ID) and, updated every frame:
  elapsed time / frame number, processing FPS, objects in view, unique objects seen,
  frame coverage (%), ID switches (running).
Two sources:
  * Webcam           -> live; ID switches = PROXY (a "new" ID appearing where an old one just died)
  * Video file       -> replay; if a ground-truth file exists, ID switches are EXACT (scored vs GT)
"""
import json
import time
from pathlib import Path

import cv2
import streamlit as st

from evaluate_tracking import OnlineScorer
from tracker import Config, Tracker, draw_tracks, open_camera

st.set_page_config(page_title="Track Challenge", layout="wide")
st.title("Track Challenge: live multi-object tracker")

# ------------------------------- sidebar --------------------------------
with st.sidebar:
    st.header("Source")
    source = st.radio("Input", ["Webcam", "Video file (replay)"])
    cam_index = st.number_input("Webcam index", 0, 5, 0) if source == "Webcam" else 0
    video_path = st.text_input("Video path", "clips/scenario_01_warmup.mp4") \
        if source != "Webcam" else ""
    gt_guess = str(Path(video_path).with_suffix(".gt.json")) if video_path else ""
    gt_path = st.text_input("Ground-truth file (optional)", gt_guess) if source != "Webcam" else ""
    st.header("Pipeline options")
    color_space = st.selectbox("Color space", ["hsv", "rgb", "lab"])
    metric = st.selectbox("Histogram distance", ["bhattacharyya", "correlation", "intersection"])
    assoc = st.selectbox("Association", ["hungarian", "greedy"])
    predict = st.checkbox("Constant-velocity prediction", True)
    white_filter = st.checkbox("White-object filter (detect a white mug, not the arm)", False)
    c1, c2 = st.columns(2)
    start = c1.button("Start", type="primary")
    stop = c2.button("Stop")

feed_col, info_col = st.columns([3, 1])
feed = feed_col.empty()
readout = info_col.empty()


def show_readout(t, frame_no, fps, in_view, unique, coverage, switches, exact):
    label = "ID switches (exact, vs ground truth)" if exact else "ID switches (live proxy)"
    readout.markdown(
        f"#### Live readout\n"
        f"- **Frame** {frame_no:05d} · **t** = {t:.1f} s\n"
        f"- **FPS:** {fps:.1f}\n"
        f"- **Objects in view:** {in_view}\n"
        f"- **Unique seen:** {unique}\n"
        f"- **Frame coverage:** {coverage:.0f}%\n"
        f"- **{label}:** {switches}")


if "running" not in st.session_state:
    st.session_state.running = False
if start:
    st.session_state.running = True
if stop:
    st.session_state.running = False

if not st.session_state.running:
    show_readout(0, 0, 0, 0, 0, 0, 0, False)
    st.info("Pick a source in the sidebar and press **Start**.")
    st.stop()

# ------------------------------ the live loop ------------------------------
cfg = Config(color_space=color_space, metric=metric, assoc=assoc, use_prediction=predict,
             color_filter="white" if white_filter else "none")
tracker = Tracker(cfg)
is_cam = source == "Webcam"
cap = open_camera(int(cam_index)) if is_cam else cv2.VideoCapture(video_path)
if not cap.isOpened():
    st.error("Could not open the source. Check the webcam index / video path.")
    st.session_state.running = False
    st.stop()

src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
gt, scorer = {}, None
if not is_cam and gt_path and Path(gt_path).exists():      # exact scoring in replay mode
    gt = {int(k): v for k, v in json.loads(Path(gt_path).read_text())["frames"].items()}
    scorer = OnlineScorer()

t0 = last = time.perf_counter()
fps, n = 0.0, 0
try:
    while st.session_state.running:
        ok, frame = cap.read()
        if not ok:
            break
        outputs = tracker.update(frame)                     # the whole pipeline
        if scorer is not None and n in gt:
            scorer.update(gt[n], outputs)
        switches = scorer.id_switches if scorer else tracker.suspected_switches

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if n else 1 / max(now - last, 1e-6)
        last = now
        t = (now - t0) if is_cam else n / src_fps
        n += 1

        feed.image(draw_tracks(frame, outputs), channels="BGR")
        show_readout(t, n, fps, len(outputs), tracker.unique_seen,
                     100.0 * tracker.frames_with_detection / n, switches, scorer is not None)
finally:
    cap.release()

if scorer is not None:
    s = scorer.summary()
    st.success(f"Replay finished. Detection coverage {s['detection_coverage']:.2f}, "
               f"ID consistency {s['id_consistency']:.2f}, completeness {s['track_completeness']:.2f}, "
               f"Tracking Score {s['tracking_score']:.2f}")
elif not is_cam:
    st.success("Replay finished.")
st.session_state.running = False
