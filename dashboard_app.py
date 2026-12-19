"""
dashboard_app.py - live Streamlit dashboard for the tracker.

Run it with:   streamlit run dashboard_app.py
Shows the camera feed with boxes + IDs (one color per ID), the detector mask, and, every frame:
  elapsed time / frame number, processing FPS, objects in view, unique objects seen,
  frame coverage (%), ID switches (running), detections in this frame.
Two sources:
  * Webcam           -> live; ID switches = PROXY (a "new" ID appearing where an old one just died)
  * Video file       -> replay; if a ground-truth file exists, ID switches are EXACT (scored vs GT)

Settings live in a form: change them, then press "Apply / Start". Nothing restarts while you drag
a slider, and the webcam is opened ONCE and reused (re-opening it on every rerun crashed the server).

To CHECK detection quality with real numbers:
  1. python record_clip.py --out clips/my_test.mp4 --seconds 20     (your own clip, 2 objects)
  2. python annotate_gt.py --video clips/my_test.mp4                (draw the true boxes, every 10th frame)
  3. here: "Video file (replay)", path clips/my_test.mp4 -> exact coverage / ID switches / score
"""
import json
import threading
import time
from pathlib import Path

import cv2
import streamlit as st

from evaluate_tracking import OnlineScorer
from tracker import (LONG_OCCLUSION, REENTRY_REID, Config, Tracker, config_for, draw_tracks,
                     open_camera, webcam_config)

st.set_page_config(page_title="Track Challenge", layout="wide")
st.title("Track Challenge: live multi-object tracker")


@st.cache_resource
def get_camera(index):
    """Open the webcam once per index and keep it for the whole server life (plus a lock, so two
    reruns never read from it at the same time)."""
    return open_camera(index), threading.Lock()


# Object-only settings, fixed (they used to be sidebar sliders; these are the same default values).
# To get the sliders back: use dashboard_app_before_remove_object_section.py
NO_SKIN = True        # remove hand / arm by skin color
TIP_TRIM = False      # old arm trim (keep only the tip)
TIP_RADIUS = 0.35     # old arm trim: size of the kept piece
MAIN_ONLY = False     # show only ONE object
ABSORB = 20           # glue pieces closer than this (px) into one box
WARMUP = 45           # warm-up frames (learn the wall, no IDs)
CONFIRM = 6           # frames before a blob gets an ID
MIN_AREA = 3000       # ignore blobs smaller than this (pixels)

# ------------------------------- sidebar --------------------------------
with st.sidebar:
    with st.form("settings"):
        st.header("Source")
        source = st.radio("Input", ["Webcam", "Video file (replay)"])
        cam_index = st.number_input("Webcam index", 0, 5, 0)
        video_path = st.text_input("Video path (replay)", "clips/scenario_01_warmup.mp4")
        gt_path = st.text_input("Ground-truth file (replay, empty = <video>.gt.json)", "")
        scored_cfg = st.checkbox("Scenario clips: use the scored settings (ignore the options below)", True)
        st.header("Pipeline options")
        color_space = st.selectbox("Color space", ["hsv", "rgb", "lab"])
        metric = st.selectbox("Histogram distance", ["bhattacharyya", "correlation", "intersection"])
        assoc = st.selectbox("Association", ["hungarian", "greedy"])
        predict = st.checkbox("Constant-velocity prediction", True)
        long_occ = st.checkbox("Long occlusions (keep IDs while hidden up to ~6 s)", False,
                               help="Bonus: prediction runs for the whole gap, edge velocity, growing gate.")
        reid = st.checkbox("Re-identification (old ID back when an object re-enters the picture)", False,
                           help="Bonus: an object that walked out of the picture and comes back gets its old "
                                "ID (color + size fingerprint). A new object still gets a new ID.")
        white_filter = st.checkbox("White-object filter (white mug only)", False,
                                   help="A dark or colored object disappears with this on.")
        show_mask = st.checkbox("Show detector mask (black/white)", True)
        start = st.form_submit_button("Apply / Start", type="primary")
    stop = st.button("Stop")

feed_col, info_col = st.columns([3, 1])
if show_mask:
    cam_col, mask_col = feed_col.columns(2)
    feed, mask_view = cam_col.empty(), mask_col.empty()
else:
    feed, mask_view = feed_col.empty(), None
readout = info_col.empty()


def show_readout(t, frame_no, fps, in_view, unique, coverage, switches, exact, n_det=0, reids=None):
    label = "ID switches (exact, vs ground truth)" if exact else "ID switches (live proxy)"
    extra = f"\n- **Old IDs given back (re-entry):** {reids}" if reids is not None else ""
    readout.markdown(
        f"#### Live readout\n"
        f"- **Frame** {frame_no:05d} · **t** = {t:.1f} s\n"
        f"- **FPS:** {fps:.1f}\n"
        f"- **Objects in view:** {in_view}\n"
        f"- **Blobs found this frame:** {n_det}\n"
        f"- **Unique seen:** {unique}\n"
        f"- **Frame coverage:** {coverage:.0f}%\n"
        f"- **{label}:** {switches}" + extra)


if "running" not in st.session_state:
    st.session_state.running = False
if start:
    st.session_state.running = True
if stop:
    st.session_state.running = False

if not st.session_state.running:
    show_readout(0, 0, 0, 0, 0, 0, 0, False)
    st.info("Pick a source in the sidebar and press **Apply / Start**.")
    st.stop()

# ------------------------------ the live loop ------------------------------
opts = dict(color_space=color_space, metric=metric, assoc=assoc, use_prediction=predict,
            min_area=MIN_AREA, warmup_frames=WARMUP, confirm_hits=CONFIRM, absorb_gap=ABSORB)
if NO_SKIN or TIP_TRIM:        # object-only mode (live webcam preset)
    cfg = webcam_config(**opts)
    cfg = cfg.but(color_filter="noskin" if NO_SKIN else "none", trim_arms=TIP_TRIM,
                  arm_mode="tip", arm_tip_radius=TIP_RADIUS)
else:
    cfg = Config(**opts)
if white_filter:
    cfg = cfg.but(color_filter="white")
is_cam = source == "Webcam"
stem = Path(video_path).name
if not is_cam and scored_cfg and stem.startswith("scenario_0") and stem[10:11].isdigit():
    cfg = config_for(int(stem[10]))      # exactly what the 6-scenario evaluation uses
elif not is_cam and scored_cfg and stem.startswith("reentry_"):
    cfg = Config()                       # re-ID bonus clips: the same settings as run_reentry_test.py
if long_occ:
    cfg = cfg.but(**LONG_OCCLUSION)
if reid:
    cfg = cfg.but(**REENTRY_REID)
tracker = Tracker(cfg)

is_cam = source == "Webcam"
if is_cam:
    cap, lock = get_camera(int(cam_index))
    if not cap.isOpened():                 # a broken handle: drop it so the next try re-opens
        get_camera.clear()
else:
    cap, lock = cv2.VideoCapture(video_path), threading.Lock()
if not cap.isOpened():
    st.error("Could not open the source. Check the webcam index / video path "
             "(and close other apps that use the camera).")
    st.session_state.running = False
    st.stop()

src_fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if not is_cam else 30.0
gt, scorer = {}, None
gt_file = gt_path or (str(Path(video_path).with_suffix(".gt.json")) if video_path else "")
if not is_cam and gt_file and Path(gt_file).exists():      # exact scoring in replay mode
    gt = {int(k): v for k, v in json.loads(Path(gt_file).read_text())["frames"].items()}
    scorer = OnlineScorer()

t0 = last = time.perf_counter()
fps, n = 0.0, 0
try:
    while st.session_state.running:
        with lock:
            ok, frame = cap.read()
        if not ok:
            break
        outputs = tracker.update(frame)                     # the whole pipeline
        if MAIN_ONLY and len(outputs) > 1:                  # keep the object followed the longest
            age = {t.id: t.real_hits for t in tracker.tracks if t.confirmed}
            outputs = [max(outputs, key=lambda o: age.get(o["id"], 0))]
        if scorer is not None and n in gt:
            scorer.update(gt[n], outputs)
        switches = scorer.id_switches if scorer else tracker.suspected_switches

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if n else 1 / max(now - last, 1e-6)
        last = now
        t = (now - t0) if is_cam else n / src_fps
        n += 1

        feed.image(draw_tracks(frame, outputs), channels="BGR",
                   caption="tracked" if mask_view else None)
        if mask_view is not None and tracker.last_mask is not None:
            m = cv2.cvtColor(tracker.last_mask, cv2.COLOR_GRAY2BGR)
            for d in tracker.last_detections:               # yellow = each blob the detector found
                x, y, w, h = d["bbox"]
                cv2.rectangle(m, (x, y), (x + w, y + h), (0, 255, 255), 2)
            mask_view.image(m, channels="BGR", caption="detector mask (white = moving, hand removed)")
        show_readout(t, n, fps, len(outputs), tracker.unique_seen,
                     100.0 * tracker.frames_with_detection / n, switches, scorer is not None,
                     len(tracker.last_detections), tracker.reentry_reids if reid else None)
finally:
    if not is_cam:
        cap.release()                    # the webcam stays open (cached) for the next run

if scorer is not None:
    s = scorer.summary()
    st.success(f"Replay finished. Detection coverage {s['detection_coverage']:.2f}, "
               f"ID consistency {s['id_consistency']:.2f}, completeness {s['track_completeness']:.2f}, "
               f"Tracking Score {s['tracking_score']:.2f}")
elif not is_cam:
    st.success("Replay finished.")
st.session_state.running = False
