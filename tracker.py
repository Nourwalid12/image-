"""
tracker.py - the whole tracking pipeline (classical CV only, no deep learning).

Stages (same names as the assignment):
  1. DETECT        background subtraction -> moving blobs
  2. REPRESENT     color histogram of each blob
  3. ASSOCIATE     match blobs to existing tracks (histogram + centroid distance)
  4. MANAGE TRACKS confirm new IDs, retire lost ones
  5. REFINE        constant-velocity prediction to survive short occlusions

Every design choice is a field of `Config`, so the ablation study can switch
choices on/off without touching the code.

Quick test with a webcam window:   python tracker.py --cam 0
Quick test on a clip:              python tracker.py --video clips/scenario_01_warmup.mp4
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# --------------------------------------------------------------------------
# Scenario names / file locations (shared by all the scripts)
# --------------------------------------------------------------------------
SCENARIOS = {1: "warmup", 2: "lookalikes", 3: "crossing", 4: "lighting",
             5: "revolving", 6: "quickhands"}
CLIP_DIR = Path("clips")


def clip_paths(n, clip_dir=CLIP_DIR):
    """Return (video_path, ground_truth_path) for scenario number n."""
    stem = f"scenario_{n:02d}_{SCENARIOS[n]}"
    return Path(clip_dir) / f"{stem}.mp4", Path(clip_dir) / f"{stem}.gt.json"


def open_camera(index=0):
    """Open a webcam. On Windows, DirectShow starts faster and is more reliable."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" \
        else cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


# --------------------------------------------------------------------------
# Configuration: every tunable choice lives here (used by the ablation study)
# --------------------------------------------------------------------------
@dataclass
class Config:
    # ---- detect ----
    bg_method: str = "running_avg"    # "running_avg" | "framediff"
    smooth_order: str = "before"      # blur "before" / "after" subtraction / "none"
    blur_ksize: int = 5
    diff_thresh: int = 25             # pixel difference that counts as "moving"
    bg_alpha: float = 0.02            # background learning rate where nothing moves
    bg_alpha_fg: float = 0.003        # much slower learning under moving blobs (no trails)
    min_area: int = 3000              # ignore blobs smaller than this (pixels)
    max_area_frac: float = 0.6        # ignore blobs bigger than this share of the frame
    compensate_lighting: bool = True  # cancel global brightness changes (camera auto-exposure, lamps)
    lighting_mode: str = "gain"       # "gain" = divide by the brightness ratio, "shift" = subtract
    light_jump: float = 0.15          # LAMP SWITCH = mean brightness changes >15% from one frame to the next
    light_event_frames: int = 30      # ...then re-learn the background fast for this many frames (0 = off)
    light_event_alpha: float = 0.2    # ...at this learning rate, everywhere (even under moving blobs)
    absorb_gap: int = 20              # PIECES: an unmatched blob this close to a tracked blob is joined to it
    absorb_max_frac: float = 0.3      # ...unless the joined box would cover >30% of the picture
    reid_after_light: bool = True     # after a lamp switch, give a book back its OLD ID (by hue)
    reid_min_hits: int = 50           # ...only for tracks that were followed this long before
    reid_max_dist: float = 0.65       # ...and only if the hue histograms are this similar (0..1)
    reid_window: int = 90             # ...for this many frames after the light has settled
    reid_pos_frac: float = 0.0        # LIVE WEBCAM: also give the old ID back by POSITION: a new track that
                                      # starts within this share of the frame width of where an old one was
                                      # last seen (0 = off). In the dark the hue is too noisy to trust, but
                                      # a held object barely moves while the light switches.
    light_settle: int = 0             # LIVE WEBCAM: give NO new ID until this many frames after a lamp switch
                                      # ended (the background is still settling: objects come back in pieces)
    reid_keep_pool: bool = False      # LIVE WEBCAM: a second switch (light back ON) ADDS to the remembered
                                      # objects instead of replacing them, so the IDs from before the light
                                      # went OFF can still come back
    remove_ghosts: bool = True        # heal "ghosts": holes left in the background by an object that moved away
    ghost_ratio: float = 1.5          # ghost if the blob outline is this many times sharper in the background
    color_filter: str = "none"        # "white" = keep only white pixels inside moving blobs
                                      # "noskin" = drop SKIN-colored pixels (hand + arm), keep the
                                      #            held object, whatever its size or color
                                      # (finds a white mug, not the arm holding it); "none" = plain motion
    white_s_max: int = 45             # "white" = saturation at most this (0-255) ...
    white_v_min: int = 140            # ... and brightness at least this (0-255)
    skin_cr: tuple = (135, 175)       # "noskin": skin = Cr in this range (YCrCb) ...
    skin_cb: tuple = (80, 127)        # ... and Cb in this range
    freeze_bg_in_tracks: bool = False # never learn the background inside a tracked object's box (an
                                      # object HELD STILL would otherwise fade into the wall)
    noskin_close: int = 9             # "noskin": close gaps this wide (px) so one object = one blob
    fill_holes: bool = False          # fill the holes inside each blob (object colors close to the wall)
    trim_arms: bool = False           # ARM TRIM: a long blob that comes in from the side of the picture is
                                      # an arm; keep only its far end (the hand + what it holds)
    arm_aspect: float = 1.0           # ...only blobs at least this many times wider than tall
    arm_min_wfrac: float = 0.5        # ...and at least this share of the picture width
    arm_tip_frac: float = 1.0         # ...keep a piece this long (times the blob height) from the tip
    arm_mode: str = "side"            # "side" = arm comes straight in from the left/right edge
                                      # "tip" = arm comes in from ANY edge, at any angle: keep the
                                      #         part of the blob farthest from where it enters
    arm_tip_radius: float = 0.3       # "tip": keep mask pixels this close to the tip (share of picture height)
    arm_pad: float = 0.15             # ...and grow that piece by this share on every side (blurred object)
    warmup_frames: int = 0            # WEBCAM WARM-UP: for this many first frames only learn the background
                                      # (camera auto-exposure / focus settle), no detections, no IDs
    warmup_alpha: float = 0.3         # ...at this (fast) learning rate
    # ---- represent ----
    color_space: str = "hsv"          # "hsv" | "rgb" | "lab"
    hist_bins: int = 16
    hist_update: float = 0.3          # how fast a track's histogram adapts
    # ---- associate ----
    metric: str = "bhattacharyya"     # "bhattacharyya" | "correlation" | "intersection"
    assoc: str = "hungarian"          # "hungarian" | "greedy"
    use_hist: bool = True             # False = centroid-only matching
    w_hist: float = 0.3               # weight of histogram distance in the cost
    gate_frac: float = 0.25           # max jump between frames (fraction of frame width)
    gate_order: str = "before"        # centroid gating "before" / "after" histogram compare
    max_cost: float = 0.6             # reject matches costlier than this
    # ---- manage tracks ----
    confirm_hits: int = 3             # matches in a row before a track gets an ID
    max_missed: int = 30              # frames a track may go unmatched before it dies
    use_retirement: bool = True       # False = tracks never die (ablation)
    # ---- refine ----
    use_prediction: bool = True       # constant-velocity position prediction
    pred_horizon: int = 10            # predict at most this many frames ahead (then the guess stops moving)
    gate_grow: float = 0.0            # LONG OCCLUSION: the jump gate grows by this share of the frame
                                      # width for every frame the track is unseen (uncertainty grows)
    vel_guard: bool = False           # LONG OCCLUSION: learn the velocity from the box EDGE that moved most,
                                      # not the centre (half behind an occluder the visible centre moves at
                                      # half speed, so the prediction would fall short)
    exit_kill: bool = False           # retire a lost track as soon as its prediction leaves the picture
    split_merged: bool = True         # when 2 tracks merge into 1 blob, keep both tracks alive
    merge_min_hits: int = 15          # ...but only tracks seen for real at least this many frames
    merge_max_frames: int = 400        # ...and for at most this many frames in a row (then let it die)
    merge_contained: bool = False     # OBJECT IN FRONT OF ANOTHER (live webcam): a small object passing in front
                                      # of a bigger one lies inside the big one's box, so the merged blob is no
                                      # bigger than the big object alone and the old size test never splits it.
                                      # With this on: split when both tracks were seen apart in the previous
                                      # frame, give the real blob to the big object, and keep the hidden one's
                                      # guess inside the blob (no drifting away); it leaves the merge as soon as
                                      # another blob is closer to its guess (it came out from behind).
    # ---- re-identification after leaving the picture (BONUS, all OFF by default) ----
    reid_exit: bool = False           # RE-ENTRY RE-ID: an object that LEFT THE PICTURE and comes back later
                                      # gets its OLD ID back instead of a new one
    reid_exit_cue: str = "appearance" # "appearance" = color histogram (+ size) decides which old ID;
                                      # "position" = the old ID that left closest to where the new one
                                      #              enters (naive baseline, for the ablation only)
    reid_exit_memory: int = 900       # ...remember a gone object for this many frames (30 s)
    reid_exit_min_hits: int = 20      # ...only objects that were followed for real this many frames
    reid_exit_border: float = 0.05    # ..."left the picture" = its last box was this close to the edge
                                      #    (share of the frame size); 0 = any lost track counts
    reid_exit_max_dist: float = 0.5   # ...the color histograms must be at least this similar (0..1; the
                                      #    same "trustworthy match" line as the histogram update). An object
                                      #    that is only half in the picture yet scores about 0.37 against
                                      #    itself, other objects 0.9 and more (results/reentry_test.md)
    reid_exit_margin: float = 0.05    # ...and the best old ID must beat the 2nd best by this much
                                      #    (two gone objects that look alike: do not guess)
    reid_exit_size: float = 1.5       # ...and the size may differ at most by this factor (0 = no check);
                                      #    only the side that is not cut by the picture edge is compared

    def but(self, **kw):
        """Copy of this config with some fields changed."""
        return replace(self, **kw)


# Scenario 6 (quick hands): the ground truth boxes only the object in the hand, and the bare arm
# comes in from the bottom/side at an angle; scenario 3 boxes the whole forearm, so arm trimming
# ("tip" mode) is switched on only for scenarios 5 and 6 (object-only ground truth).
# Fast motion also needs a wider jump gate and a looser match cost.
SCENARIO_OVERRIDES = {
    5: {"trim_arms": True, "arm_mode": "tip", "arm_tip_radius": 0.35},
    6: {"trim_arms": True, "arm_mode": "tip", "arm_tip_radius": 0.35, "gate_frac": 0.5, "max_cost": 0.8},
}


# Live webcam (dashboard): the ground truth we care about is the held object only, so the arm is
# trimmed the same way as in scenarios 5/6; the first 1.5 s only learn the wall (auto-exposure),
# and a blob must be seen 6 frames in a row before it gets an ID (no IDs from flicker / noise).
# The arm is removed by its SKIN color (works for a big object close to the camera too, where the
# old "keep the tip" trim cut the object in half). absorb_gap is small so that two objects held
# side by side are NOT glued into one box.
# Tuned on clips/my_test.mp4 (phone + earbuds case held in front of a pale wall): the background is
# frozen inside tracked boxes (a held-still object no longer fades away), a lower threshold for a pale
# object on a pale wall, pieces closer than 20 px glued, and the normal (tight) jump gate.
WEBCAM_OVERRIDES = {"color_filter": "noskin", "fill_holes": True, "trim_arms": False,
                    "freeze_bg_in_tracks": True, "diff_thresh": 18, "absorb_gap": 20,
                    "warmup_frames": 45, "confirm_hits": 6, "merge_contained": True,
                    "reid_pos_frac": 0.2, "reid_keep_pool": True, "reid_window": 300, "reid_min_hits": 20,
                    "light_settle": 30}


# BONUS (motion prediction): settings that keep an object's ID through occlusions of several seconds
# (see run_occlusion_test.py / results/occlusion_test.md). Not used by the 6 scored scenarios.
LONG_OCCLUSION = {"max_missed": 200, "pred_horizon": 1000, "gate_grow": 0.004,
                  "vel_guard": True, "exit_kill": True}

# BONUS (re-identification): an object that leaves the picture and comes back keeps its old ID
# (see make_reentry_clips.py / run_reentry_test.py / results/bonus_reidentification.md).
# Not used by the 6 scored scenarios.
REENTRY_REID = {"reid_exit": True}


def webcam_config(**kw):
    """Config for the live webcam (object-only tracking). Extra keyword args override it."""
    return Config().but(**{**WEBCAM_OVERRIDES, **kw})


def config_for(scenario):
    """Default Config plus the overrides for this scenario (if any)."""
    return Config().but(**SCENARIO_OVERRIDES.get(scenario, {}))


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def id_color(track_id):
    """A bright, repeatable BGR color for each ID."""
    hue = int((track_id * 47) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_tracks(frame, outputs):
    """Draw a box + 'ID n' label (one color per ID) on a copy of the frame."""
    img = frame.copy()
    for o in outputs:
        x, y, w, h = o["bbox"]
        col = id_color(o["id"])
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        cv2.putText(img, f"ID {o['id']:02d}", (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return img


def hue_hist(h):
    """Hue-only histogram (sum the saturation axis away). Needs the default 2-D HSV histogram."""
    n = int(round(np.sqrt(h.size)))
    if n * n != h.size:
        return h
    m = h.reshape(n, n).sum(axis=1)
    return m / max(m.sum(), 1e-9)


def hist_distance(h1, h2, metric):
    """Distance between two L1-normalised histograms, scaled to 0 (same) .. 1 (different)."""
    if metric == "bhattacharyya":
        bc = np.sum(np.sqrt(h1 * h2))
        return float(np.sqrt(max(0.0, 1.0 - bc)))
    if metric == "correlation":
        a, b = h1 - h1.mean(), h2 - h2.mean()
        denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
        corr = float(np.sum(a * b) / denom) if denom > 1e-12 else 0.0
        return (1.0 - corr) / 2.0
    if metric == "intersection":
        return float(1.0 - np.sum(np.minimum(h1, h2)))
    raise ValueError(f"unknown metric {metric}")


# --------------------------------------------------------------------------
# A track = one object we are following
# --------------------------------------------------------------------------
class Track:
    def __init__(self, bbox, hist):
        self.id = None                 # real ID is given only when confirmed
        self.bbox = bbox               # (x, y, w, h)
        self.centroid = self._center(bbox)
        self.start_centroid = self.centroid
        self.hist = hist
        self.vel = np.zeros(2)         # pixels per frame
        self.hits = 1                  # consecutive matches
        self.real_hits = 1             # matches with a REAL blob (not a virtual one)
        self.virtual_run = 0           # frames in a row held alive by merge splitting
        self.misses = 0                # consecutive misses
        self.confirmed = False
        self.matched_now = True
        self.core_hist = None          # RE-ENTRY RE-ID: color + size while FULLY inside the picture
        self.core_wh = None            # (not cut by the edge), the fingerprint kept when it leaves

    @staticmethod
    def _center(b):
        return np.array([b[0] + b[2] / 2.0, b[1] + b[3] / 2.0])

    def predicted_centroid(self, use_prediction, horizon=10):
        """Where we expect the object to be now (REFINE stage)."""
        if not use_prediction:
            return self.centroid
        return self.centroid + self.vel * min(self.misses + 1, horizon)

    def update(self, det, hist_dist, cfg):
        new_c = self._center(det["bbox"])
        frames = self.misses + 1
        step = (new_c - self.centroid) / frames
        if cfg.vel_guard and self.misses == 0:
            # EDGE VELOCITY: while an object slides behind an occluder (or out from behind it) one edge
            # of its box is stuck at the occluder and the box centre moves at only HALF the speed. The
            # free edge still moves at the true speed, so per axis use the edge that moved the most.
            (x0, y0, w0, h0), (x1, y1, w1, h1) = self.bbox, det["bbox"]
            def axis(lo, hi, size_change):      # lo, hi = how far the two edges moved on one axis
                if abs(size_change) < 1:
                    return (lo + hi) / 2        # same size: both edges free, plain centre motion
                return max((lo, hi), key=abs)   # size changed: one edge is stuck, use the free one
            step = np.array([axis(x1 - x0, (x1 + w1) - (x0 + w0), w1 - w0),
                             axis(y1 - y0, (y1 + h1) - (y0 + h0), h1 - h0)], float)
        self.vel = 0.5 * self.vel + 0.5 * step
        self.bbox, self.centroid = det["bbox"], new_c
        if hist_dist < 0.5:  # only learn the color when the match looks trustworthy
            self.hist = (1 - cfg.hist_update) * self.hist + cfg.hist_update * det["hist"]
        self.hits += 1
        if det.get("merged"):
            self.virtual_run += 1
        else:
            self.virtual_run = 0
            self.real_hits += 1
        self.misses = 0
        self.matched_now = True


# --------------------------------------------------------------------------
# The tracker
# --------------------------------------------------------------------------
class Tracker:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.tracks = []
        self.next_id = 1
        self.frame_idx = 0
        self.bg = None            # float32 background (running average)
        self.prev = None          # previous gray frame (frame differencing)
        self.recent_lost = []     # (frame_idx, last centroid) of retired tracks
        # statistics shown on the dashboard
        self.frames_with_detection = 0
        self.suspected_switches = 0   # live PROXY for ID switches (no ground truth)
        self.last_mask = None
        self.frame_shape = None
        self.last_detections = []
        self.reid_pool = []       # (id, hue histogram) of solid tracks when the lamp switched
        self.reid_where = {}      # id -> last centroid of that track (position re-ID)
        self.light_quiet_from = -1  # no new IDs before this frame (light_settle)
        self.reid_until = -1      # frame index until which the pool may be used
        self.prev_bright = None   # mean brightness of the previous frame (to spot a lamp switch)
        self.light_event_left = 0 # frames left of fast background re-learning after a lamp switch
        self.gone = []            # RE-ENTRY RE-ID: objects that left the picture
                                  # {"id", "hist", "wh", "where", "frame"}
        self.reentry_reids = 0    # how many times an old ID was given back on re-entry

    # ---------------------------- 1. DETECT ----------------------------
    def detect(self, frame):
        c = self.cfg
        img = frame
        if c.smooth_order == "before":
            img = cv2.GaussianBlur(frame, (c.blur_ksize, c.blur_ksize), 0)
        g = img.astype(np.float32)                # work in color: a red shirt can have the
                                                  # same gray level as the wall behind it

        if self.bg is None:                       # very first frame: just learn it
            self.bg, self.prev = g.copy(), g.copy()
            self.last_mask = np.zeros(frame.shape[:2], np.uint8)
            return []
        if self.frame_idx < c.warmup_frames:      # warm-up: just learn the (still settling) scene
            self.bg += c.warmup_alpha * (g - self.bg)
            self.prev = g.copy()
            self.prev_bright = float(g[::8, ::8].mean())
            self.last_mask = np.zeros(frame.shape[:2], np.uint8)
            return []

        ref = self.bg if c.bg_method == "running_avg" else self.prev
        g_cmp = g
        if c.compensate_lighting:                 # lamp / camera auto-exposure changes ALL pixels
            a = g[::8, ::8].reshape(-1, 3)        # (look at every 8th pixel to stay fast)
            b = ref[::8, ::8].reshape(-1, 3)
            if c.lighting_mode == "gain":         # exposure is a MULTIPLICATION: bright areas
                gain = np.clip(np.median(a / (b + 1.0), axis=0), 0.5, 2.0)   # change the most
                g_cmp = g / gain
            else:                                 # "shift": exposure treated as an ADDITION
                g_cmp = g - np.median(a - b, axis=0)
        diff = np.abs(g_cmp - ref).max(axis=2)    # biggest change over B, G, R

        # LAMP SWITCH: the mean brightness jumps a lot from ONE frame to the next. The old background
        # is now useless, and the camera's auto-exposure needs ~2 s to settle, so for the next
        # light_event_frames frames we re-learn the background fast everywhere (see below).
        bright = float(g[::8, ::8].mean())
        if self.prev_bright is not None and c.light_event_frames > 0:
            jump = bright / (self.prev_bright + 1.0)
            if jump > 1 + c.light_jump or jump < 1 / (1 + c.light_jump):
                if self.light_event_left == 0 and c.reid_after_light:   # remember who was here
                    solid = [t for t in self.tracks if t.confirmed and t.real_hits >= c.reid_min_hits]
                    new = [(t.id, hue_hist(t.hist)) for t in solid]
                    if c.reid_keep_pool:          # keep the older entries we have not given back yet
                        new_ids = {i for i, _ in new}
                        new += [(i, h) for i, h in self.reid_pool if i not in new_ids]
                    self.reid_pool = new
                    self.reid_where.update({t.id: t.centroid.copy() for t in solid})
                self.light_event_left = c.light_event_frames
                self.reid_until = self.frame_idx + c.light_event_frames + c.reid_window
                self.light_quiet_from = self.frame_idx + c.light_event_frames + c.light_settle
        self.prev_bright = bright
        in_event = self.light_event_left > 0
        self.light_event_left = max(0, self.light_event_left - 1)
        diff = np.clip(diff, 0, 255).astype(np.uint8)
        if c.smooth_order == "after":
            diff = cv2.GaussianBlur(diff, (c.blur_ksize, c.blur_ksize), 0)

        _, mask = cv2.threshold(diff, c.diff_thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))    # remove specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # fill gaps
        self.last_mask = mask

        # keep the background models up to date
        if c.bg_method == "running_avg":      # learn slowly where something is moving
            rate = np.where(mask > 0, c.bg_alpha_fg, c.bg_alpha).astype(np.float32)[..., None]
            if c.freeze_bg_in_tracks and not in_event:   # keep held-still objects visible
                for t in self.tracks:
                    if t.confirmed and t.misses <= 5:
                        x, y, w, h = [int(v) for v in t.bbox]
                        rate[max(0, y):y + h, max(0, x):x + w] = 0
            if in_event:                      # lamp just switched: forget the old light quickly
                rate = np.float32(c.light_event_alpha)
            self.bg += rate * (g - self.bg)
        self.prev = g.copy()

        # a huge change = whole scene lit differently -> relearn background, skip frame
        if np.count_nonzero(mask) > 0.5 * mask.size:
            self.bg = g.copy()
            return []

        if c.color_filter == "white":             # keep only white-looking moving pixels
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            white = cv2.inRange(hsv, (0, 0, c.white_v_min), (180, c.white_s_max, 255))
            mask = cv2.bitwise_and(mask, white)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            self.last_mask = mask
        elif c.color_filter == "noskin":          # remove the hand / arm, keep what it holds
            ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            skin = cv2.inRange(ycc, (0, c.skin_cr[0], c.skin_cb[0]), (255, c.skin_cr[1], c.skin_cb[1]))
            skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            skin = cv2.dilate(skin, np.ones((7, 7), np.uint8))       # also the blurry skin border
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(skin))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            k = c.noskin_close
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))  # re-join pieces
            self.last_mask = mask
        if c.fill_holes:                          # solid blobs: holes where the object looks like the wall
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, cnts, -1, 255, -1)
            self.last_mask = mask

        h_img, w_img = mask.shape
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        check_ghosts = c.remove_ghosts and not in_event   # (in a lamp switch every edge changes)
        if check_ghosts:
            e_now, e_bg = self._edges(g), self._edges(self.bg)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < c.min_area or area > c.max_area_frac * w_img * h_img:
                continue
            if check_ghosts and self._is_ghost(cnt, e_now, e_bg, g):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if c.trim_arms:
                x, y, w, h, cnt = self._trim_arm(cnt, (x, y, w, h), w_img, h_img)
            dets.append({"bbox": (x, y, w, h), "cnt": cnt})
        return dets

    def _trim_arm(self, cnt, box, w_img, h_img):
        """ARM TRIM (fast hand motion). An outstretched arm entering from the left or right edge is
        one long moving blob, but the object we follow is the hand + what it holds at the FAR end.
        Keep only the tip: a piece about one blob-height long, measured from the end away from
        the edge, with its own top/bottom taken from the mask, plus a little padding for blur."""
        c = self.cfg
        x, y, w, h = box
        if c.arm_mode == "tip":
            return self._trim_arm_tip(cnt, box, w_img, h_img)
        at_left, at_right = x <= 2, x + w >= w_img - 2
        if at_left == at_right or w < c.arm_aspect * h or w < c.arm_min_wfrac * w_img:
            return x, y, w, h, cnt                   # not an arm coming in from ONE side
        L = int(c.arm_tip_frac * h)
        x0, x1 = (x + w - L, x + w) if at_left else (x, x + L)
        blob = np.zeros((h_img, w_img), np.uint8)
        cv2.drawContours(blob, [cnt], -1, 255, -1)
        blob[:, :x0] = 0
        blob[:, x1:] = 0
        pts = cv2.findNonZero(blob)
        if pts is None:
            return x, y, w, h, cnt
        tx, ty, tw, th = cv2.boundingRect(pts)
        px, py = int(c.arm_pad * tw), int(c.arm_pad * th)
        tx, ty = max(0, tx - px), max(0, ty - py)
        tw, th = min(w_img - tx, tw + 2 * px), min(h_img - ty, th + 2 * py)
        tip = np.array([[[tx, ty]], [[tx + tw - 1, ty]], [[tx + tw - 1, ty + th - 1]], [[tx, ty + th - 1]]], np.int32)
        return tx, ty, tw, th, tip

    def _trim_arm_tip(self, cnt, box, w_img, h_img):
        """ARM TRIM, any angle. Where the blob touches the picture border is where the arm comes in;
        the point of the blob FARTHEST from there is the hand. Keep only the mask pixels within
        arm_tip_radius of that point (the hand + what it holds), plus a little padding."""
        c = self.cfg
        x, y, w, h = box
        pts = cnt.reshape(-1, 2)
        edge = pts[(pts[:, 0] <= 2) | (pts[:, 0] >= w_img - 3) | (pts[:, 1] <= 2) | (pts[:, 1] >= h_img - 3)]
        if len(edge) == 0:
            return x, y, w, h, cnt                   # does not touch the border: not an arm
        entry = edge.mean(axis=0)
        R = c.arm_tip_radius * h_img
        d = np.linalg.norm(pts - entry, axis=1)
        if d.max() < 1.3 * R:
            return x, y, w, h, cnt                   # short blob: nothing to cut away
        tip_pt = pts[np.argmax(d)]
        blob = np.zeros((h_img, w_img), np.uint8)
        cv2.drawContours(blob, [cnt], -1, 255, -1)
        keep = np.zeros_like(blob)
        cv2.circle(keep, (int(tip_pt[0]), int(tip_pt[1])), int(R), 255, -1)
        nz = cv2.findNonZero(cv2.bitwise_and(blob, keep))
        if nz is None:
            return x, y, w, h, cnt
        tx, ty, tw, th = cv2.boundingRect(nz)
        px, py = int(c.arm_pad * tw), int(c.arm_pad * th)
        tx, ty = max(0, tx - px), max(0, ty - py)
        tw, th = min(w_img - tx, tw + 2 * px), min(h_img - ty, th + 2 * py)
        tip = np.array([[[tx, ty]], [[tx + tw - 1, ty]], [[tx + tw - 1, ty + th - 1]], [[tx, ty + th - 1]]], np.int32)
        return tx, ty, tw, th, tip

    @staticmethod
    def _edges(img):
        """Edge strength (Sobel gradient magnitude) of a color image."""
        gray = img.mean(axis=2).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))

    def _is_ghost(self, cnt, e_now, e_bg, g):
        """A GHOST is a 'hole' in the background left by an object that was there when the
        background was learned (e.g. already in view in the first frame) and has since moved.
        A real object has a sharp outline in the LIVE frame; a ghost's outline is sharp only in
        the BACKGROUND image. If so, copy the live pixels into the background: the hole heals."""
        ring = np.zeros(e_now.shape, np.uint8)
        cv2.drawContours(ring, [cnt], -1, 255, 5)          # a 5-px band along the blob outline
        on = ring > 0
        if e_bg[on].mean() > self.cfg.ghost_ratio * (e_now[on].mean() + 1.0):
            blob = np.zeros(e_now.shape, np.uint8)
            cv2.drawContours(blob, [cnt], -1, 255, -1)
            self.bg[blob > 0] = g[blob > 0]
            return True
        return False

    # --------------------------- 2. REPRESENT ---------------------------
    def describe(self, frame, dets):
        """Add a normalised color histogram (over the blob's pixels) to each detection."""
        c = self.cfg
        if c.color_space == "hsv":
            img, ch, rng = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), [0, 1], [0, 180, 0, 256]
        elif c.color_space == "lab":
            img, ch, rng = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB), [1, 2], [0, 256, 0, 256]
        else:  # "rgb" (OpenCV stores BGR, which is fine: we just need 3 channels)
            img, ch, rng = frame, [0, 1, 2], [0, 256, 0, 256, 0, 256]
        bins = [c.hist_bins] * len(ch)
        for d in dets:
            x, y, w, h = d["bbox"]
            blob = np.zeros((h, w), np.uint8)
            cv2.drawContours(blob, [d["cnt"]], -1, 255, -1, offset=(-x, -y))
            hist = cv2.calcHist([img[y:y + h, x:x + w]], ch, blob, bins, rng).flatten()
            total = hist.sum()
            d["hist"] = hist / total if total > 0 else hist + 1.0 / hist.size
        return dets

    # ---------------- 2b. SPLIT MERGED BLOBS (occlusion help) ----------------
    def split_merged_blobs(self, dets):
        """If one blob swallows 2+ confirmed tracks (arms overlapping), replace it by one
        'virtual' detection per track at the track's predicted position, so each track keeps
        its own ID and size instead of one huge box grabbing them all."""
        if not self.cfg.split_merged:
            return dets
        out, claimed = [], set()          # a track may be used by only ONE blob
        for d in dets:
            x, y, w, h = d["bbox"]
            inside = []
            for t in self.tracks:
                if (not t.confirmed or id(t) in claimed or t.real_hits < self.cfg.merge_min_hits
                        or t.virtual_run >= self.cfg.merge_max_frames):
                    continue                  # only solid tracks, and not held forever
                pc = t.predicted_centroid(self.cfg.use_prediction, self.cfg.pred_horizon)
                in_blob = x <= pc[0] <= x + w and y <= pc[1] <= y + h
                if self.cfg.merge_contained and not in_blob:     # big objects: the centre can fall just
                    tx, ty, tw, th = t.bbox                      # outside; use "most of its box is inside"
                    ox = max(0, min(tx + tw, x + w) - max(tx, x))
                    oy = max(0, min(ty + th, y + h) - max(ty, y))
                    in_blob = ox * oy >= 0.6 * tw * th
                if in_blob:                                       # this track's expected spot is in the blob
                    if self.cfg.merge_contained:                 # ...but another blob is closer: it came out
                        dist = lambda e: np.hypot(*(pc - Track._center(e["bbox"])))
                        if min(dets, key=dist) is not d:
                            continue
                    inside.append((t, pc))
            biggest = max((t.bbox[2] * t.bbox[3] for t, _ in inside), default=0)
            already_merged = any(t.virtual_run > 0 for t, _ in inside)
            # start splitting only if the blob is clearly bigger than one object (a real merge);
            # keep splitting while the tracks are already in merged state
            # fresh merge: all were seen apart last frame, and the smaller ones move RELATIVE to the
            # biggest (an object passing in front of another). Pieces that move together (a hand
            # piece next to the object it holds) are one thing and must not be split apart.
            fresh_merge = False
            if self.cfg.merge_contained and len(inside) >= 2:
                big_t = max(inside, key=lambda tp: tp[0].bbox[2] * tp[0].bbox[3])[0]
                fresh_merge = (all(t.misses == 0 and t.virtual_run == 0 for t, _ in inside)
                               and all(np.hypot(*(t.vel - big_t.vel)) >= 1.0
                                       for t, _ in inside if t is not big_t))
            if len(inside) >= 2 and (already_merged or w * h >= 1.1 * biggest or fresh_merge):
                front = self.cfg.merge_contained and w * h < 1.1 * biggest
                for t, pc in inside:
                    claimed.add(id(t))
                    tw, th = t.bbox[2], t.bbox[3]
                    if front and tw * th == biggest:      # the blob IS the big object: give it the real box
                        out.append({"bbox": (x, y, w, h), "hist": t.hist.copy(), "cnt": d["cnt"],
                                    "merged": True})
                        continue
                    if self.cfg.merge_contained:          # the hidden one: keep its guess inside the blob
                        t.vel *= 0.5                       # and slow it down: two objects that meet
                                                           # usually stop or turn back, they rarely keep
                                                           # going (that made the two cards swap IDs)
                        pc = np.array([min(max(pc[0], x + tw / 2), x + w - tw / 2),
                                       min(max(pc[1], y + th / 2), y + h - th / 2)])
                    out.append({"bbox": (int(pc[0] - tw / 2), int(pc[1] - th / 2), tw, th),
                                "hist": t.hist.copy(), "cnt": d["cnt"], "merged": True})
            else:
                out.append(d)
        return out

    # --------------------------- 3. ASSOCIATE ---------------------------
    def associate(self, dets, frame_w):
        """Return (matches, unmatched_track_idx, unmatched_det_idx).
        matches = list of (track_idx, det_idx, hist_distance)."""
        c = self.cfg
        T, D = len(self.tracks), len(dets)
        if T == 0 or D == 0:
            return [], list(range(T)), list(range(D))

        gate_px = c.gate_frac * frame_w
        BIG = 1e6
        cost = np.full((T, D), BIG)
        dh = np.zeros((T, D))
        dist = np.zeros((T, D))
        for i, t in enumerate(self.tracks):
            pc = t.predicted_centroid(c.use_prediction, c.pred_horizon)
            for j, d in enumerate(dets):
                dist[i, j] = np.linalg.norm(pc - Track._center(d["bbox"]))
                g_px = gate_px + c.gate_grow * frame_w * t.misses   # (gate_grow = 0: fixed gate)
                if c.gate_order == "before" and dist[i, j] > g_px:
                    continue                       # too far: skip (histogram not even compared)
                d_cent = min(dist[i, j] / g_px, 2.0)
                if c.use_hist:
                    dh[i, j] = hist_distance(t.hist, d["hist"], c.metric)
                    cost[i, j] = c.w_hist * dh[i, j] + (1 - c.w_hist) * d_cent
                else:
                    cost[i, j] = d_cent
        threshold = c.max_cost if c.use_hist else 1.0

        pairs = []
        if c.assoc == "greedy":
            order = sorted(((cost[i, j], i, j) for i in range(T) for j in range(D)))
            used_t, used_d = set(), set()
            for cst, i, j in order:
                if cst >= BIG or cst > threshold:
                    break
                if i in used_t or j in used_d:
                    continue
                pairs.append((i, j)); used_t.add(i); used_d.add(j)
        else:  # optimal (Hungarian) assignment
            rows, cols = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < BIG and cost[i, j] <= threshold]

        if c.gate_order == "after":                 # gate only AFTER the assignment was chosen
            pairs = [(i, j) for i, j in pairs
                     if dist[i, j] <= gate_px + c.gate_grow * frame_w * self.tracks[i].misses]

        matches = [(i, j, dh[i, j]) for i, j in pairs]
        mt, md = {i for i, _, _ in matches}, {j for _, j, _ in matches}
        return matches, [i for i in range(T) if i not in mt], [j for j in range(D) if j not in md]

    def absorb_pieces(self, dets, matches, un_d, frame_area):
        """One object can break into several blobs (e.g. a green book in front of a dark picture
        frame, where the colors are too similar to see). The piece that matched a track keeps its
        ID; any LEFT-OVER piece right next to it is glued onto that box instead of starting a new
        (wrong) ID. Never glue if the joined box would also hold another tracked object."""
        c, gap, left = self.cfg, self.cfg.absorb_gap, []
        for j in un_d:
            xj, yj, wj, hj = dets[j]["bbox"]
            done = False
            def touches(k):
                xk, yk, wk, hk = dets[k]["bbox"]
                return (xk - gap <= xj + wj and xj - gap <= xk + wk and
                        yk - gap <= yj + hj and yj - gap <= yk + hk)
            if sum(touches(k) for _, k, _ in matches) >= 2:
                left.append(j)                                 # next to 2 objects: don't guess
                continue
            for i, k, _ in matches:
                xk, yk, wk, hk = dets[k]["bbox"]
                if not (xk - gap <= xj + wj and xj - gap <= xk + wk and
                        yk - gap <= yj + hj and yj - gap <= yk + hk):
                    continue                                   # not touching
                x0, y0 = min(xj, xk), min(yj, yk)
                x1, y1 = max(xj + wj, xk + wk), max(yj + hj, yk + hk)
                if (x1 - x0) * (y1 - y0) > c.absorb_max_frac * frame_area:
                    continue                                   # would be far too big
                others = [t for n, t in enumerate(self.tracks) if t.confirmed and n != i and
                          x0 <= t.predicted_centroid(c.use_prediction, c.pred_horizon)[0] <= x1 and
                          y0 <= t.predicted_centroid(c.use_prediction, c.pred_horizon)[1] <= y1]
                if others:
                    continue                                   # another object is in there
                dets[k]["bbox"] = (x0, y0, x1 - x0, y1 - y0)
                done = True
                break
            if not done:
                left.append(j)
        return left

    def enter_merge(self, dets, matches, un_t):
        """ENTERING A MERGE (live webcam). When two objects start to overlap, the detector may see one
        blob that does not even contain the second object's centre (part of it is hidden), so that
        object's track simply gets no match and would die. If a solid track that was seen last frame
        lost its blob, and its box overlaps a blob that another track took, it is hidden behind / in
        front of that object: keep it alive as a 'virtual' box inside that blob."""
        c = self.cfg
        for i in list(un_t):
            t = self.tracks[i]
            if not t.confirmed or t.misses > 0 or t.real_hits < c.merge_min_hits:
                continue
            tx, ty, tw, th = t.bbox
            best = None
            for j, k, _ in matches:
                o = self.tracks[j]
                if (not o.confirmed or o.real_hits < c.merge_min_hits or dets[k].get("merged")
                        or np.hypot(*(t.vel - o.vel)) < 1.0):
                    continue           # only a solid object it was moving TOWARDS (a hand piece that
                                       # moves together with the object it holds is not an overlap)
                x, y, w, h = dets[k]["bbox"]
                d = np.array([x + w / 2 - tx - tw / 2, y + h / 2 - ty - th / 2], dtype=float)
                dn = np.hypot(*d)
                if dn < 0.15 * max(tw, th) or float(d @ (t.vel - o.vel)) / dn < 0.5:
                    continue           # the two must be closing in on each other, from separate places
                ov = max(0, min(tx + tw, x + w) - max(tx, x)) * max(0, min(ty + th, y + h) - max(ty, y))
                if ov >= 0.3 * tw * th and (best is None or ov > best[0]):
                    best = (ov, k)
            if best is None:
                continue
            x, y, w, h = dets[best[1]]["bbox"]
            cx = min(max(tx + tw / 2, x), x + w)   # keep its centre inside the blob (moving the whole
            cy = min(max(ty + th / 2, y), y + h)   # box inside can push it past the other object's centre)
            t.vel *= 0.5
            dets.append({"bbox": (int(cx - tw / 2), int(cy - th / 2), tw, th), "hist": t.hist.copy(),
                         "cnt": dets[best[1]]["cnt"], "merged": True})
            matches.append((i, len(dets) - 1, 0.0))
            un_t.remove(i)
        return matches, un_t

    def leave_merge(self, dets, matches, un_d, frame_w):
        """LEAVING A MERGE (live webcam). While two objects overlap, each keeps a 'virtual' box. When
        they move apart, the one that comes out shows up as a NEW blob, but its track may still be
        held as a virtual box inside the other object's blob (so it would get a new ID, and a ghost
        box stays on the other object). If a new, unmatched blob looks like (histogram) a track that
        is currently virtual and is not too far away, hand that track over to the new blob."""
        c = self.cfg
        taken = set()
        for j in list(un_d):
            d = dets[j]
            if d.get("merged"):
                continue
            best = None
            for n, (i, k, dh) in enumerate(matches):
                t = self.tracks[i]
                if not dets[k].get("merged") or i in taken:
                    continue                           # only tracks that are virtual right now
                h = hist_distance(t.hist, d["hist"], c.metric)
                dist = np.linalg.norm(t.centroid - Track._center(d["bbox"]))
                if h <= 0.5 and dist <= 2 * c.gate_frac * frame_w and (best is None or h < best[0]):
                    best = (h, n, i)
            if best is not None:
                h, n, i = best
                matches[n] = (i, j, h)                 # the track follows its real blob again
                taken.add(i)
                un_d.remove(j)
        return matches, un_d

    # ------------------------ 4. MANAGE TRACKS --------------------------
    def manage(self, dets, matches, un_t, un_d):
        c = self.cfg
        tracks = list(self.tracks)    # fixed copy: indices in matches/un_t point into THIS list
                                      # (re-ID may remove an old track from self.tracks meanwhile)
        for t in tracks:
            t.matched_now = False
        for i, j, dh in matches:
            t = tracks[i]
            t.update(dets[j], dh, c)
            if c.reid_exit and not dets[j].get("merged") and not self._edge_sides(t.bbox):
                t.core_hist, t.core_wh = t.hist.copy(), t.bbox[2:4]
            settling = c.light_settle > 0 and self.frame_idx < self.light_quiet_from
            if not t.confirmed and t.hits >= c.confirm_hits and not settling \
                    and not (c.merge_contained and self._covers_two(t)):
                self._confirm(t)
        alive = {id(t) for t in self.tracks}          # what re-ID left in place
        survivors = []
        for i in un_t:
            t = tracks[i]
            if id(t) not in alive:
                continue                              # replaced by a re-identified track
            t.misses += 1
            t.hits = 0 if not t.confirmed else t.hits
            if not t.confirmed:
                continue                              # tentative + missed = noise, drop it
            if c.exit_kill and self.frame_shape is not None:
                px, py = t.predicted_centroid(c.use_prediction, c.pred_horizon)
                fh, fw = self.frame_shape
                if not (0 <= px < fw and 0 <= py < fh):
                    self.recent_lost.append((self.frame_idx, t.centroid.copy()))
                    self._remember_gone(t)
                    continue                          # predicted out of the picture: it left
            if c.use_retirement and t.misses > c.max_missed:
                self.recent_lost.append((self.frame_idx, t.centroid.copy()))
                self._remember_gone(t)
                continue                              # retired
            survivors.append(t)
        keep = {i for i, _, _ in matches}
        self.tracks = [t for k, t in enumerate(tracks) if k in keep and id(t) in alive] + survivors
        for j in un_d:                                # every unmatched REAL blob starts a tentative track
            if dets[j].get("merged") or len(self.tracks) >= 30:   # (virtual blobs never do; cap = safety)
                continue
            self.tracks.append(Track(dets[j]["bbox"], dets[j]["hist"]))
        self.recent_lost = [r for r in self.recent_lost if self.frame_idx - r[0] <= 45]
        if self.gone:
            self.gone = [g for g in self.gone if self.frame_idx - g["frame"] <= c.reid_exit_memory]

    def _covers_two(self, t):
        """True if a NEW track's box holds 2+ known objects: it is the blob of an overlap, not a new
        object, so it must not get its own ID (that gave a 3rd box on two overlapping cards)."""
        x, y, w, h = t.bbox
        n = 0
        for o in self.tracks:
            if o is t or not o.confirmed or o.misses > self.cfg.max_missed:
                continue
            px, py = o.predicted_centroid(self.cfg.use_prediction, self.cfg.pred_horizon)
            n += x <= px <= x + w and y <= py <= y + h
        return n >= 2

    def _confirm(self, t):
        t.confirmed = True
        old = self._reidentify(t)
        if old is None and self.cfg.reid_exit:
            old = self._reidentify_reentry(t)         # same object as one that left the picture
        if old is not None:                           # same book as before the lamp switch
            t.id = old                                # (or that walked out and came back)
            return
        t.id = self.next_id
        self.next_id += 1
        # PROXY for an ID switch: a "new" object appears right where an old track was just retired
        for k, (_, last_c) in enumerate(self.recent_lost):
            if np.linalg.norm(last_c - t.start_centroid) < 120:
                self.suspected_switches += 1
                self.recent_lost.pop(k)
                break

    def _reidentify(self, t):
        """RE-IDENTIFY after a lamp switch. In the dark a book looks different (less saturated,
        and it may have moved), so it comes back as a 'new' track. Hue (the color itself) changes
        least with brightness, so compare the new track's HUE histogram with the books we had
        before the switch, and give it back the closest old ID."""
        if not self.reid_pool or self.frame_idx > self.reid_until:
            return None
        in_use = {x.id for x in self.tracks if x.confirmed and x is not t and x.matched_now}
        best = min(((hist_distance(hue_hist(t.hist), h, "bhattacharyya"), i) for i, h in self.reid_pool
                    if i not in in_use), default=None)
        old_id = best[1] if best is not None and best[0] <= self.cfg.reid_max_dist else None
        if self.cfg.reid_pos_frac > 0 and self.frame_shape is not None:   # position: closest old spot
            near = min(((np.linalg.norm(t.centroid - self.reid_where[i]), i) for i, _ in self.reid_pool
                        if i not in in_use and i in self.reid_where), default=None)
            if near is not None and near[0] <= self.cfg.reid_pos_frac * self.frame_shape[1]:
                old_id = near[1]                      # position wins over a noisy hue in the dark
        if old_id is None:
            return None
        self.reid_pool = [(i, h) for i, h in self.reid_pool if i != old_id]
        self.tracks = [x for x in self.tracks if x.id != old_id]   # drop the lost old copy
        return old_id

    # ------------------- RE-ENTRY RE-ID (bonus, off by default) -------------------
    def _edge_sides(self, bbox):
        """Which picture edges ('l', 'r', 't', 'b') this box touches (within reid_exit_border)."""
        if self.frame_shape is None:
            return set()
        fh, fw = self.frame_shape
        x, y, w, h = bbox
        mx, my = self.cfg.reid_exit_border * fw, self.cfg.reid_exit_border * fh
        return {s for s, hit in (("l", x <= mx), ("r", x + w >= fw - mx),
                                 ("t", y <= my), ("b", y + h >= fh - my)) if hit}

    def _fingerprint(self, t):
        """What we remember of a track that left: its color and size while it was fully in view."""
        hist = t.core_hist if t.core_hist is not None else t.hist
        wh = t.core_wh if t.core_wh is not None else t.bbox[2:4]
        return {"id": t.id, "hist": hist.copy(), "wh": tuple(wh), "where": t.centroid.copy(),
                "frame": self.frame_idx}

    def _left_picture(self, t):
        """A solid track whose last real box touched the edge of the picture: it walked out."""
        c = self.cfg
        return (t.confirmed and t.real_hits >= c.reid_exit_min_hits
                and (c.reid_exit_border <= 0 or bool(self._edge_sides(t.bbox))))

    def _remember_gone(self, t):
        if self.cfg.reid_exit and self._left_picture(t):
            self.gone.append(self._fingerprint(t))

    def _size_ok(self, t, wh):
        """Compare sizes, but only the side the picture edge does not cut: an object that is still
        coming in from the left shows its full HEIGHT but not yet its full width."""
        k = self.cfg.reid_exit_size
        if k <= 0:
            return True
        sides = self._edge_sides(t.bbox)
        w, h = t.bbox[2], t.bbox[3]
        ratios = []
        if not sides & {"t", "b"}:
            ratios.append(max(h, 1) / max(wh[1], 1))
        if not sides & {"l", "r"}:
            ratios.append(max(w, 1) / max(wh[0], 1))
        return all(1 / k <= r <= k for r in ratios)

    def _reidentify_reentry(self, t):
        """RE-IDENTIFY an object that left the picture and came back. Candidates are the objects that
        walked out of the picture (retired, or lost a moment ago and not yet retired). The new track
        gets the old ID whose color histogram is closest, if it is close enough, clearly better than
        the 2nd best, and the size fits. Otherwise it is a NEW object and gets a new ID."""
        c = self.cfg
        cands = list(self.gone)
        for o in self.tracks:                          # lost a moment ago, not yet retired
            if o is not t and o.misses > 0 and not o.matched_now and self._left_picture(o):
                cands.append(self._fingerprint(o))
        in_use = {x.id for x in self.tracks if x.confirmed and x is not t and x.matched_now}
        cands = [g for g in cands if g["id"] not in in_use]
        if not cands:
            return None
        if c.reid_exit_cue == "position":              # naive baseline: nearest exit point
            best = min(cands, key=lambda g: np.linalg.norm(g["where"] - t.start_centroid))
        else:
            scored = sorted((hist_distance(t.hist, g["hist"], c.metric), k) for k, g in enumerate(cands))
            d0, k0 = scored[0]
            if d0 > c.reid_exit_max_dist:
                return None                            # looks like nothing we have seen: new object
            if len(scored) > 1 and scored[1][0] - d0 < c.reid_exit_margin:
                return None                            # two gone objects fit equally well: don't guess
            best = cands[k0]
            if not self._size_ok(t, best["wh"]):
                return None                            # same colors, wrong size: a different object
        old_id = best["id"]
        self.gone = [g for g in self.gone if g["id"] != old_id]
        self.tracks = [x for x in self.tracks if x.id != old_id]   # drop a lost old copy
        self.reentry_reids += 1
        return old_id

    # ------------------------------ one frame ----------------------------
    def update(self, frame):
        """Process one BGR frame. Returns list of {'id', 'bbox'} for tracked objects in view."""
        self.frame_shape = frame.shape[:2]
        dets = self.split_merged_blobs(self.describe(frame, self.detect(frame)))
        self.last_detections = dets
        matches, un_t, un_d = self.associate(dets, frame.shape[1])
        if self.cfg.absorb_gap > 0:
            un_d = self.absorb_pieces(dets, matches, un_d, frame.shape[0] * frame.shape[1])
        if self.cfg.merge_contained:
            matches, un_d = self.leave_merge(dets, matches, un_d, frame.shape[1])
            matches, un_t = self.enter_merge(dets, matches, un_t)
        self.manage(dets, matches, un_t, un_d)
        if dets:
            self.frames_with_detection += 1
        self.frame_idx += 1
        return [{"id": t.id, "bbox": [int(v) for v in t.bbox]}
                for t in self.tracks if t.confirmed and t.matched_now]

    @property
    def unique_seen(self):
        return self.next_id - 1


# --------------------------------------------------------------------------
# Headless run on a video file (used by the ablation + evaluation scripts)
# --------------------------------------------------------------------------
def run_video(video_path, cfg=None, out_json=None, max_frames=None):
    """Track a whole clip. Returns {'frames': {idx: [{'id','bbox'}]}, 'stats': {...}}."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video_path}")
    tr, frames, n, t0 = Tracker(cfg), {}, 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        frames[str(n)] = tr.update(frame)
        n += 1
    cap.release()
    secs = time.perf_counter() - t0
    result = {"frames": frames,
              "stats": {"n_frames": n, "seconds": secs, "fps": n / max(secs, 1e-9),
                        "unique_seen": tr.unique_seen,
                        "frame_coverage": tr.frames_with_detection / max(n, 1),
                        "suspected_switches": tr.suspected_switches,
                        "reentry_reids": tr.reentry_reids},
              "config": asdict(tr.cfg)}
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(result))
    return result


# --------------------------------------------------------------------------
# Tiny OpenCV preview window (handy for debugging, not the main dashboard)
# --------------------------------------------------------------------------
def _preview(source, is_cam):
    cap = open_camera(source) if is_cam else cv2.VideoCapture(str(source))
    tr, last = Tracker(webcam_config() if is_cam else None), time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = tr.update(frame)
        now = time.perf_counter()
        img = draw_tracks(frame, out)
        cv2.putText(img, f"FPS {1 / max(now - last, 1e-6):.0f}  in view {len(out)}  unique {tr.unique_seen}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        last = now
        cv2.imshow("tracker preview (q = quit)", img)
        if tr.last_mask is not None:
            cv2.imshow("what the detector sees (white = candidate object)", tr.last_mask)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, help="webcam index, e.g. 0")
    ap.add_argument("--video", help="path to a video clip")
    a = ap.parse_args()
    if a.video:
        _preview(a.video, False)
    else:
        _preview(a.cam if a.cam is not None else 0, True)
