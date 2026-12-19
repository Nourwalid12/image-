"""tracker.py - classical-CV multi-object tracker (no deep learning).

Stages: 1 DETECT (background subtraction), 2 REPRESENT (colour histogram),
3 ASSOCIATE (histogram + centroid cost), 4 MANAGE TRACKS, 5 REFINE (prediction).
Every choice is a Config field so the ablation can switch it.

Usage: python tracker.py --cam 0   |   python tracker.py --video clips/scenario_01_warmup.mp4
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


@dataclass
class Config:
    # ---- detect ----
    bg_method: str = "running_avg"    # running_avg | framediff
    smooth_order: str = "before"      # before | after | none
    blur_ksize: int = 5
    diff_thresh: int = 25             # pixel diff that counts as motion
    bg_alpha: float = 0.02
    bg_alpha_fg: float = 0.003        # slower learning under moving blobs (avoids trails)
    min_area: int = 3000
    max_area_frac: float = 0.6
    compensate_lighting: bool = True  # cancel global brightness changes
    lighting_mode: str = "gain"       # gain | shift
    light_jump: float = 0.15          # lamp switch = >15% brightness jump between two frames
    light_event_frames: int = 30      # then re-learn the background fast for this many frames
    light_event_alpha: float = 0.2
    absorb_gap: int = 20              # glue unmatched pieces this close to a tracked blob
    absorb_max_frac: float = 0.3
    reid_after_light: bool = True     # after a lamp switch, restore old IDs by hue
    reid_min_hits: int = 50
    reid_max_dist: float = 0.65
    reid_window: int = 90
    reid_pos_frac: float = 0.0        # also re-ID by position (fraction of frame width, 0 = off)
    light_settle: int = 0             # no new IDs for this many frames after a lamp switch
    reid_keep_pool: bool = False      # a second lamp switch adds to the re-ID pool
    remove_ghosts: bool = True        # heal background holes left by objects that moved away
    ghost_ratio: float = 1.5
    color_filter: str = "none"        # none | white | noskin (drop skin-coloured pixels, keep the held object)
    white_s_max: int = 45
    white_v_min: int = 140
    skin_cr: tuple = (135, 175)       # skin range in YCrCb
    skin_cb: tuple = (80, 127)
    freeze_bg_in_tracks: bool = False # don't learn the background inside tracked boxes (held-still objects)
    noskin_close: int = 9
    fill_holes: bool = False
    trim_arms: bool = False           # keep only the tip of a long arm blob entering from the edge
    arm_aspect: float = 1.0
    arm_min_wfrac: float = 0.5
    arm_tip_frac: float = 1.0
    arm_mode: str = "side"            # side | tip (any edge, any angle)
    arm_tip_radius: float = 0.3
    arm_pad: float = 0.15
    warmup_frames: int = 0            # first frames only learn the background (camera settling)
    warmup_alpha: float = 0.3
    # ---- represent ----
    color_space: str = "hsv"          # hsv | rgb | lab
    hist_bins: int = 16
    hist_update: float = 0.3
    # ---- associate ----
    metric: str = "bhattacharyya"     # bhattacharyya | correlation | intersection
    assoc: str = "hungarian"          # hungarian | greedy
    use_hist: bool = True
    w_hist: float = 0.3
    gate_frac: float = 0.25           # max jump per frame (fraction of frame width)
    gate_order: str = "before"        # gate before | after histogram compare
    max_cost: float = 0.6
    # ---- manage tracks ----
    confirm_hits: int = 3             # matches in a row before a track gets an ID
    max_missed: int = 30              # frames a track may go unmatched before it dies
    use_retirement: bool = True
    # ---- refine ----
    use_prediction: bool = True
    pred_horizon: int = 10            # cap on frames of extrapolation
    gate_grow: float = 0.0            # gate grows per unseen frame (fraction of width)
    vel_guard: bool = False           # velocity from the free box edge (object half behind an occluder)
    exit_kill: bool = False           # retire a lost track once its prediction leaves the picture
    split_merged: bool = True         # keep both tracks alive when 2 merge into 1 blob
    merge_min_hits: int = 15
    merge_max_frames: int = 400
    merge_contained: bool = False     # split when a small object passes in front of a bigger one
    # ---- re-entry re-ID (bonus, off by default) ----
    reid_exit: bool = False           # give an object that re-enters the picture its old ID
    reid_exit_cue: str = "appearance" # appearance | position (baseline)
    reid_exit_memory: int = 900
    reid_exit_min_hits: int = 20
    reid_exit_border: float = 0.05
    reid_exit_max_dist: float = 0.5   # max histogram distance for a re-entry match
    reid_exit_margin: float = 0.05    # best match must beat the 2nd best by this much
    reid_exit_size: float = 1.5       # max size ratio (0 = off), uncut sides only

    def but(self, **kw):
        """Copy of this config with some fields changed."""
        return replace(self, **kw)


# Scenarios 5/6: GT boxes only the held object, so trim the arm; 6 also needs a wider gate.
SCENARIO_OVERRIDES = {
    5: {"trim_arms": True, "arm_mode": "tip", "arm_tip_radius": 0.35},
    6: {"trim_arms": True, "arm_mode": "tip", "arm_tip_radius": 0.35, "gate_frac": 0.5, "max_cost": 0.8},
}


# Live webcam: skin removal, warm-up, stricter confirmation, frozen background in tracked boxes.
WEBCAM_OVERRIDES = {"color_filter": "noskin", "fill_holes": True, "trim_arms": False,
                    "freeze_bg_in_tracks": True, "diff_thresh": 18, "absorb_gap": 20,
                    "warmup_frames": 45, "confirm_hits": 6, "merge_contained": True,
                    "reid_pos_frac": 0.2, "reid_keep_pool": True, "reid_window": 300, "reid_min_hits": 20,
                    "light_settle": 30}


# Bonus: long occlusions (see results/occlusion_test.md).
LONG_OCCLUSION = {"max_missed": 200, "pred_horizon": 1000, "gate_grow": 0.004,
                  "vel_guard": True, "exit_kill": True}

# Bonus: re-entry re-ID (see results/bonus_reidentification.md).
REENTRY_REID = {"reid_exit": True}


def webcam_config(**kw):
    """Config for the live webcam (object-only tracking). Extra keyword args override it."""
    return Config().but(**{**WEBCAM_OVERRIDES, **kw})


def config_for(scenario):
    """Default Config plus the overrides for this scenario (if any)."""
    return Config().but(**SCENARIO_OVERRIDES.get(scenario, {}))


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


class Track:
    def __init__(self, bbox, hist):
        self.id = None                 # assigned on confirmation
        self.bbox = bbox               # (x, y, w, h)
        self.centroid = self._center(bbox)
        self.start_centroid = self.centroid
        self.hist = hist
        self.vel = np.zeros(2)
        self.hits = 1
        self.real_hits = 1             # matches with a real (non-virtual) blob
        self.virtual_run = 0           # frames in a row held alive by merge splitting
        self.misses = 0
        self.confirmed = False
        self.matched_now = True
        self.core_hist = None          # re-entry fingerprint, taken while fully in view
        self.core_wh = None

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
            # Half behind an occluder the box centre moves at half speed: per axis, use the edge that moved most.
            (x0, y0, w0, h0), (x1, y1, w1, h1) = self.bbox, det["bbox"]
            def axis(lo, hi, size_change):
                if abs(size_change) < 1:
                    return (lo + hi) / 2
                return max((lo, hi), key=abs)
            step = np.array([axis(x1 - x0, (x1 + w1) - (x0 + w0), w1 - w0),
                             axis(y1 - y0, (y1 + h1) - (y0 + h0), h1 - h0)], float)
        self.vel = 0.5 * self.vel + 0.5 * step
        self.bbox, self.centroid = det["bbox"], new_c
        if hist_dist < 0.5:  # only learn colour from trustworthy matches
            self.hist = (1 - cfg.hist_update) * self.hist + cfg.hist_update * det["hist"]
        self.hits += 1
        if det.get("merged"):
            self.virtual_run += 1
        else:
            self.virtual_run = 0
            self.real_hits += 1
        self.misses = 0
        self.matched_now = True


class Tracker:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.tracks = []
        self.next_id = 1
        self.frame_idx = 0
        self.bg = None            # running-average background
        self.prev = None          # previous frame (frame differencing)
        self.recent_lost = []
        self.frames_with_detection = 0
        self.suspected_switches = 0   # live proxy for ID switches (no ground truth)
        self.last_mask = None
        self.frame_shape = None
        self.last_detections = []
        self.reid_pool = []       # (id, hue hist) of solid tracks at the lamp switch
        self.reid_where = {}      # id -> last centroid (position re-ID)
        self.light_quiet_from = -1
        self.reid_until = -1
        self.prev_bright = None
        self.light_event_left = 0
        self.gone = []            # fingerprints of objects that left the picture
        self.reentry_reids = 0
        self.reid_note = ""       # why the last re-entry gave / refused an old ID (dashboard readout)

    # 1. DETECT
    def detect(self, frame):
        c = self.cfg
        img = frame
        if c.smooth_order == "before":
            img = cv2.GaussianBlur(frame, (c.blur_ksize, c.blur_ksize), 0)
        g = img.astype(np.float32)                # colour, not gray: an object can share the wall's gray level

        if self.bg is None:
            self.bg, self.prev = g.copy(), g.copy()
            self.last_mask = np.zeros(frame.shape[:2], np.uint8)
            return []
        if self.frame_idx < c.warmup_frames:
            self.bg += c.warmup_alpha * (g - self.bg)
            self.prev = g.copy()
            self.prev_bright = float(g[::8, ::8].mean())
            self.last_mask = np.zeros(frame.shape[:2], np.uint8)
            return []

        ref = self.bg if c.bg_method == "running_avg" else self.prev
        g_cmp = g
        if c.compensate_lighting:                 # lamp / auto-exposure changes every pixel
            a = g[::8, ::8].reshape(-1, 3)
            b = ref[::8, ::8].reshape(-1, 3)
            if c.lighting_mode == "gain":         # exposure is multiplicative
                gain = np.clip(np.median(a / (b + 1.0), axis=0), 0.5, 2.0)
                g_cmp = g / gain
            else:
                g_cmp = g - np.median(a - b, axis=0)
        diff = np.abs(g_cmp - ref).max(axis=2)

        # Lamp switch: re-learn the background fast for the next light_event_frames frames.
        bright = float(g[::8, ::8].mean())
        if self.prev_bright is not None and c.light_event_frames > 0:
            jump = bright / (self.prev_bright + 1.0)
            if jump > 1 + c.light_jump or jump < 1 / (1 + c.light_jump):
                if self.light_event_left == 0 and c.reid_after_light:   # snapshot solid tracks for re-ID
                    solid = [t for t in self.tracks if t.confirmed and t.real_hits >= c.reid_min_hits]
                    new = [(t.id, hue_hist(t.hist)) for t in solid]
                    if c.reid_keep_pool:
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
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        self.last_mask = mask

        if c.bg_method == "running_avg":
            rate = np.where(mask > 0, c.bg_alpha_fg, c.bg_alpha).astype(np.float32)[..., None]
            if c.freeze_bg_in_tracks and not in_event:
                for t in self.tracks:
                    if t.confirmed and t.misses <= 5:
                        x, y, w, h = [int(v) for v in t.bbox]
                        rate[max(0, y):y + h, max(0, x):x + w] = 0
            if in_event:
                rate = np.float32(c.light_event_alpha)
            self.bg += rate * (g - self.bg)
        self.prev = g.copy()

        # most of the frame changed: relearn the background, skip the frame
        if np.count_nonzero(mask) > 0.5 * mask.size:
            self.bg = g.copy()
            return []

        if c.color_filter == "white":
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            white = cv2.inRange(hsv, (0, 0, c.white_v_min), (180, c.white_s_max, 255))
            mask = cv2.bitwise_and(mask, white)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
            self.last_mask = mask
        elif c.color_filter == "noskin":
            ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            skin = cv2.inRange(ycc, (0, c.skin_cr[0], c.skin_cb[0]), (255, c.skin_cr[1], c.skin_cb[1]))
            skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            skin = cv2.dilate(skin, np.ones((7, 7), np.uint8))
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(skin))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            k = c.noskin_close
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            self.last_mask = mask
        if c.fill_holes:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, cnts, -1, 255, -1)
            self.last_mask = mask

        h_img, w_img = mask.shape
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        check_ghosts = c.remove_ghosts and not in_event   # every edge changes during a lamp switch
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
        """Keep only the far end (hand + object) of an arm blob entering from the left/right edge."""
        c = self.cfg
        x, y, w, h = box
        if c.arm_mode == "tip":
            return self._trim_arm_tip(cnt, box, w_img, h_img)
        at_left, at_right = x <= 2, x + w >= w_img - 2
        if at_left == at_right or w < c.arm_aspect * h or w < c.arm_min_wfrac * w_img:
            return x, y, w, h, cnt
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
        """Keep the blob pixels near the point farthest from where it touches the border."""
        c = self.cfg
        x, y, w, h = box
        pts = cnt.reshape(-1, 2)
        edge = pts[(pts[:, 0] <= 2) | (pts[:, 0] >= w_img - 3) | (pts[:, 1] <= 2) | (pts[:, 1] >= h_img - 3)]
        if len(edge) == 0:
            return x, y, w, h, cnt                   # doesn't touch the border: not an arm
        entry = edge.mean(axis=0)
        R = c.arm_tip_radius * h_img
        d = np.linalg.norm(pts - entry, axis=1)
        if d.max() < 1.3 * R:
            return x, y, w, h, cnt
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
        """Ghost = background hole left by a moved object (outline sharper in bg than live). Heal it."""
        ring = np.zeros(e_now.shape, np.uint8)
        cv2.drawContours(ring, [cnt], -1, 255, 5)
        on = ring > 0
        if e_bg[on].mean() > self.cfg.ghost_ratio * (e_now[on].mean() + 1.0):
            blob = np.zeros(e_now.shape, np.uint8)
            cv2.drawContours(blob, [cnt], -1, 255, -1)
            self.bg[blob > 0] = g[blob > 0]
            return True
        return False

    # 2. REPRESENT
    def describe(self, frame, dets):
        """Add a normalised color histogram (over the blob's pixels) to each detection."""
        c = self.cfg
        if c.color_space == "hsv":
            img, ch, rng = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), [0, 1], [0, 180, 0, 256]
        elif c.color_space == "lab":
            img, ch, rng = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB), [1, 2], [0, 256, 0, 256]
        else:  # rgb (BGR order is fine)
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

    # 2b. SPLIT MERGED BLOBS
    def split_merged_blobs(self, dets):
        """Replace a blob holding 2+ confirmed tracks with one virtual detection per track."""
        if not self.cfg.split_merged:
            return dets
        out, claimed = [], set()          # a track may be claimed by only one blob
        for d in dets:
            x, y, w, h = d["bbox"]
            inside = []
            for t in self.tracks:
                if (not t.confirmed or id(t) in claimed or t.real_hits < self.cfg.merge_min_hits
                        or t.virtual_run >= self.cfg.merge_max_frames):
                    continue
                pc = t.predicted_centroid(self.cfg.use_prediction, self.cfg.pred_horizon)
                in_blob = x <= pc[0] <= x + w and y <= pc[1] <= y + h
                if self.cfg.merge_contained and not in_blob:     # large objects: centre may fall outside, use box overlap
                    tx, ty, tw, th = t.bbox
                    ox = max(0, min(tx + tw, x + w) - max(tx, x))
                    oy = max(0, min(ty + th, y + h) - max(ty, y))
                    in_blob = ox * oy >= 0.6 * tw * th
                if in_blob:
                    if self.cfg.merge_contained:                 # another blob is closer: it came out from behind
                        dist = lambda e: np.hypot(*(pc - Track._center(e["bbox"])))
                        if min(dets, key=dist) is not d:
                            continue
                    inside.append((t, pc))
            biggest = max((t.bbox[2] * t.bbox[3] for t, _ in inside), default=0)
            already_merged = any(t.virtual_run > 0 for t, _ in inside)
            # Split only a real merge: blob bigger than one object, already merged, or a fresh merge where
            # the smaller objects move relative to the biggest (a hand piece moving with its object is not split).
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
                    if front and tw * th == biggest:      # the blob is the big object: give it the real box
                        out.append({"bbox": (x, y, w, h), "hist": t.hist.copy(), "cnt": d["cnt"],
                                    "merged": True})
                        continue
                    if self.cfg.merge_contained:          # hidden object: keep its guess inside the blob
                        t.vel *= 0.5                       # and slow it down (avoids ID swaps)
                        pc = np.array([min(max(pc[0], x + tw / 2), x + w - tw / 2),
                                       min(max(pc[1], y + th / 2), y + h - th / 2)])
                    out.append({"bbox": (int(pc[0] - tw / 2), int(pc[1] - th / 2), tw, th),
                                "hist": t.hist.copy(), "cnt": d["cnt"], "merged": True})
            else:
                out.append(d)
        return out

    # 3. ASSOCIATE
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
                g_px = gate_px + c.gate_grow * frame_w * t.misses
                if c.gate_order == "before" and dist[i, j] > g_px:
                    continue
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
        else:  # Hungarian
            rows, cols = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < BIG and cost[i, j] <= threshold]

        if c.gate_order == "after":
            pairs = [(i, j) for i, j in pairs
                     if dist[i, j] <= gate_px + c.gate_grow * frame_w * self.tracks[i].misses]

        matches = [(i, j, dh[i, j]) for i, j in pairs]
        mt, md = {i for i, _, _ in matches}, {j for _, j, _ in matches}
        return matches, [i for i in range(T) if i not in mt], [j for j in range(D) if j not in md]

    def absorb_pieces(self, dets, matches, un_d, frame_area):
        """Glue left-over blobs next to a matched blob onto it, unless another tracked object is inside."""
        c, gap, left = self.cfg, self.cfg.absorb_gap, []
        for j in un_d:
            xj, yj, wj, hj = dets[j]["bbox"]
            done = False
            def touches(k):
                xk, yk, wk, hk = dets[k]["bbox"]
                return (xk - gap <= xj + wj and xj - gap <= xk + wk and
                        yk - gap <= yj + hj and yj - gap <= yk + hk)
            if sum(touches(k) for _, k, _ in matches) >= 2:
                left.append(j)                                 # next to 2 objects: ambiguous
                continue
            for i, k, _ in matches:
                xk, yk, wk, hk = dets[k]["bbox"]
                if not (xk - gap <= xj + wj and xj - gap <= xk + wk and
                        yk - gap <= yj + hj and yj - gap <= yk + hk):
                    continue
                x0, y0 = min(xj, xk), min(yj, yk)
                x1, y1 = max(xj + wj, xk + wk), max(yj + hj, yk + hk)
                if (x1 - x0) * (y1 - y0) > c.absorb_max_frac * frame_area:
                    continue
                others = [t for n, t in enumerate(self.tracks) if t.confirmed and n != i and
                          x0 <= t.predicted_centroid(c.use_prediction, c.pred_horizon)[0] <= x1 and
                          y0 <= t.predicted_centroid(c.use_prediction, c.pred_horizon)[1] <= y1]
                if others:
                    continue                                   # another object is inside
                dets[k]["bbox"] = (x0, y0, x1 - x0, y1 - y0)
                done = True
                break
            if not done:
                left.append(j)
        return left

    def enter_merge(self, dets, matches, un_t):
        """Keep a solid track that lost its blob alive as a virtual box inside the blob it overlaps."""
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
                    continue           # only a solid object it moves towards (not a piece moving with it)
                x, y, w, h = dets[k]["bbox"]
                d = np.array([x + w / 2 - tx - tw / 2, y + h / 2 - ty - th / 2], dtype=float)
                dn = np.hypot(*d)
                if dn < 0.15 * max(tw, th) or float(d @ (t.vel - o.vel)) / dn < 0.5:
                    continue           # must be closing in from separate places
                ov = max(0, min(tx + tw, x + w) - max(tx, x)) * max(0, min(ty + th, y + h) - max(ty, y))
                if ov >= 0.3 * tw * th and (best is None or ov > best[0]):
                    best = (ov, k)
            if best is None:
                continue
            x, y, w, h = dets[best[1]]["bbox"]
            cx = min(max(tx + tw / 2, x), x + w)   # clamp only the centre: moving the whole box can push it past the other object
            cy = min(max(ty + th / 2, y), y + h)
            t.vel *= 0.5
            dets.append({"bbox": (int(cx - tw / 2), int(cy - th / 2), tw, th), "hist": t.hist.copy(),
                         "cnt": dets[best[1]]["cnt"], "merged": True})
            matches.append((i, len(dets) - 1, 0.0))
            un_t.remove(i)
        return matches, un_t

    def leave_merge(self, dets, matches, un_d, frame_w):
        """Hand a virtual track over to a new unmatched blob that looks like it (it came out)."""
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
                    continue
                h = hist_distance(t.hist, d["hist"], c.metric)
                dist = np.linalg.norm(t.centroid - Track._center(d["bbox"]))
                if h <= 0.5 and dist <= 2 * c.gate_frac * frame_w and (best is None or h < best[0]):
                    best = (h, n, i)
            if best is not None:
                h, n, i = best
                matches[n] = (i, j, h)
                taken.add(i)
                un_d.remove(j)
        return matches, un_d

    # 4. MANAGE TRACKS
    def manage(self, dets, matches, un_t, un_d):
        c = self.cfg
        tracks = list(self.tracks)    # fixed copy: re-ID may remove tracks from self.tracks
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
        alive = {id(t) for t in self.tracks}
        survivors = []
        for i in un_t:
            t = tracks[i]
            if id(t) not in alive:
                continue                              # replaced by a re-identified track
            t.misses += 1
            t.hits = 0 if not t.confirmed else t.hits
            if not t.confirmed:
                continue                              # unconfirmed + missed = noise
            if c.exit_kill and self.frame_shape is not None:
                px, py = t.predicted_centroid(c.use_prediction, c.pred_horizon)
                fh, fw = self.frame_shape
                if not (0 <= px < fw and 0 <= py < fh):
                    self.recent_lost.append((self.frame_idx, t.centroid.copy()))
                    self._remember_gone(t)
                    continue
            if c.use_retirement and t.misses > c.max_missed:
                self.recent_lost.append((self.frame_idx, t.centroid.copy()))
                self._remember_gone(t)
                continue
            survivors.append(t)
        keep = {i for i, _, _ in matches}
        self.tracks = [t for k, t in enumerate(tracks) if k in keep and id(t) in alive] + survivors
        for j in un_d:                                # unmatched real blobs start tentative tracks (capped at 30)
            if dets[j].get("merged") or len(self.tracks) >= 30:
                continue
            self.tracks.append(Track(dets[j]["bbox"], dets[j]["hist"]))
        self.recent_lost = [r for r in self.recent_lost if self.frame_idx - r[0] <= 45]
        if self.gone:
            self.gone = [g for g in self.gone if self.frame_idx - g["frame"] <= c.reid_exit_memory]

    def _covers_two(self, t):
        """True if a new track's box holds 2+ known objects (an overlap blob, not a new object)."""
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
            old = self._reidentify_reentry(t)
        if old is not None:
            t.id = old
            return
        t.id = self.next_id
        self.next_id += 1
        # proxy for an ID switch: new object right where a track was just retired
        for k, (_, last_c) in enumerate(self.recent_lost):
            if np.linalg.norm(last_c - t.start_centroid) < 120:
                self.suspected_switches += 1
                self.recent_lost.pop(k)
                break

    def _reidentify(self, t):
        """After a lamp switch, give a new track the closest old ID by hue (optionally by position)."""
        if not self.reid_pool or self.frame_idx > self.reid_until:
            return None
        in_use = {x.id for x in self.tracks if x.confirmed and x is not t and x.matched_now}
        best = min(((hist_distance(hue_hist(t.hist), h, "bhattacharyya"), i) for i, h in self.reid_pool
                    if i not in in_use), default=None)
        old_id = best[1] if best is not None and best[0] <= self.cfg.reid_max_dist else None
        if self.cfg.reid_pos_frac > 0 and self.frame_shape is not None:
            near = min(((np.linalg.norm(t.centroid - self.reid_where[i]), i) for i, _ in self.reid_pool
                        if i not in in_use and i in self.reid_where), default=None)
            if near is not None and near[0] <= self.cfg.reid_pos_frac * self.frame_shape[1]:
                old_id = near[1]                      # position beats a noisy hue in the dark
        if old_id is None:
            return None
        self.reid_pool = [(i, h) for i, h in self.reid_pool if i != old_id]
        self.tracks = [x for x in self.tracks if x.id != old_id]
        return old_id

    # RE-ENTRY RE-ID (bonus)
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
        """Compare sizes only on the sides the picture edge does not cut."""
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
        """Give a re-entering object its old ID if the colour is close, unambiguous and the size fits."""
        c = self.cfg
        cands = list(self.gone)
        for o in self.tracks:                          # lost a moment ago, not yet retired
            if o is not t and o.misses > 0 and not o.matched_now and self._left_picture(o):
                cands.append(self._fingerprint(o))
        in_use = {x.id for x in self.tracks if x.confirmed and x is not t and x.matched_now}
        cands = [g for g in cands if g["id"] not in in_use]
        if not cands:
            self.reid_note = ("NEW ID: no remembered object (it must leave through the picture EDGE "
                              f"after being followed {c.reid_exit_min_hits}+ frames)")
            return None
        if c.reid_exit_cue == "position":              # naive baseline: nearest exit point
            best = min(cands, key=lambda g: np.linalg.norm(g["where"] - t.start_centroid))
        else:
            scored = sorted((hist_distance(t.hist, g["hist"], c.metric), k) for k, g in enumerate(cands))
            d0, k0 = scored[0]
            gid = cands[k0]["id"]
            if d0 > c.reid_exit_max_dist:
                self.reid_note = (f"NEW ID: colors too different from old ID {gid} "
                                  f"(distance {d0:.2f} > {c.reid_exit_max_dist})")
                return None
            if len(scored) > 1 and scored[1][0] - d0 < c.reid_exit_margin:
                self.reid_note = f"NEW ID: two old objects fit equally well ({d0:.2f} vs {scored[1][0]:.2f})"
                return None                            # ambiguous: don't guess
            best = cands[k0]
            if not self._size_ok(t, best["wh"]):
                self.reid_note = (f"NEW ID: colors match old ID {gid} ({d0:.2f}) but the size does not "
                                  f"(now {int(t.bbox[2])}x{int(t.bbox[3])}, before "
                                  f"{int(best['wh'][0])}x{int(best['wh'][1])})")
                return None                            # same colours, wrong size
            self.reid_note = f"OLD ID {gid} given back (color distance {d0:.2f})"
        old_id = best["id"]
        self.gone = [g for g in self.gone if g["id"] != old_id]
        self.tracks = [x for x in self.tracks if x.id != old_id]
        self.reentry_reids += 1
        return old_id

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
