"""
make_occlusion_clips.py - BONUS (motion prediction): build LONG-OCCLUSION test clips with exact
ground truth.

Scenario 03 only has short overlaps (the two objects cover each other for a few frames). To test
occlusions of 1-4 SECONDS in a controlled way, this script composes clips from real footage:
  * background  = an empty frame of the wall (scenario 05, first frame)
  * occluder    = the wooden picture frame from scenario 04, stretched into a tall "pillar" that
                  stands in the middle of the picture from the first frame on (so it is background)
  * objects     = the pink and the purple mug cut out of scenario 03
Two mugs cross the picture in opposite directions at a steady speed and BOTH pass behind the
pillar at the same time (so they also cross each other while hidden). Only the pillar width changes
between clips, so the hidden time is the only thing that changes:
    hidden frames = (pillar width - mug width) / speed
Ground truth is exact (we know where we put each mug): the visible part of each mug, every 5th
frame; a mug that is fully (or mostly, < 40 % visible) hidden is not labelled.

  python make_occlusion_clips.py            -> clips/occlusion_XXf.mp4 + .gt.json for 10..120 frames
Needs: clips/scenario_03_crossing.mp4, clips/scenario_04_lighting.mp4, clips/scenario_05_revolving.mp4
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

FPS = 30
SPEED = 2.0                     # px per frame (60 px/s, a slow, steady hand)
HIDDEN = [10, 30, 60, 90, 120]  # frames fully hidden (scenario 03's overlaps are about 10)
GT_STEP = 5


def grab(path, t):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read {path}")
    return f


def cut_sprite(img, rect, drop_skin):
    """Cut one object out of a frame with GrabCut -> BGRA sprite."""
    m = np.zeros(img.shape[:2], np.uint8)
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, m, rect, bg, fg, 8, cv2.GC_INIT_WITH_RECT)
    a = np.where((m == 1) | (m == 3), 255, 0).astype(np.uint8)
    if drop_skin:                                    # remove the hand holding it
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        a[cv2.inRange(ycc, (0, 135, 80), (255, 175, 127)) > 0] = 0
    a = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(a)
    a = np.where(lab == 1 + np.argmax(st[1:, 4]), 255, 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(a)
    return np.dstack([img[y:y + h, x:x + w], a[y:y + h, x:x + w]])


def paste(frame, sprite, x, y):
    """Alpha-paste sprite with its top-left corner at (x, y); returns the pasted mask."""
    H, W = frame.shape[:2]
    h, w = sprite.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    mask = np.zeros((H, W), np.uint8)
    if x1 <= x0 or y1 <= y0:
        return mask
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    al = s[..., 3:4].astype(np.float32) / 255
    frame[y0:y1, x0:x1] = (al * s[..., :3] + (1 - al) * frame[y0:y1, x0:x1]).astype(np.uint8)
    mask[y0:y1, x0:x1] = s[..., 3]
    return mask


def make_clip(hidden, clip_dir, bg, pillar_src, mugs, seed=0):
    rng = np.random.default_rng(seed)
    H, W = bg.shape[:2]
    mug_w = max(m.shape[1] for m in mugs)
    pw = int(round(mug_w + SPEED * hidden))         # pillar width that hides a mug for `hidden` frames
    px0 = (W - pw) // 2
    pillar = cv2.resize(pillar_src, (pw, 330))
    pillar_mask = np.zeros((H, W), bool)
    pillar_mask[20:350, px0:px0 + pw] = True
    # mug A: left -> right at y=60, mug B: right -> left at y=200; both reach the middle together
    travel = W / 2 + mug_w                           # from just outside the edge to the centre
    n_frames = int(30 + 2 * travel / SPEED) + 30     # 1 s of empty wall first (background learning)
    out = clip_dir / f"occlusion_{hidden:03d}f.mp4"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    gt = {}
    for f in range(n_frames):
        frame = bg.copy()
        boxes = []
        t = f - 30
        for gid, (spr, y0, sign) in enumerate([(mugs[0], 60, +1), (mugs[1], 200, -1)], start=1):
            h, w = spr.shape[:2]
            cx = (-w / 2 + SPEED * t) if sign > 0 else (W + w / 2 - SPEED * t)
            cy = y0 + 4 * np.sin(f / 9.0 + gid)      # a little hand wobble
            m = paste(frame, spr, int(cx - w / 2), int(cy))
            full = np.count_nonzero(m)
            m[pillar_mask] = 0                       # the part behind the pillar is hidden
            vis = np.count_nonzero(m)
            if full and vis >= 0.4 * spr[..., 3].astype(bool).sum() and t >= 0:
                x, y, bw, bh = cv2.boundingRect(m)
                boxes.append({"gt_id": gid, "bbox": [int(x), int(y), int(bw), int(bh)]})
        frame[20:350, px0:px0 + pw] = pillar            # pillar drawn in front of the mugs
        noise = rng.normal(0, 2.5, frame.shape)           # webcam sensor noise
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        vw.write(frame)
        if f % GT_STEP == 0:
            gt[str(f)] = boxes
    vw.release()
    gt_path = out.with_suffix(".gt.json")
    gt_path.write_text(json.dumps({"video": out.name, "frame_step": GT_STEP, "frames": gt,
                                   "hidden_frames": hidden, "pillar_px": [px0, px0 + pw]}))
    return out, gt_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    a = ap.parse_args()
    cd = Path(a.clips)
    bg = grab(cd / "scenario_05_revolving.mp4", 0.5)
    pillar_src = grab(cd / "scenario_04_lighting.mp4", 0.5)[112:345, 375:570]   # wooden picture frame
    s3 = grab(cd / "scenario_03_crossing.mp4", 2.0)
    mugs = [cut_sprite(s3, (262, 236, 112, 128), False),     # pink mug
            cut_sprite(s3, (445, 185, 95, 115), True)]       # purple mug
    for hidden in HIDDEN:
        v, g = make_clip(hidden, cd, bg, pillar_src, mugs)
        print(f"{v}  ({hidden} frames = {hidden / FPS:.1f} s hidden)")


if __name__ == "__main__":
    main()
