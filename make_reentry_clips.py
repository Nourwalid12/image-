"""make_reentry_clips.py - BONUS: build re-entry test clips with exact ground truth.

Two mugs walk out of the picture, then come back from the OPPOSITE side on the other lane
(so the nearest exit point gives the wrong ID; only appearance can tell), 10 % bigger and
8 % darker. Variants: gap of 1/3/6/10 s, or a NEW object (notebook, bottle, same-colour
"vase") comes in instead. gt_id stays the same when an object returns.

  python make_reentry_clips.py   -> clips/reentry_*.mp4 + .gt.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from make_occlusion_clips import FPS, cut_sprite, grab, paste

SPEED = 3.0                 # px per frame (90 px/s)
GT_STEP = 5
LANES = (30, 225)
BACK_SCALE, BACK_GAIN = 1.10, 0.92   # coming back: a bit closer to the camera and a bit darker
CLIPS = {                   # name: (gap in frames, who comes back in phase 2)
    "reentry_gap030": (30, ("pink", "purple")),
    "reentry_gap090": (90, ("pink", "purple")),
    "reentry_gap180": (180, ("pink", "purple")),
    "reentry_gap300": (300, ("pink", "purple")),
    "reentry_newobject": (90, ("pink", "book")),
    "reentry_newbottle": (90, ("pink", "bottle")),
    "reentry_lookalike": (90, ("pink", "vase")),
}
GT_IDS = {"pink": 1, "purple": 2, "book": 3, "bottle": 4, "vase": 5}


def grab_frame(path, idx):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read {path}")
    return f


def rect_sprite(img, x, y, w, h):
    """A plain rectangular cut-out (flat objects: GrabCut mixes them up with the hand)."""
    return np.dstack([img[y:y + h, x:x + w], np.full((h, w), 255, np.uint8)])


def scaled(sprite, k, gain=1.0):
    s = cv2.resize(sprite, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
    s[..., :3] = np.clip(s[..., :3].astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return s


def load_sprites(cd):
    s3 = grab(cd / "scenario_03_crossing.mp4", 2.0)
    mugs = {"pink": cut_sprite(s3, (262, 236, 112, 128), False),
            "purple": cut_sprite(s3, (445, 185, 95, 115), True)}
    # red notebook (scenario 04): a hand covers its left half, so take the clean right half and mirror it
    s4 = grab_frame(cd / "scenario_04_lighting.mp4", 100)
    half = rect_sprite(s4, 205, 95, 72, 162)
    book = np.hstack([half[:, ::-1], half])
    s5 = grab_frame(cd / "scenario_05_revolving.mp4", 200)
    bottle = scaled(rect_sprite(s5, 346, 240, 48, 128), 1.4)
    p = mugs["purple"]
    vase = cv2.resize(p, (p.shape[1], 2 * p.shape[0]), interpolation=cv2.INTER_LINEAR)
    return {**mugs, "book": scaled(book, 0.8), "bottle": bottle, "vase": vase}


def make_clip(name, gap, back, clip_dir, bg, sprites, seed=0):
    rng = np.random.default_rng(seed)
    H, W = bg.shape[:2]
    # (name, sprite, lane top, direction, first frame) for every pass across the picture
    out_sprites = [("pink", sprites["pink"], LANES[0], +1), ("purple", sprites["purple"], LANES[1], -1)]
    cross = lambda spr: int((W + spr.shape[1]) / SPEED) + 2
    t1 = 30
    p1_len = max(cross(s) for _, s, _, _ in out_sprites)
    t2 = t1 + p1_len + gap
    back_sprites = []
    for who in back:                         # come back from the OPPOSITE side, on the OTHER lane
        spr = scaled(sprites[who], BACK_SCALE, BACK_GAIN) if who in ("pink", "purple") else sprites[who]
        if who == "pink":
            back_sprites.append((who, spr, LANES[1], +1))
        else:
            back_sprites.append((who, spr, LANES[0], -1))
    p2_len = max(cross(s) for _, s, _, _ in back_sprites)
    n_frames = t2 + p2_len + 15
    passes = [(w, s, y, d, t1) for w, s, y, d in out_sprites] + [(w, s, y, d, t2) for w, s, y, d in back_sprites]

    out = clip_dir / f"{name}.mp4"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    gt = {}
    for f in range(n_frames):
        frame = bg.copy()
        boxes = []
        for who, spr, y0, sign, start in passes:
            t = f - start
            h, w = spr.shape[:2]
            if t < 0 or t > cross(spr):
                continue
            left = (-w + SPEED * t) if sign > 0 else (W - SPEED * t)
            top = y0 + 4 * np.sin(f / 9.0 + GT_IDS[who])
            m = paste(frame, spr, int(left), int(top))
            vis = np.count_nonzero(m)
            if vis and vis >= 0.4 * np.count_nonzero(spr[..., 3]):
                x, y, bw, bh = cv2.boundingRect(m)
                boxes.append({"gt_id": GT_IDS[who], "bbox": [int(x), int(y), int(bw), int(bh)]})
        noise = rng.normal(0, 2.5, frame.shape)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        vw.write(frame)
        if f % GT_STEP == 0:
            gt[str(f)] = boxes
    vw.release()
    gt_path = out.with_suffix(".gt.json")
    gt_path.write_text(json.dumps({"video": out.name, "frame_step": GT_STEP, "frames": gt,
                                   "gap_frames": gap, "phase2_start": t2, "comes_back": list(back)}))
    return out, gt_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="clips")
    a = ap.parse_args()
    cd = Path(a.clips)
    bg = grab(cd / "scenario_05_revolving.mp4", 0.5)
    sprites = load_sprites(cd)
    for name, (gap, back) in CLIPS.items():
        v, _ = make_clip(name, gap, back, cd, bg, sprites)
        print(f"{v}  (out of the picture for {gap} frames = {gap / FPS:.1f} s, back: {', '.join(back)})")


if __name__ == "__main__":
    main()
