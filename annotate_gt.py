"""
annotate_gt.py - hand-label ground-truth boxes + IDs on every Nth frame of a clip.

  python annotate_gt.py --scenario 1            (labels every 10th frame)
  python annotate_gt.py --video my_clip.mp4 --step 10

Controls (click the image window first):
  1-9        choose the object ID you are about to draw (same object = same number all clip long!)
  mouse drag draw a box for the chosen ID
  right-click delete the box under the cursor
  u          undo last box        x  clear all boxes on this frame
  c          copy boxes from the previous labelled frame (then fix them)
  SPACE / d  save + next frame    a  previous frame
  q          save and quit        (re-running resumes where you left off)
Frames with no objects are fine: just press SPACE without drawing.
"""
import argparse
import json
from pathlib import Path

import cv2

from tracker import SCENARIOS, clip_paths

state = {"boxes": [], "cur_id": 1, "drag": None, "mouse": (0, 0)}


def on_mouse(event, x, y, flags, _):
    state["mouse"] = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        state["drag"] = (x, y)
    elif event == cv2.EVENT_LBUTTONUP and state["drag"]:
        x0, y0 = state["drag"]
        state["drag"] = None
        bx, by, bw, bh = min(x0, x), min(y0, y), abs(x - x0), abs(y - y0)
        if bw > 5 and bh > 5:
            state["boxes"].append({"gt_id": state["cur_id"], "bbox": [bx, by, bw, bh]})
    elif event == cv2.EVENT_RBUTTONDOWN:
        for b in reversed(state["boxes"]):
            bx, by, bw, bh = b["bbox"]
            if bx <= x <= bx + bw and by <= y <= by + bh:
                state["boxes"].remove(b)
                break


def load_frames(video, step):
    cap = cv2.VideoCapture(str(video))
    frames, i = {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames[i] = f
        i += 1
    cap.release()
    return frames, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, choices=SCENARIOS)
    ap.add_argument("--video")
    ap.add_argument("--step", type=int, default=10)
    a = ap.parse_args()
    if a.scenario:
        video, gt_path = clip_paths(a.scenario)
    elif a.video:
        video = Path(a.video)
        gt_path = video.with_suffix(".gt.json")
    else:
        raise SystemExit("give --scenario N or --video PATH")

    frames, total = load_frames(video, a.step)
    keys = sorted(frames)
    labels = {}
    if gt_path.exists():                                    # resume
        labels = {int(k): v for k, v in json.loads(gt_path.read_text())["frames"].items()}
        print(f"Resuming: {len(labels)} frames already labelled")

    def save():
        gt_path.write_text(json.dumps({"video": str(video), "frame_step": a.step,
                                       "frames": {str(k): v for k, v in sorted(labels.items())}}, indent=1))
        print(f"saved {gt_path} ({len(labels)}/{len(keys)} frames labelled)")

    cv2.namedWindow("annotate")
    cv2.setMouseCallback("annotate", on_mouse)
    pos = next((n for n, k in enumerate(keys) if k not in labels), 0)   # first unlabelled frame
    state["boxes"] = [dict(b) for b in labels.get(keys[pos], [])]

    while True:
        img = frames[keys[pos]].copy()
        for b in state["boxes"]:
            x, y, w, h = b["bbox"]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, f"GT {b['gt_id']}", (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if state["drag"]:
            cv2.rectangle(img, state["drag"], state["mouse"], (0, 200, 255), 1)
        cv2.putText(img, f"frame {keys[pos]} ({pos + 1}/{len(keys)})   drawing ID: {state['cur_id']}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("annotate", img)
        k = cv2.waitKey(20) & 0xFF
        if k == 255:
            continue
        if ord("1") <= k <= ord("9"):
            state["cur_id"] = k - ord("0")
        elif k == ord("u") and state["boxes"]:
            state["boxes"].pop()
        elif k == ord("x"):
            state["boxes"] = []
        elif k == ord("c") and pos > 0 and keys[pos - 1] in labels:
            state["boxes"] = [dict(b) for b in labels[keys[pos - 1]]]
        elif k in (32, ord("d"), ord("a")):
            labels[keys[pos]] = [dict(b) for b in state["boxes"]]   # save this frame
            pos = min(pos + 1, len(keys) - 1) if k != ord("a") else max(pos - 1, 0)
            state["boxes"] = [dict(b) for b in labels.get(keys[pos], [])]
            save()
        elif k == ord("q"):
            labels[keys[pos]] = [dict(b) for b in state["boxes"]]
            save()
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
