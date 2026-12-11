"""
diagnose.py - find out WHERE and WHY the tracker misses your labelled objects.

  python diagnose.py --scenario 3

Prints a short summary and saves  results/diagnose_scenario_03.png : a picture of up to 12 frames
where a labelled object (GREEN box = your label) had no matching program box (RED box = tracker).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from evaluate_tracking import IOU_THRESHOLD, iou, load_gt
from tracker import SCENARIOS, Config, clip_paths, run_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, required=True, choices=SCENARIOS)
    ap.add_argument("--clips", default="clips")
    a = ap.parse_args()
    video, gt_path = clip_paths(a.scenario, a.clips)
    gt = load_gt(gt_path)
    res = run_video(video, Config())

    bad, kinds = [], {"no tracker box at all": 0, "fewer tracker boxes than labels (merged/missed)": 0,
                      "same number of boxes but wrong place/size": 0}
    for f in sorted(gt):
        preds = res["frames"].get(str(f), [])
        misses = [g for g in gt[f] if max([iou(g["bbox"], p["bbox"]) for p in preds], default=0) < IOU_THRESHOLD]
        if not misses:
            continue
        bad.append(f)
        if not preds:
            kinds["no tracker box at all"] += 1
        elif len(preds) < len(gt[f]):
            kinds["fewer tracker boxes than labels (merged/missed)"] += 1
        else:
            kinds["same number of boxes but wrong place/size"] += 1

    print(f"\nScenario {a.scenario}: {len(bad)} of {len(gt)} labelled frames have a missed object.")
    for k, v in kinds.items():
        print(f"  {v:3d} frames: {k}")
    if not bad:
        print("Nothing to show: every labelled object was found.")
        return

    pick = [bad[i] for i in np.linspace(0, len(bad) - 1, min(12, len(bad))).astype(int)]
    cap, idx, shots = cv2.VideoCapture(str(video)), 0, []
    while len(shots) < len(pick):
        ok, frame = cap.read()
        if not ok:
            break
        if idx in pick:
            for g in gt[idx]:
                x, y, w, h = g["bbox"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
            for p in res["frames"].get(str(idx), []):
                x, y, w, h = p["bbox"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(frame, f"ID {p['id']}", (x + 4, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"frame {idx}  labels={len(gt[idx])}  tracker={len(res['frames'].get(str(idx), []))}",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            shots.append(cv2.resize(frame, (427, 320)))
        idx += 1
    cap.release()
    while len(shots) % 3:
        shots.append(np.zeros_like(shots[0]))
    sheet = np.vstack([np.hstack(shots[i:i + 3]) for i in range(0, len(shots), 3)])
    out = Path("results") / f"diagnose_scenario_{a.scenario:02d}.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), sheet)
    print(f"\nSaved {out.resolve()}\nGREEN = your labels, RED = tracker. Send me that picture.")


if __name__ == "__main__":
    main()
