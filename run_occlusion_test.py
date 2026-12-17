"""
run_occlusion_test.py - BONUS (motion prediction): does the tracker keep each object's ID through
occlusions LONGER than scenario 03's?

  python make_occlusion_clips.py        (once: builds clips/occlusion_XXXf.mp4 + .gt.json)
  python run_occlusion_test.py          -> results/occlusion_test.md + results/occlusion_test.png

For every clip (hidden for 10 / 30 / 60 / 90 / 120 frames = 0.3 .. 4 s) and every variant below it
reports the usual scores plus "kept": how many of the 2 mugs come out from behind the pillar with
the SAME ID they went in with.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_tracking import evaluate, iou, load_gt, IOU_THRESHOLD
from tracker import Config, run_video

HIDDEN = [10, 30, 60, 90, 120]
LONG = dict(max_missed=200)                                   # remember a lost track for 6.7 s
GROW = dict(gate_grow=0.004)                                  # gate +0.4 % of the width per unseen frame
PRED = dict(pred_horizon=1000)                                # keep moving the guess for the whole gap
VARIANTS = {
    "A. scored config (predict <= 10 f, forget after 30 f)": Config(),
    "B. long memory, NO prediction":                         Config(**LONG, use_prediction=False),
    "C. long memory, NO prediction, growing gate":           Config(**LONG, **GROW, use_prediction=False),
    "D. long memory + prediction (centre velocity)":         Config(**LONG, **PRED),
    "E. D + edge velocity":                                  Config(**LONG, **PRED, vel_guard=True),
    "F. D + growing gate (no edge velocity)":                Config(**LONG, **PRED, **GROW),
    "G. FULL: D + edge velocity + growing gate + exit kill": Config(**LONG, **PRED, **GROW, vel_guard=True,
                                                                    exit_kill=True),
}


def kept_through(pred, gt):
    """For each GT object: the predicted ID matched just BEFORE it disappears behind the pillar and
    just AFTER it comes out. Returns (kept, total)."""
    seq = {}
    for f in sorted(gt):
        preds = pred["frames"].get(str(f), [])
        for g in gt[f]:
            best = max(preds, key=lambda p: iou(g["bbox"], p["bbox"]), default=None)
            pid = best["id"] if best and iou(g["bbox"], best["bbox"]) >= IOU_THRESHOLD else None
            seq.setdefault(g["gt_id"], []).append((f, pid))
    kept = total = unseen = 0
    for gid, s in seq.items():
        frames = [f for f, _ in s]
        gaps = [(frames[k + 1] - frames[k], k) for k in range(len(frames) - 1)]
        if not gaps:
            continue
        _, k = max(gaps)                                  # the hidden stretch = the longest gap
        before = next((p for _, p in reversed(s[:k + 1]) if p is not None), None)
        after = next((p for _, p in s[k + 1:] if p is not None), None)
        total += 1
        if before is not None and before == after:
            kept += 1
            seen = [int(f) for f, objs in pred["frames"].items() if any(o["id"] == before for o in objs)]
            seen.sort()
            unseen = max(max(b - a for a, b in zip(seen, seen[1:])) - 1, unseen)
    return kept, total, unseen


def main():
    rows, curves = [], {v: [] for v in VARIANTS}
    for h in HIDDEN:
        video, gt_path = Path(f"clips/occlusion_{h:03d}f.mp4"), Path(f"clips/occlusion_{h:03d}f.gt.json")
        if not video.exists():
            raise SystemExit("run make_occlusion_clips.py first")
        gt = load_gt(gt_path)
        for name, cfg in VARIANTS.items():
            pred = run_video(video, cfg)
            s = evaluate(pred, gt)
            k, n, gap = kept_through(pred, gt)
            rows.append((h, name, s, k, n, pred["stats"]["unique_seen"], gap))
            curves[name].append(k / n if n else 0)
            print(f"{h:4d}f  {name:45s} score {s['tracking_score']:.3f}  switches {s['id_switches']}  "
                  f"kept {k}/{n}  IDs {pred['stats']['unique_seen']}  unseen {gap}", flush=True)

    lines = ["### Long-occlusion test (bonus: motion prediction)", "",
             "Two mugs cross the picture in opposite directions at 2 px/frame and pass behind a pillar at the "
             "same time (they also cross each other while hidden). Only the pillar width changes, so only the "
             "hidden time changes. Scenario 03's overlaps last about 10 frames. 2 objects per clip, so the "
             "ideal is kept 2/2, 0 ID switches and 2 unique IDs.", "",
             "| Hidden | Variant | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Kept ID through occlusion | Unique IDs | Frames the kept track was unseen |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for h, name, s, k, n, u, gap in rows:
        lines.append(f"| {h} f ({h / 30:.1f} s) | {name} | {s['tracking_score']:.3f} | {s['detection_coverage']:.3f} | "
                     f"{s['id_consistency']:.3f} | {s['track_completeness']:.3f} | {s['id_switches']} | {k}/{n} | {u} | {gap if k else '-'} |")
    Path("results").mkdir(exist_ok=True)
    Path("results/occlusion_test.md").write_text("\n".join(lines) + "\n")

    plt.figure(figsize=(7, 4))
    for name, ys in curves.items():
        plt.plot([h / 30 for h in HIDDEN], ys, marker="o", label=name)
    plt.axvline(10 / 30, color="grey", ls=":", lw=1)
    plt.text(10 / 30 + 0.05, 0.05, "scenario 03", color="grey")
    plt.xlabel("time hidden behind the pillar (s)")
    plt.ylabel("share of objects that keep their ID")
    plt.ylim(-0.05, 1.05)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("results/occlusion_test.png", dpi=120)
    print("\nSaved results/occlusion_test.md and results/occlusion_test.png")


if __name__ == "__main__":
    main()
