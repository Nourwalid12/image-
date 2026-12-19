"""
run_reentry_test.py - BONUS (re-identification): does an object that LEAVES the picture and comes back
get its OLD ID back, and does a NEW object still get a NEW ID?

  python make_reentry_clips.py        (once: builds clips/reentry_*.mp4 + .gt.json)
  python run_reentry_test.py          -> results/reentry_test.md + results/reentry_test.png
                                         + results/reentry_scenarios.md (the 6 scored clips with re-ID on)

For every clip and variant it reports the usual scores plus:
  back with old ID : how many of the objects that come back get the SAME ID they had before they left
  wrong old ID     : how many objects get an old ID that belonged to a DIFFERENT object (the dangerous
                     error: a new object, or the other mug, takes someone else's identity)
  unique IDs       : IDs handed out in the whole clip (ideal = number of different objects)
"""
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_tracking import evaluate, iou, load_gt, IOU_THRESHOLD
from tracker import (LONG_OCCLUSION, REENTRY_REID, SCENARIOS, Config, clip_paths, config_for,
                     run_video)

CLIPS = ["reentry_gap030", "reentry_gap090", "reentry_gap180", "reentry_gap300",
         "reentry_newobject", "reentry_newbottle", "reentry_lookalike"]
VARIANTS = {
    "A. scored config (no re-ID)":                     {},
    "B. re-ID by position (nearest exit point)":      {**REENTRY_REID, "reid_exit_cue": "position"},
    "C. re-ID by color only (no size check, no margin)": {**REENTRY_REID, "reid_exit_size": 0,
                                                          "reid_exit_margin": 0},
    "D. FULL: color + margin + size check":           REENTRY_REID,
    "E. D + long-occlusion bonus on too":             {**REENTRY_REID, **LONG_OCCLUSION},
}


def matched_ids(pred, gt):
    """gt_id -> list of (frame, predicted ID or None) over the labelled frames."""
    seq = {}
    for f in sorted(gt):
        preds = pred["frames"].get(str(f), [])
        for g in gt[f]:
            best = max(preds, key=lambda p: iou(g["bbox"], p["bbox"]), default=None)
            pid = best["id"] if best and iou(g["bbox"], best["bbox"]) >= IOU_THRESHOLD else None
            seq.setdefault(g["gt_id"], []).append((f, pid))
    return seq


def reentry_check(pred, gt, phase2_start):
    """(back_with_old_id, objects_that_came_back, wrong_old_id)."""
    seq = matched_ids(pred, gt)
    owner_p1 = {}                                     # predicted ID -> gt object it followed in phase 1
    for gid, s in seq.items():
        for f, pid in s:
            if pid is not None and f < phase2_start:
                owner_p1.setdefault(pid, Counter())[gid] += 1
    owner_p1 = {pid: c.most_common(1)[0][0] for pid, c in owner_p1.items()}
    kept = back = wrong = 0
    for gid, s in seq.items():
        p1 = Counter(pid for f, pid in s if f < phase2_start and pid is not None)
        p2 = Counter(pid for f, pid in s if f >= phase2_start and pid is not None)
        if not p2:
            continue
        main2 = p2.most_common(1)[0][0]               # the ID it carries after coming (back) in
        if p1:
            back += 1
            kept += main2 == p1.most_common(1)[0][0]
        if main2 in owner_p1 and owner_p1[main2] != gid:
            wrong += 1                                # it took ANOTHER object's old ID
    return kept, back, wrong


def run_clip(args):
    name, vname, kw = args
    gt_path = Path(f"clips/{name}.gt.json")
    meta = json.loads(gt_path.read_text())
    pred = run_video(Path(f"clips/{name}.mp4"), Config().but(**kw))
    s = evaluate(pred, load_gt(gt_path))
    k, n, wrong = reentry_check(pred, load_gt(gt_path), meta["phase2_start"])
    ideal = len({g["gt_id"] for objs in meta["frames"].values() for g in objs})
    return (name, vname, s, k, n, wrong, pred["stats"]["unique_seen"], ideal, meta["gap_frames"])


def run_scenario(args):
    n, vname, kw = args
    v, g = clip_paths(n)
    pred = run_video(v, config_for(n).but(**kw))
    return n, vname, evaluate(pred, load_gt(g)), pred["stats"]["unique_seen"], pred["stats"]["reentry_reids"]


def main():
    for name in CLIPS:
        if not Path(f"clips/{name}.mp4").exists():
            raise SystemExit("run make_reentry_clips.py first")
    jobs = [(name, v, kw) for name in CLIPS for v, kw in VARIANTS.items()]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run_clip, jobs))
        scen = list(ex.map(run_scenario, [(n, v, kw) for n in SCENARIOS for v, kw in
                                          (("off (scored)", {}), ("re-ID on", REENTRY_REID))]))
    for name, v, s, k, n, wrong, u, ideal, gap in rows:
        print(f"{name:18s} {v:50s} score {s['tracking_score']:.3f}  switches {s['id_switches']}  "
              f"back {k}/{n}  wrong {wrong}  IDs {u}/{ideal}")

    lines = ["### Re-entry test (bonus: re-identification)", "",
             "Objects leave the picture and come back from the OPPOSITE side, on the other lane, 10 % bigger "
             "and 8 % darker (`make_reentry_clips.py`). Ground truth keeps the same gt_id for a returning "
             "object. Ideal: every returning object back with its old ID, 0 wrong old IDs, unique IDs = "
             "number of different objects.", "",
             "| Clip | Out of picture | Variant | Tracking Score | Coverage | ID consistency | Completeness "
             "| ID switches | Back with old ID | Wrong old ID | Unique IDs (ideal) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v, s, k, n, wrong, u, ideal, gap in rows:
        lines.append(f"| {name} | {gap / 30:.0f} s | {v} | {s['tracking_score']:.3f} | "
                     f"{s['detection_coverage']:.3f} | {s['id_consistency']:.3f} | "
                     f"{s['track_completeness']:.3f} | {s['id_switches']} | {k}/{n} | {wrong} | {u} ({ideal}) |")
    Path("results").mkdir(exist_ok=True)
    Path("results/reentry_test.md").write_text("\n".join(lines) + "\n")

    sl = ["### The 6 scored scenarios with re-entry re-ID off (scored) and on", "",
          "| Scenario | Setting | Tracking Score | Coverage | ID consistency | Completeness | ID switches "
          "| Unique IDs | Old IDs given back |", "|---|---|---|---|---|---|---|---|---|"]
    for v in ("off (scored)", "re-ID on"):
        rs = [r for r in scen if r[1] == v]
        for n, _, s, u, re in rs:
            sl.append(f"| {n:02d} {SCENARIOS[n]} | {v} | {s['tracking_score']:.3f} | {s['detection_coverage']:.3f} "
                      f"| {s['id_consistency']:.3f} | {s['track_completeness']:.3f} | {s['id_switches']} | {u} | {re} |")
        sl.append(f"| **mean** | {v} | **{sum(r[2]['tracking_score'] for r in rs) / len(rs):.3f}** | | | | | | |")
    Path("results/reentry_scenarios.md").write_text("\n".join(sl) + "\n")
    print("\n".join(sl))

    gaps = [r for r in CLIPS if r.startswith("reentry_gap")]
    plt.figure(figsize=(7.5, 4))
    for v in VARIANTS:
        ys = [next(r[3] / r[4] for r in rows if r[0] == c and r[1] == v) for c in gaps]
        xs = [next(r[8] / 30 for r in rows if r[0] == c and r[1] == v) for c in gaps]
        plt.plot(xs, ys, marker="o", label=v)
    plt.xlabel("time out of the picture (s)")
    plt.ylabel("share of returning objects that get their old ID")
    plt.ylim(-0.05, 1.05)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("results/reentry_test.png", dpi=120)
    print("\nSaved results/reentry_test.md, results/reentry_scenarios.md and results/reentry_test.png")


if __name__ == "__main__":
    main()
