"""
tune_merge.py - try several merge-splitting settings on Scenarios 2 and 3 in one go (~5 minutes).

  python tune_merge.py
Prints a table (also saved to results/merge_grid.md). Pick the row with the best balance,
then type those two numbers into tracker.py (merge_min_hits, merge_max_frames).
"""
import argparse
from pathlib import Path

from evaluate_tracking import evaluate, load_gt
from tracker import Config, clip_paths, run_video

ap = argparse.ArgumentParser()
ap.add_argument("--clips", default="clips")
ap.add_argument("--scenarios", type=int, nargs="+", default=[2, 3])
a = ap.parse_args()

# (label, overrides): "off" = no splitting at all
GRID = [("splitting OFF", {"split_merged": False})] + [
    (f"min_hits={h}, max_frames={m}", {"merge_min_hits": h, "merge_max_frames": m})
    for h in (5, 15) for m in (45, 150, 400)]

rows, per = [], {}
for label, over in GRID:
    scores = []
    for s in a.scenarios:
        video, gt = clip_paths(s, a.clips)
        r = run_video(video, Config().but(**over))
        m = evaluate(r, load_gt(gt))
        scores.append((m["tracking_score"], m["id_switches"], r["stats"]["unique_seen"]))
    mean = sum(x[0] for x in scores) / len(scores)
    cells = " | ".join(f"{x[0]:.3f} | {x[1]} | {x[2]}" for x in scores)
    rows.append(f"| {label} | {cells} | **{mean:.3f}** |")
    print(rows[-1], flush=True)

head = "| Setting | " + " | ".join(f"Scn {s:02d} score | switches | unique IDs" for s in a.scenarios) + " | Mean score |\n"
head += "|---|" + "---|" * (3 * len(a.scenarios) + 1) + "\n"
text = head + "\n".join(rows) + "\n"
Path("results").mkdir(exist_ok=True)
Path("results/merge_grid.md").write_text(text)
print("\n" + text + "\nSaved results/merge_grid.md")
