"""
run_ablation.py - score all 6 scenarios and run the four ablation parts.

  python run_ablation.py baseline     -> results/per_scenario.md  (table for report.md)
  python run_ablation.py ablation     -> results/ablation_*.md, sweep_*.png, ablation_all.csv
  python run_ablation.py all          -> both
Options:  --clips clips   --weights 1 1 1   --scenarios 1 2 3   (limit which clips are used)

Needs clips/scenario_0N_*.mp4 and the matching .gt.json from annotate_gt.py.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_tracking import evaluate, load_gt
from tracker import SCENARIOS, Config, clip_paths, config_for, run_video

OUT = Path("results")

# --------------------------------------------------------------------------
# The experiments. Format: (label, config overrides, scenarios it should hurt)
# --------------------------------------------------------------------------
LEAVE_ONE_OUT = [
    ("no background subtraction (frame-diff only)", {"bg_method": "framediff"}, [1, 3]),
    # frame-to-frame change at 30 fps is only ~10-25 grey levels, below diff_thresh=25, so the plain
    # frame-diff run sees nothing; this second row gives frame-diff a fair, lower threshold
    ("frame-diff only, threshold lowered to 10", {"bg_method": "framediff", "diff_thresh": 10}, [1, 3]),
    ("no histogram matching (centroid only)", {"use_hist": False}, [2, 3]),
    ("no track retirement", {"use_retirement": False}, [3, 5]),
    ("no lighting compensation", {"compensate_lighting": False}, [4]),
    ("no merged-blob splitting", {"split_merged": False}, [3]),
    ("no fast re-learn after lamp switch", {"light_event_frames": 0}, [4]),
    ("no ghost removal", {"remove_ghosts": False}, [4, 6]),
    ("no gluing of left-over pieces", {"absorb_gap": 0}, [1, 2, 3, 4]),
    ("no re-ID after lamp switch", {"reid_after_light": False}, [4]),
]
SWAP = [
    ("lighting = gain (default)", {"lighting_mode": "gain"}, [4]),
    ("lighting = shift", {"lighting_mode": "shift"}, [4]),
    ("color space = hsv (default)", {"color_space": "hsv"}, [2, 4]),
    ("color space = rgb", {"color_space": "rgb"}, [2, 4]),
    ("color space = lab (a,b only)", {"color_space": "lab"}, [2, 4]),
    ("metric = bhattacharyya (default)", {"metric": "bhattacharyya"}, [2]),
    ("metric = correlation", {"metric": "correlation"}, [2]),
    ("metric = intersection", {"metric": "intersection"}, [2]),
    ("association = hungarian (default)", {"assoc": "hungarian"}, [2, 3]),
    ("association = greedy", {"assoc": "greedy"}, [2, 3]),
]
SWEEPS = {  # parameter -> (values, scenario)
    "hist_bins": ([4, 8, 16, 32, 64], 5),
    "max_cost": ([0.2, 0.3, 0.4, 0.6, 0.8, 1.0], 6),
    "min_area": ([300, 600, 900, 1500, 2500, 3000, 4000], 1),
    "max_missed": ([2, 5, 10, 15, 30, 60], 3),
}
STEP_ORDER = [
    ("blur BEFORE subtraction (default)", {"smooth_order": "before"}, [3, 4]),
    ("blur AFTER subtraction", {"smooth_order": "after"}, [3, 4]),
    ("no blur", {"smooth_order": "none"}, [3, 4]),
    ("centroid gate BEFORE histogram (default)", {"gate_order": "before"}, [2, 3]),
    ("centroid gate AFTER histogram", {"gate_order": "after"}, [2, 3]),
]

_cache = {}
rows = []   # every result, for the CSV


def score(scn, cfg, group, label, args):
    """Run the tracker on scenario `scn` with `cfg` and evaluate it (cached)."""
    key = (scn, json.dumps(cfg.__dict__, sort_keys=True))
    if key not in _cache:
        video, gt_path = clip_paths(scn, args.clips)
        res = run_video(video, cfg)
        m = evaluate(res, load_gt(gt_path), tuple(args.weights))
        m["runtime_s"], m["fps"] = res["stats"]["seconds"], res["stats"]["fps"]
        _cache[key] = m
    m = _cache[key]
    rows.append({"group": group, "label": label, "scenario": scn, **m})
    return m


def md_table(entries):
    head = "| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |\n"
    head += "|---|---|---|---|---|---|---|---|\n"
    body = "".join(f"| {l} | {s:02d} | {m['tracking_score']:.3f} | {m['detection_coverage']:.3f} | "
                   f"{m['id_consistency']:.3f} | {m['track_completeness']:.3f} | {m['id_switches']} | "
                   f"{m['runtime_s']:.2f} |\n" for l, s, m in entries)
    return head + body


def run_group(name, plan, args):
    entries = []
    for label, over, scns in plan:
        for s in scns:
            if s in args.scenarios:
                entries.append((label, s, score(s, config_for(s).but(**over), name, label, args)))
    entries.sort(key=lambda e: e[1])
    text = f"### {name}\n\n" + md_table(entries)
    (OUT / f"ablation_{name}.md").write_text(text)
    print(text)
    return text


def run_sweeps(args):
    texts = []
    for param, (values, scn) in SWEEPS.items():
        if scn not in args.scenarios:
            continue
        entries, ys = [], []
        for v in values:
            m = score(scn, config_for(scn).but(**{param: v}), "param_sweep", f"{param}={v}", args)
            entries.append((f"{param} = {v}", scn, m))
            ys.append(m["tracking_score"])
        plt.figure(figsize=(5, 3.2))
        plt.plot(values, ys, "o-")
        plt.xlabel(param); plt.ylabel("Tracking Score"); plt.ylim(0, 1.02)
        plt.title(f"Sweep of {param} (scenario {scn:02d})"); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(OUT / f"sweep_{param}.png", dpi=130); plt.close()
        texts.append(f"#### {param}\n\n![sweep {param}](sweep_{param}.png)\n\n" + md_table(entries))
    text = "### param_sweep\n\n" + "\n".join(texts)
    (OUT / "ablation_param_sweep.md").write_text(text)
    print(text)
    return text


def baseline(args):
    entries = []
    for s in sorted(args.scenarios):
        entries.append((f"scenario {s:02d} {SCENARIOS[s]}", s, score(s, config_for(s), "baseline", "default", args)))
    avg = sum(m["tracking_score"] for _, _, m in entries) / len(entries)
    text = "### Per-scenario results (default config)\n\n" + md_table(entries) + \
           f"\n**Overall Tracking Score (mean of {len(entries)} scenarios): {avg:.3f}**  " \
           f"(weights coverage/consistency/completeness = {tuple(args.weights)})\n"
    (OUT / "per_scenario.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baseline", "ablation", "all"])
    ap.add_argument("--clips", default="clips")
    ap.add_argument("--weights", type=float, nargs=3, default=(1, 1, 1))
    ap.add_argument("--scenarios", type=int, nargs="+", default=list(SCENARIOS))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode in ("baseline", "all"):
        baseline(args)
    if args.mode in ("ablation", "all"):
        parts = [run_group("leave_one_out", LEAVE_ONE_OUT, args), run_group("swap_method", SWAP, args),
                 run_sweeps(args), run_group("step_order", STEP_ORDER, args)]
        (OUT / "ablation_all.md").write_text("\n\n".join(parts))
    with open(OUT / "ablation_all.csv", "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    print(f"\nAll results written to {OUT.resolve()}")


if __name__ == "__main__":
    main()
