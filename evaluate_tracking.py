"""
evaluate_tracking.py - score a tracker run against your hand-labelled ground truth.

Metrics (all between 0 and 1, higher is better):
  detection coverage : share of ground-truth boxes that have a predicted box with IoU >= 0.3
  ID consistency     : 1 - (ID switches / GT track transitions)
  track completeness : for each object, share of its lifetime held by ONE consistent ID (averaged)
  tracking score     : weighted average of the three (default: simple average)

Usage:
  python evaluate_tracking.py --pred runs/scenario_01.tracks.json --gt clips/scenario_01_warmup.gt.json
"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_THRESHOLD = 0.3


def iou(a, b):
    """Intersection-over-union of two [x, y, w, h] boxes."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class OnlineScorer:
    """Scores frame by frame, so the dashboard can show an exact live ID-switch count."""

    def __init__(self, iou_thr=IOU_THRESHOLD):
        self.thr = iou_thr
        self.last_pred = {}                    # gt_id -> predicted ID it was last matched to
        self.id_switches = 0
        self.n_gt = self.n_hit = 0
        self.transitions = 0                   # chances for a switch to happen
        self.appearances = Counter()           # gt_id -> number of GT frames it appears in
        self.pred_counts = defaultdict(Counter)  # gt_id -> Counter(predicted ID)

    def update(self, gt_objs, preds):
        """gt_objs: [{'gt_id','bbox'}], preds: [{'id','bbox'}] for ONE annotated frame."""
        matches, used_p = {}, set()
        # step 1: keep last frame's pairing if it is still a good overlap
        for gi, g in enumerate(gt_objs):
            pid = self.last_pred.get(g["gt_id"])
            for pi, p in enumerate(preds):
                if p["id"] == pid and pi not in used_p and iou(g["bbox"], p["bbox"]) >= self.thr:
                    matches[gi] = pi
                    used_p.add(pi)
        # step 2: optimal assignment for everything still unmatched
        free_g = [gi for gi in range(len(gt_objs)) if gi not in matches]
        free_p = [pi for pi in range(len(preds)) if pi not in used_p]
        if free_g and free_p:
            m = np.array([[iou(gt_objs[gi]["bbox"], preds[pi]["bbox"]) for pi in free_p] for gi in free_g])
            for r, c in zip(*linear_sum_assignment(-m)):
                if m[r, c] >= self.thr:
                    matches[free_g[r]] = free_p[c]
        # bookkeeping
        for gi, g in enumerate(gt_objs):
            gid = g["gt_id"]
            if self.appearances[gid] > 0:
                self.transitions += 1
            self.appearances[gid] += 1
            self.n_gt += 1
            if gi in matches:
                pid = preds[matches[gi]]["id"]
                self.n_hit += 1
                self.pred_counts[gid][pid] += 1
                if gid in self.last_pred and self.last_pred[gid] != pid:
                    self.id_switches += 1
                self.last_pred[gid] = pid

    def summary(self, weights=(1, 1, 1)):
        coverage = self.n_hit / self.n_gt if self.n_gt else 0.0
        consistency = 1.0 if self.transitions == 0 else max(0.0, 1 - self.id_switches / self.transitions)
        comp = [max(self.pred_counts[g].values(), default=0) / n for g, n in self.appearances.items()]
        completeness = float(np.mean(comp)) if comp else 0.0
        w = np.array(weights, float) / np.sum(weights)
        score = float(w @ np.array([coverage, consistency, completeness]))
        return {"detection_coverage": coverage, "id_consistency": consistency,
                "track_completeness": completeness, "tracking_score": score,
                "id_switches": self.id_switches, "gt_transitions": self.transitions}


def load_gt(path):
    """Ground-truth file -> {frame_idx(int): [{'gt_id','bbox'}]}"""
    data = json.loads(open(path).read())
    return {int(k): v for k, v in data["frames"].items()}


def evaluate(pred, gt, weights=(1, 1, 1)):
    """pred: result dict from tracker.run_video; gt: dict from load_gt."""
    scorer = OnlineScorer()
    for f in sorted(gt):
        scorer.update(gt[f], pred["frames"].get(str(f), []))
    return scorer.summary(weights)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--weights", type=float, nargs=3, default=(1, 1, 1),
                    metavar=("COVERAGE", "CONSISTENCY", "COMPLETENESS"))
    a = ap.parse_args()
    res = evaluate(json.load(open(a.pred)), load_gt(a.gt), a.weights)
    for k, v in res.items():
        print(f"{k:20s} {v:.3f}" if isinstance(v, float) else f"{k:20s} {v}")
