# Track Challenge Report

**Group members:** Nour Walid Ahmed (221000936), Kenzy Baher (221010290), Hana Hazem (221000313)

**Date:** 19 December 2026

## 1. Main pipeline

Classical computer vision only, no deep learning. All code is in `tracker.py`; every choice is a field in one `Config` class, so the ablation script can switch any step on or off.

- **Detect:** blur (5x5), colour running-average background (alpha 0.02, slower 0.003 under moving blobs), threshold 25, opening + closing, keep blobs from 3000 px to 60% of the frame. Colour, not grey, because a red shirt and a beige wall can have the same grey level.
- **Lighting (04):** gain compensation (auto-exposure multiplies the pixels), fast re-learning when brightness jumps more than 15%, hue-only re-ID after the lamp switch, and ghost removal.
- **Represent:** 16x16 hue-saturation histogram over the blob's own pixels; V is left out so brightness matters less.
- **Associate:** cost = 0.3 x Bhattacharyya + 0.7 x distance to the predicted position / gate (25% of frame width), Hungarian algorithm, max cost 0.6. Position gets more weight because some objects have almost the same colours (02).
- **Split and glue:** a blob that swallows two or more solid tracks is replaced by one virtual box per track, so both IDs survive a crossing. A small piece within 20 px of a matched blob is glued onto it.
- **Manage and refine:** new ID after 3 matches in a row, retire after 30 missed frames, constant-velocity prediction for up to 10 unseen frames.
- **Scenario overrides:** arm trim for 05 and 06 (the true box is the object only); 06 also gets gate 0.5 and max cost 0.8 for fast hands.

## 2. Evaluation method

`evaluate_tracking.py` compares our boxes with hand-labelled ground truth (every 10th frame). A match needs IoU >= 0.3. The Tracking Score is the equal mean of detection coverage (per box), ID consistency (1 - switches / chances) and track completeness (share covered by the object's most common ID). Equal weights because each metric catches a different failure: a missed object, a switched ID, or a broken track.

## 3. Per-scenario results

| Scenario | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|
| 01 warmup | 0.946 | 0.919 | 1.000 | 0.919 | 0 | 26.62 |
| 02 lookalikes | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.59 |
| 03 crossing | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.67 |
| 04 lighting | 0.951 | 0.926 | 1.000 | 0.926 | 0 | 25.17 |
| 05 revolving | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 31.18 |
| 06 quickhands | 0.985 | 0.988 | 1.000 | 0.967 | 0 | 32.51 |

**Overall Tracking Score (mean of 6): 0.902**

## 4. Ablation study

All numbers come from `run_ablation.py` (`results/ablation_*.md`). Each variant changes one thing from the default.

### 4.1 Leave one out

| Removed | Scn | Without | Default | Change |
|---|---|---|---|---|
| Background subtraction (frame diff only) | 01 / 03 | 0.333 / 0.333 | 0.946 / 0.796 | -0.613 / -0.463 |
| Frame diff only, threshold 10 | 01 / 03 | 0.350 / 0.366 | 0.946 / 0.796 | -0.596 / -0.430 |
| Merged-blob splitting | 03 | 0.572 | 0.796 | -0.224 |
| Track retirement | 03 | 0.730 | 0.796 | -0.066 |
| Histogram matching | 02 / 03 | 0.916 / 0.743 | 0.916 / 0.796 | 0 / -0.053 |
| Gluing pieces | 04 | 0.822 | 0.951 | -0.129 |
| Fast re-learn after lamp switch | 04 | 0.918 | 0.951 | -0.033 |
| Lighting compensation | 04 | 0.929 | 0.951 | -0.022 |
| Re-ID after lamp switch | 04 | 0.929 | 0.951 | -0.022 |
| Ghost removal | 06 | 0.966 | 0.985 | -0.019 |
| Arm trim | 05 / 06 | 0.782 / 0.597 | 0.819 / 0.985 | -0.037 / -0.388 |

### 4.2 Swap the method

| Choice | Results | Scn |
|---|---|---|
| Lighting compensation | gain 0.951, shift 0.893 | 04 |
| Colour space | HSV 0.951, Lab 0.951, RGB 0.940 | 04 |
| Colour space | HSV = RGB = Lab = 0.916 | 02 |
| Histogram metric | Bhattacharyya = correlation = intersection = 0.916 | 02 |
| Association | Hungarian = greedy (0.916 on 02, 0.796 on 03) | 02, 03 |

### 4.3 Parameter sweep

| Parameter | Scn | Values -> Tracking Score | Chosen |
|---|---|---|---|
| `min_area` | 01 | 300 -> 0.723, 900 -> 0.858, 2500 -> 0.946, 3000 -> 0.946, 4000 -> 0.931 | 3000 |
| `max_cost` | 06 | 0.2 -> 0.656, 0.4 -> 0.863, 0.6 -> 0.910, 0.8 -> 0.985, 1.0 -> 0.985 | 0.8 |
| `max_missed` | 03 | 2 -> 0.741, 5-15 -> 0.750, 30 -> 0.796, 60 -> 0.796 | 30 |
| `hist_bins` | 05 | 4-32 -> 0.819, 64 -> 0.779 | 16 |

![](results/sweep_min_area.png){width=49%} ![](results/sweep_max_cost.png){width=49%}

![](results/sweep_max_missed.png){width=49%} ![](results/sweep_hist_bins.png){width=49%}

### 4.4 Step order

| Variant | Scn 03 | Scn 04 |
|---|---|---|
| Blur before subtraction (default) | 0.796 | 0.951 |
| Blur after subtraction | 0.647 | 0.902 |
| No blur | 0.697 | 0.888 |

Gate before or after the histogram: no difference (0.916 on 02, 0.796 on 03).

## 5. Discussion

**What the ablations show**
- Background subtraction is the base: frame differencing finds almost nothing at 30 fps (0.333).
- Scenario 03 (crossing) is saved mostly by merged-blob splitting (+0.224).
- The arm trim matters most on 06 (+0.388) and also on 05 (+0.037), because their true boxes cover the object only.
- Scenario 04 depends on gluing (+0.129) more than on any single lighting tool (0.02 to 0.03 each). Gain beats shift by 0.058, which fits exposure multiplying the pixels.
- The histogram does not help on 02 (look-alikes have the same colours), and the metric, colour space and Hungarian vs greedy tie there: with 2-3 objects, the gate and the split step already decide every match.
- Blurring before subtraction is best; blurring after smears thin parts of the mask (-0.149 on 03).

**Hardest scenarios**
- **03 crossing (0.796):** during the overlap the virtual boxes are estimates, so some miss IoU 0.3. That gives our 5 ID switches and the low completeness (0.664).
- **05 revolving (0.819):** a new object needs a few frames before it gets an ID, while the arm keeps moving.

**Limitations**
- An object that stays still slowly fades into the background.
- In the scored configs, an object that leaves and comes back gets a new ID (the re-ID bonus fixes this, but it is off for scoring).
- Constant-velocity prediction loses an object that stops or turns while hidden.
- Webcam hand removal uses skin colour, so it depends on light and skin tone.
- Ground truth is hand-drawn every 10th frame, and IoU 0.3 is a loose match.

**Bonus work (we claim these two)**

*Bonus 1: live Streamlit dashboard* (`streamlit run dashboard_app.py`)
- Shows the video with boxes and IDs, the detector mask, and per frame: time, FPS, objects in view, unique objects, coverage and ID switches.
- Webcam or video replay. In replay with a ground-truth file the ID-switch count is exact; on the webcam it is an estimate.

*Bonus 2: re-identification after leaving the frame* (`make_reentry_clips.py`, `results/bonus_reidentification.md`)
- **Test:** 7 clips; the two mugs leave and come back after 1 to 10 s from the opposite side, or a new object (notebook, bottle, look-alike "vase" twice as tall) comes in instead.
- **Method:** a "gone" list of colour histogram + size for tracks that left through the edge. An old ID is given back only if the histogram is close (≤ 0.5), clearly better than the 2nd best, and the size fits.

| Variant | Old ID back (mugs) | Wrong old IDs (per clip) | Tracking Score (gap clips) |
|---|---|---|---|
| Scored config (no re-ID) | 0/2 | 0 | 0.828 |
| Re-ID by nearest exit point | 0/2 | 2 | 0.828 |
| Re-ID by colour only | 2/2 | 0, but 1 in the vase clip | 0.996 |
| **Ours: colour + margin + size** | **2/2** | **0** | **0.996** |

- Off by default, so the official scores do not change (with it on, 03 goes 0.796 -> 0.809, the rest are unchanged).

**Next steps**
- Use the merged blob's shape to place the virtual boxes during a crossing.
- Add texture or shape to the re-ID fingerprint for same-size look-alikes.
- Label more frames on 03 and 05.

## 6. Experiment log

| # | What changed | Scenario | Result | Decision |
|---|---|---|---|---|
| 1 | Frame differencing instead of background subtraction | 01, 03 | 0.333 on both | Keep background subtraction |
| 2 | Grid search over merge splitting (min_hits, max_frames) | 02, 03 | Best mean 0.831 at 15 / 400 (off: 0.752) | Use 15 / 400 |
| 3 | Swept `min_area` from 300 to 4000 | 01 | Best 0.946 at 2500-3000 | Use 3000 |
| 4 | Blur before / after subtraction / none | 03, 04 | Before: 0.796 / 0.951, after: 0.647 / 0.902 | Blur before |
| 5 | Gain vs shift lighting compensation | 04 | 0.951 vs 0.893 | Gain |
| 6 | Swept `max_missed` | 03 | 30 and 60 give 0.796, 2 gives 0.741 | Use 30 |
| 7 | Swept `max_cost` | 06 | 0.6 -> 0.910, 0.8 -> 0.985 | 0.8 for scenario 06 |
| 8 | Arm trim off | 05, 06 | 0.782 / 0.597 (from 0.819 / 0.985) | Keep the trim for 05 and 06 |
| 9 | Webcam: skin removal, warm-up 45, confirm 6, background frozen in tracks | own clip `my_test.mp4` | Unique IDs 18 -> 8, exactly 2 objects in 75% of frames (was 53%) | Use as the webcam preset |
| 10 | Re-ID after leaving the frame (colour + size fingerprint, margin) | 7 re-entry clips | Old ID back 0/2 -> 2/2, 0 wrong IDs, score 0.828 -> 0.996 | Optional, off by default |

## AI-use disclosure

