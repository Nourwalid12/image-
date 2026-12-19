# Track Challenge Report

**Group members:**
- Nour Walid Ahmed (221000936)
- Kenzy Baher (221010290)
- Hana Hazem (221000313)

**Date:** 19 December 2026

## 1. Main pipeline

We use classical computer vision only (no deep learning). All code is in `tracker.py`, and every choice is a field in one `Config` class, so the ablation script can turn any step on or off.

**Detect.** A running-average background in colour, not grey, because a red shirt and a beige wall can have the same grey level. It learns at 0.02, and slower (0.003) under moving blobs so objects do not leave a trail. We blur the frame (5x5) before subtracting, threshold at 25, clean the mask with an opening and a closing, and keep blobs between 3000 px and 60% of the frame.

For the lamp switch (04) we added gain compensation (auto-exposure multiplies the pixels), fast re-learning when brightness jumps by more than 15%, and re-ID by a hue-only histogram. Ghost removal heals the background where an object stood at the start.

**Represent.** A 16x16 hue-saturation histogram over the blob's own pixels. We leave out V so brightness matters less.

**Associate.** Cost = `0.3 x Bhattacharyya + 0.7 x distance to the predicted position / gate`, with a gate of 25% of the frame width, solved with the Hungarian algorithm (max cost 0.6). Position gets more weight because some objects have almost the same colours (02).

**Split and glue.** If one blob swallows two or more solid tracks (seen 15+ frames), we replace it with one virtual box per track at its predicted position, so each object keeps its ID while the arms overlap. A small unmatched piece within 20 px of a matched blob is glued onto it, when one object breaks into several blobs.

**Manage tracks and refine.** A new ID needs 3 matches in a row, and a track missed for 30 frames is retired. Constant-velocity prediction (smoothed velocity) covers up to 10 unseen frames.

**Scenario overrides.** In 05 and 06 the arm is not part of the true box, so an arm trim keeps only the hand end of the blob. 06 has fast hands, so it also gets a wider gate (0.5) and max cost 0.8.

The `min_area`, `max_cost` and `max_missed` values come from the sweeps in 4.3. The split settings (15 / 400) come from a small grid search (`tune_merge.py`, `results/merge_grid.md`).

## 2. Evaluation method

`evaluate_tracking.py` compares our boxes with hand-drawn ground truth. The ground truth has a box and an ID for each object on every 10th frame. A prediction counts as a match at IoU >= 0.3. The match from the last frame is kept while it still overlaps, and the rest are matched with the Hungarian algorithm.

- **Detection coverage:** the share of ground-truth boxes that have a matching prediction. We count it per box, not per frame, which is stricter.
- **ID consistency:** 1 - (ID switches / chances to switch).
- **Track completeness:** for each true object, the share of its frames covered by its single most common ID.
- **Tracking Score:** the mean of the three, with weights (1, 1, 1).

We used equal weights because each metric catches a different kind of failure: missing the object, switching its ID, or breaking it into many short tracks. We had no reason to think one of these matters more than the others.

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

Each clip is about 25 s at 640x480, so the tracker runs at roughly real time. ID consistency is 0.967 or higher everywhere. The score we lose is in coverage and completeness, mostly on 03 and 05.

## 4. Ablation study

Each variant changes one thing compared to our default and is run on the scenario where we expected that change to matter. All tables come from `run_ablation.py` (`results/ablation_*.md`).

### 4.1 Leave one out

| Removed | Expected to hurt | Scn | Without | Default | Change |
|---|---|---|---|---|---|
| Background subtraction (frame diff only) | 01, 03 | 01 / 03 | 0.333 / 0.333 | 0.946 / 0.796 | -0.613 / -0.463 |
| Frame diff only, threshold 10 | 01, 03 | 01 / 03 | 0.350 / 0.366 | 0.946 / 0.796 | -0.596 / -0.430 |
| Merged-blob splitting | 03 | 03 | 0.572 | 0.796 | -0.224 |
| Track retirement | 03 | 03 | 0.730 | 0.796 | -0.066 |
| Histogram matching | 02, 03 | 02 / 03 | 0.916 / 0.743 | 0.916 / 0.796 | 0 / -0.053 |
| Gluing pieces | 01-04 | 04 | 0.822 | 0.951 | -0.129 |
| Fast re-learn after lamp switch | 04 | 04 | 0.918 | 0.951 | -0.033 |
| Lighting compensation | 04 | 04 | 0.929 | 0.951 | -0.022 |
| Re-ID after lamp switch | 04 | 04 | 0.929 | 0.951 | -0.022 |
| Ghost removal | 04, 06 | 06 | 0.966 | 0.985 | -0.019 |
| Arm trim | 05, 06 | 05 / 06 | 0.782 / 0.597 | 0.819 / 0.985 | -0.037 / -0.388 |

What we see:
- **Background subtraction is the base of everything.** At 30 fps two frames differ by only about 10 to 25 grey levels, so frame differencing at threshold 25 finds no blobs at all. At threshold 10 it finds only the moving edges, and those are too small to pass IoU 0.3.
- **Scenario 03, our weakest, is recovered mostly by merged-blob splitting (+0.224).** Without it, one blob covers both objects while they cross and one of them loses its box. Track retirement (+0.066) and the histogram (+0.053) help a bit more.
- **Scenario 05, our second weakest, is recovered by the arm trim (+0.037).** Its ground truth boxes only the object, so without the trim our box also covers the arm and the IoU drops.
- **The arm trim matters most on 06 (+0.388).** Fast arms make long blobs that are much bigger than the object. With no scenario-06 overrides at all we get exactly the same 0.597, so the trim is the main fix there.
- **Scenario 04 depends on gluing (+0.129)** more than on any single lighting tool. Each lighting tool is worth 0.02 to 0.03 on its own.
- **The histogram makes no difference on 02.** We expected it to matter, but the look-alike objects have the same colours, so the histogram cannot tell them apart. Position does the work there.

We ran the arm trim rows separately from `run_ablation.py`, using the same scored configs. They are not in `results/ablation_leave_one_out.md` yet.

### 4.2 Swap the method

| Choice | Results | Scn |
|---|---|---|
| Lighting compensation | gain 0.951, shift 0.893 | 04 |
| Colour space | HSV 0.951, Lab 0.951, RGB 0.940 | 04 |
| Colour space | HSV = RGB = Lab = 0.916 | 02 |
| Histogram metric | Bhattacharyya = correlation = intersection = 0.916 | 02 |
| Association | Hungarian = greedy (0.916 on 02, 0.796 on 03) | 02, 03 |

Gain beats shift by 0.058, which fits our idea that exposure multiplies the pixels and does not add to them. RGB is the only colour space where brightness is in every channel, and it is the one that loses under the lamp switch.

The metric and Hungarian vs greedy changed nothing. Our clips have at most 2 or 3 objects, and they stay apart except while crossing. So the gate and the split step already decide every match, and the histogram (weight 0.3) is only a tie-breaker. We also tried a histogram weight of 0.7 and turning the gate off, and scenario 3 moved by at most 0.01.

### 4.3 Parameter sweep

![](results/sweep_min_area.png){width=49%} ![](results/sweep_max_cost.png){width=49%}

![](results/sweep_max_missed.png){width=49%} ![](results/sweep_hist_bins.png){width=49%}

| Parameter | Scn | Values -> Tracking Score | Chosen |
|---|---|---|---|
| `min_area` | 01 | 300 -> 0.723, 900 -> 0.858, 2500 -> 0.946, 3000 -> 0.946, 4000 -> 0.931 | 3000 |
| `max_cost` | 06 | 0.2 -> 0.656, 0.4 -> 0.863, 0.6 -> 0.910, 0.8 -> 0.985, 1.0 -> 0.985 | 0.8 (scn 06) |
| `max_missed` | 03 | 2 -> 0.741, 5-15 -> 0.750, 30 -> 0.796, 60 -> 0.796 | 30 |
| `hist_bins` | 05 | 4-32 -> 0.819, 64 -> 0.779 | 16 |

- **`min_area`:** below 2500 px, noise blobs start getting IDs.
- **`max_cost`:** a tight limit breaks fast motion into many short tracks (12 ID switches at 0.2).
- **`max_missed`:** 30 frames is about how long the crossing in 03 takes.
- **`hist_bins`:** at 64 bins the histogram is too sparse to match the same object from one frame to the next.

We also checked the scenario-06 gate. With the normal gate of 0.25 instead of 0.5, the score drops from 0.985 to 0.841, with 3 ID switches.

### 4.4 Step order

| Variant | Scn 03 | Scn 04 |
|---|---|---|
| Blur before subtraction (default) | 0.796 | 0.951 |
| Blur after subtraction | 0.647 | 0.902 |
| No blur | 0.697 | 0.888 |

Blurring first removes camera noise before it can turn into a "difference". Blurring the difference image afterwards smears the thin parts of the mask away, which costs 0.149 on 03.

Checking the gate before or after the histogram made no difference (0.916 on 02, 0.796 on 03).

## 5. Discussion

**Hardest scenarios.**
- **03 crossing (0.796).** While the arms overlap, the two objects are one blob. Splitting keeps both IDs alive, but the virtual boxes are estimates, so some of them miss IoU 0.3. That is where most of our 5 ID switches and the low completeness (0.664) come from.
- **05 revolving (0.819).** After the first object leaves, the arm keeps moving around, and the new object needs a few frames before it gets an ID. The ablation shows the arm trim is what keeps this scenario above 0.8.

**Known limitations.**
- **Objects that stop.** Detection is based on motion, so an object that stays still for a long time slowly becomes part of the background. In our webcam mode we stop learning the background inside tracked boxes, which fixes this live, but the scored configs do not use it.
- **Re-ID after leaving is optional.** In the scored configs an object that leaves the frame and comes back gets a new ID. Our re-ID bonus fixes this, but it is off for the scored runs, and its color + size fingerprint can be fooled by a new look-alike of the same size.
- **Constant velocity.** Prediction assumes steady motion while an object is hidden, so an object that stops or turns behind something is lost.
- **Webcam hand removal** works by skin colour. It depends on light and skin tone, and a skin-coloured object would be partly removed.
- **Ground truth** is drawn by hand on every 10th frame, and IoU 0.3 is a loose match.

**Bonus work (the two bonuses we claim).**

The task allows at most two bonuses. We claim the **live dashboard** and **re-identification after leaving the frame**.

*Bonus 1: live Streamlit dashboard* (`streamlit run dashboard_app.py`).
- It shows the video with a box and ID on each object, the detector mask, and every frame: time, FPS, objects in view, unique objects, frame coverage and ID switches.
- It runs on the webcam or on a video file. In replay with a ground-truth file the ID-switch count is exact; on the webcam it is only an estimate. The sidebar switches the main pipeline options live.

*Bonus 2: re-identification after leaving the frame* (`make_reentry_clips.py`, `results/bonus_reidentification.md`).
- **Test.** 7 clips where the two mugs leave the picture and come back after 1 to 10 s from the opposite side, plus 3 clips where a new object (notebook, bottle, or a look-alike "vase" twice as tall) comes in instead.
- **Method.** We keep a "gone" list (colour histogram + size) for tracks that left through the edge. A new track gets an old ID only if the histogram is close (≤ 0.5), clearly better than the 2nd best, and the size fits.
- **Result.** Old ID back 0/2 -> 2/2 at every gap, 0 wrong IDs, score 0.828 -> 0.996. Re-ID by "nearest exit point" swaps the mugs every time, and without the size check the vase takes the purple mug's ID. It is off by default, so the official scores do not change.

**What we would change next.**
- Use the shape of the merged blob to place the virtual boxes during a crossing, instead of only the predicted position.
- Give the re-ID fingerprint more than color and size (texture or shape), so look-alikes of the same size can be told apart.
- Label more frames, so the numbers on 03 and 05 are less sensitive to a few hard frames.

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
| 10 | Re-ID after leaving the frame (color + size fingerprint, margin) | 7 re-entry clips | Old ID back 0/2 -> 2/2 at 1-10 s, 0 wrong IDs, score 0.828 -> 0.996; position-only re-ID swaps the IDs; color-only gives a look-alike the wrong ID | Optional, off by default (03 -> 0.809, others unchanged) |
