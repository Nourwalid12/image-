# Track Challenge Report

**Group members:**
- Nour Walid Ahmed (221000936)
- Kenzy Baher (221010290)
- Hana Hazem (221000313)

**Date:** 19 December 2026

## 1. Main pipeline

We built the tracker with classical computer vision only. There is no deep learning anywhere. All of the code is in `tracker.py`. Every design choice is a field in one `Config` class, so the ablation script can turn any step on or off without us editing the code.

The pipeline has five stages: detect, represent, associate, manage tracks and refine. We also added two small helper steps: splitting merged blobs, and gluing pieces of the same object back together.

**Detect.** We use a running-average background in colour (B, G, R) rather than grey. A red shirt and a beige wall can have the same grey level, but they do not have the same colour. The background learns at `bg_alpha = 0.02`. Under moving blobs it learns more slowly (`0.003`), so a moving object does not leave a trail behind it.

We blur each frame (5x5 Gaussian) before the subtraction. Then we threshold the largest change over the three channels at 25 and clean the mask with an opening and a 15x15 closing. We keep blobs between 3000 px and 60% of the frame.

We also added three tools for scenario 04:
- **Gain compensation.** We divide the frame by its median brightness ratio to the background. We chose this because camera auto-exposure multiplies the pixel values.
- **Fast re-learning.** When the mean brightness jumps by more than 15% from one frame to the next, the background is re-learned fast (alpha 0.2) for 30 frames.
- **Re-ID after the lamp switch.** Tracks that were solid before the switch get their old ID back through a hue-only histogram.

Finally, **ghost removal** heals the background where an object was standing when the background was first learned.

**Represent.** Each blob is described by a 2D HSV histogram (hue x saturation, 16x16 bins). It is taken over the blob's own pixels, not its whole box, and L1-normalised. We left out V so that brightness changes matter less. A track's histogram is updated slowly (0.3), and only on matches we trust.

**Associate.** The cost of a match is `0.3 x Bhattacharyya distance + 0.7 x centroid distance / gate`. The distance is measured to the track's predicted position. The gate is 25% of the frame width and is checked before the histogram. We solve the assignment with the Hungarian algorithm and reject any match that costs more than 0.6.

We weighted position more than colour because several of our objects have very similar colours (scenario 02).

**Split merged blobs.** When two arms overlap, the detector sees one big blob. If one blob swallows two or more solid tracks, we replace it with one "virtual" detection per track, placed at that track's predicted position. "Solid" means the track was really seen for at least 15 frames. A track can stay virtual for at most 400 frames. This way each object keeps its own ID and size.

**Glue pieces.** One object can break into several blobs, for example a green book in front of a dark frame. An unmatched piece within 20 px of a matched blob is glued onto that box. We do not glue if the joined box would be bigger than 30% of the picture, or if it would contain another tracked object.

**Manage tracks.** A new blob gets an ID only after 3 matches in a row. A track that is missed for 30 frames is retired.

**Refine.** We use constant-velocity prediction with a smoothed velocity (0.5 old + 0.5 new), for up to 10 unseen frames. The predicted position is used in association, splitting and gluing.

**Scenario overrides.** Scenarios 05 and 06 are labelled "object only", which means the arm is not part of the true box. So for those two we switch on an arm trim. It keeps only the part of the arm blob within 0.35 x frame height of the point farthest from the border, which is the hand and the object it holds.

Scenario 06 has fast hands, so it also gets a wider gate (0.5) and a looser cost limit (0.8). All other scenarios use the defaults.

**How we picked the values.** We picked most values with the sweeps in section 4.3. The `min_area`, `max_cost` and `max_missed` values come from those sweeps.

For the merge settings we ran a small grid search (`tune_merge.py`, `results/merge_grid.md`) on scenarios 02 and 03. `merge_min_hits = 15, merge_max_frames = 400` had the best mean (0.831, against 0.752 with splitting off). That grid was run on an older version of the tracker, so its absolute numbers are lower than our final ones.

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

Plots: `results/sweep_min_area.png`, `sweep_max_cost.png`, `sweep_max_missed.png`, `sweep_hist_bins.png`.

![min_area sweep](results/sweep_min_area.png)

![max_cost sweep](results/sweep_max_cost.png)

![max_missed sweep](results/sweep_max_missed.png)

![hist_bins sweep](results/sweep_hist_bins.png)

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

Checking the gate before or after the histogram made no difference on 02 or 03 (0.916 and 0.796 both ways). This fits with the histogram only being a tie-breaker.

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
- It shows the video with a box and ID on each object (one colour per ID), and the detector mask next to it.
- Every frame it shows the time and frame number, the FPS, how many objects are in view, how many unique objects were seen so far, frame coverage, ID switches and the detections in that frame.
- It works with the webcam (live) or with a video file (replay). In replay mode with a ground-truth file, coverage and the ID-switch count are exact. With the webcam there is no ground truth, so the ID-switch count is only an estimate (a new ID appearing right where an old one just disappeared).
- The sidebar lets us switch the colour space, histogram metric, association method, prediction and the re-ID option, so we can see the effect of a choice live.

*Bonus 2: re-identification after leaving the frame.*
- **Test.** We built 7 clips where the two mugs walk out of the picture and come back after 1, 3, 6 or 10 s from the opposite side, 10% bigger and 8% darker. In 3 of the clips a new object comes in instead of the purple mug: a notebook, a bottle, or a look-alike "vase" (the purple mug stretched to twice its height). See `make_reentry_clips.py` and `results/bonus_reidentification.md`.
- **Without re-ID** (scored config), no returning mug gets its old ID (0/2). Re-ID by "nearest exit point" is worse: it swaps the two mugs every time, because each one comes back where the other one left.
- **Our method.** We keep a "gone" list for tracks that left through the picture edge, with their colour histogram and size, saved while the object was fully in view. A new track gets an old ID only if the histogram is close (≤ 0.5), clearly better than the 2nd best, and the size fits (at most 1.5x different).
- **Result.** Both mugs get their old IDs back at every gap length (2/2), with 0 wrong IDs, and the notebook, bottle and vase all get new IDs. The score goes from 0.828 to 0.996, and ID switches from 2 to 0.
- Without the size check, the look-alike vase (same colours, twice as tall) takes the purple mug's ID.
- It is off by default, so the official scores above do not change. With it on, 5 scenarios are unchanged and 03 goes from 0.796 to 0.809.

![Re-entry test results](results/reentry_test.png)

*Extra work we do not claim.* We also tried a long-occlusion mode (prediction through a gap behind a pillar, `results/occlusion_test.md`). It keeps both mug IDs for gaps up to 4 s, but it lowers 03 to 0.695 and 05 to 0.785, so it is off by default and we do not claim it as a bonus.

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
| 10 | Long-occlusion options (memory, full prediction, growing gate, edge velocity) | 5 occlusion clips | 0/2 -> 2/2 IDs kept, score about 0.81 -> 0.98; but 03 -> 0.695, 05 -> 0.785 | Optional, off by default |
| 11 | Re-ID after leaving the frame (color + size fingerprint, margin) | 7 re-entry clips | Old ID back 0/2 -> 2/2 at 1-10 s, 0 wrong IDs, score 0.828 -> 0.996; position-only re-ID swaps the IDs; color-only gives a look-alike the wrong ID | Optional, off by default (03 -> 0.809, others unchanged) |
