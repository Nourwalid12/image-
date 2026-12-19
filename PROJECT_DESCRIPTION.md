# Track Challenge: a classical multi-object tracker (no deep learning)

A real-time multi-object tracker built only from classical computer vision: background subtraction,
color histograms, the Hungarian assignment and constant-velocity prediction. It runs live on a webcam,
replays and scores recorded clips against hand-labelled ground truth, and ships with an ablation study
that shows which design choice fixes which scenario.

**Headline numbers:** all 6 scenarios are scored, with a **mean Tracking Score of 0.902**. Four of the six
scenarios score 0.916 or higher, and the weakest one (03 crossing) scores 0.796. Three bonuses are
implemented: a Streamlit web dashboard, motion prediction that keeps IDs through occlusions of up to 4 s,
and re-identification that gives an object its old ID when it leaves the picture and comes back. The
task allows at most two bonuses to be claimed, so we claim two of these three (see section 6b).

---

## 1. The pipeline

Everything lives in `tracker.py`. Every design choice is a field of the `Config` dataclass, so the
ablation scripts can switch any choice on or off without touching the code.

```
frame ─► 1 DETECT ─► 2 REPRESENT ─► 2b SPLIT MERGED ─► 3 ASSOCIATE ─► 3b GLUE PIECES ─► 4 MANAGE TRACKS ─► boxes + IDs
             ▲                                                                              │
             └──────────────────────── 5 REFINE (constant-velocity prediction) ◄────────────┘
```

### 1. Detect: background subtraction
- **Running-average background** in color (B, G, R): a red shirt can have the same gray level as the
  wall behind it. Default learning rate `bg_alpha = 0.02`. It learns 7× slower (`bg_alpha_fg = 0.003`)
  under moving blobs, so moving objects do not leave trails.
- **Gaussian blur before subtraction** (5×5), then a threshold (`diff_thresh = 25`, the largest change
  over B, G, R). The mask is then cleaned: an opening removes specks and a 15×15 closing fills gaps.
- **Lighting compensation (gain).** Camera auto-exposure multiplies every pixel, so the frame is divided
  by the median brightness ratio to the background before comparing.
- **Lamp-switch handling.** If the mean brightness jumps more than 15 % from one frame to the next, the
  background is re-learned fast (`alpha = 0.2`) for 30 frames. Solid tracks are remembered by their
  **hue** histogram and get their old ID back afterwards (re-ID after the lamp switch).
- **Ghost removal.** If an object was in view when the background was learned and then moves away, it
  leaves a "hole" in the background. A blob whose outline is sharper in the background image than in the
  live frame is such a ghost, and its pixels are copied into the background to heal it.
- **Blob filter.** Blobs smaller than `min_area = 3000` px or larger than 60 % of the frame are ignored.
- **Arm trim ("tip" mode, scenarios 5 and 6 only).** An arm that enters from the picture border is one
  long blob. Only the part within `0.35 × frame height` of the point farthest from the border is kept:
  the hand plus the object it holds.

### 2. Represent
A normalized 2-D **HSV histogram** (hue × saturation, 16 × 16 bins) over each blob's own pixels (not its
box). Each track's histogram adapts slowly (`hist_update = 0.3`), and only on trustworthy matches.

### 2b. Split merged blobs (occlusion help)
When one blob swallows two or more solid tracks (arms overlapping), it is replaced by one "virtual"
detection per track at that track's predicted position. This only applies to tracks seen for real for at
least 15 frames, and for at most 400 frames in a row. Each object keeps its own ID and size instead of
one huge box grabbing both.

### 3. Associate
Cost = `0.3 × histogram distance (Bhattacharyya) + 0.7 × centroid distance / gate`. The centroid gate is
25 % of the frame width and is checked before the histogram. The **Hungarian algorithm** gives the
optimal assignment, and matches costlier than `max_cost = 0.6` are rejected.

### 3b. Glue left-over pieces
One object can break into several blobs (a green book in front of a dark picture frame). An unmatched
piece within 20 px of a matched blob is glued onto that box, unless the joined box would cover more than
30 % of the picture or would contain another tracked object.

### 4. Manage tracks
- A new blob gets a **real ID only after 3 matches in a row**, so 1–2 frame noise never gets an ID.
- A track that goes unmatched for **30 frames** is retired.
- Live **ID-switch proxy** (webcam, no ground truth): a "new" ID that appears within 120 px of a track
  retired in the last 45 frames counts as a suspected switch.

### 5. Refine: constant-velocity prediction
Velocity is smoothed (`0.5 old + 0.5 new`). A track's expected position is `centroid + velocity × frames
unseen`, capped at 10 frames in the default setting. That expected position is used by association,
merged-blob splitting and gluing.

### Per-scenario overrides
Scenarios 05 and 06 are labelled object-only (the arm is not part of the box), so they switch on the arm
trim. Scenario 06 (fast hands) also needs a wider gate (`gate_frac = 0.5`) and a looser cost
(`max_cost = 0.8`). Everything else uses the defaults (`tracker.SCENARIO_OVERRIDES`).

---

## 2. Evaluation

`evaluate_tracking.py` scores a run against sparse ground truth (a box + object ID every 10th frame,
drawn with `annotate_gt.py`). A prediction matches a ground-truth box at IoU ≥ 0.3. Last frame's
pairing is kept while it still overlaps, and the rest is matched with the Hungarian algorithm.

| Metric | Meaning |
|---|---|
| **Detection coverage** | share of ground-truth boxes that have a matching prediction |
| **ID consistency** | 1 − ID switches / chances to switch |
| **Track completeness** | for each true object, the share of its frames covered by its single most common ID |
| **Tracking Score** | mean of the three (weights 1, 1, 1) |

---

## 3. Results on the 6 scenarios (default configuration)

| Scenario | What it tests | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| 01 warmup | 2 objects, good light, no overlap | **0.946** | 0.919 | 1.000 | 0.919 | 0 | 26.62 |
| 02 lookalikes | objects in near-identical colors | **0.916** | 0.883 | 0.993 | 0.870 | 1 | 26.59 |
| 03 crossing | objects cross / briefly overlap | **0.796** | 0.757 | 0.967 | 0.664 | 5 | 26.67 |
| 04 lighting | a lamp is switched mid-run | **0.951** | 0.926 | 1.000 | 0.926 | 0 | 25.17 |
| 05 revolving | one object leaves, a new one enters | **0.819** | 0.750 | 1.000 | 0.708 | 0 | 31.18 |
| 06 quickhands | fast arm motion | **0.985** | 0.988 | 1.000 | 0.967 | 0 | 32.51 |
| **Mean** | | **0.902** | 0.871 | 0.993 | 0.842 | 6 total | |

Runtime is the time to process each roughly 25 s clip at 640×480, so the pipeline runs at about real
time. Source: `results/per_scenario.md`. These numbers were re-checked after every later change in this
project (webcam mode, bonus), and they are identical.

**Where the score is lost.** ID consistency is close to perfect everywhere (≥ 0.967). The losses are in
coverage and completeness:
- **03 crossing:** while the arms overlap, the two objects are one blob. The split-merged step keeps both
  IDs alive, but the virtual boxes are only estimates, so some of them miss the IoU 0.3 cut.
- **05 revolving:** after the first object leaves, the arm keeps moving around the frame, and the new
  object needs a few frames to be confirmed.

---

## 4. Ablation study (`run_ablation.py`, results in `results/ablation_*.md`)

Each variant changes **one** thing compared to the default and is run on the scenario where that choice
matters. Notes on rows that show no change are in `results/ablation_notes.md`.

### 4.1 Leave one out: which component recovers which scenario

| Removed component | Scn | Score without it | Default | Δ |
|---|---|---|---|---|
| Background subtraction (frame differencing only) | 01 / 03 | 0.333 / 0.333 | 0.946 / 0.796 | −0.613 / −0.463 |
| …frame differencing with the threshold lowered to 10 | 01 / 03 | 0.350 / 0.366 | | −0.596 / −0.430 |
| **Merged-blob splitting** | 03 | 0.572 | 0.796 | **−0.224** |
| Track retirement | 03 | 0.730 | 0.796 | −0.066 |
| Histogram matching (centroid only) | 03 | 0.743 | 0.796 | −0.053 |
| Gluing of left-over pieces | 03 / 04 / 01 | 0.774 / 0.822 / 0.929 | | −0.022 / **−0.129** / −0.017 |
| Fast re-learn after a lamp switch | 04 | 0.918 | 0.951 | −0.033 |
| Lighting compensation | 04 | 0.929 | 0.951 | −0.022 |
| Re-ID after a lamp switch | 04 | 0.929 | 0.951 | −0.022 |
| Ghost removal | 06 | 0.966 | 0.985 | −0.019 |
| Histogram matching | 02 | 0.916 | 0.916 | 0 |

**Reading:**
- Background subtraction is the foundation. At 30 fps the change between two frames is only 10–25
  gray levels, so frame differencing finds no blobs at threshold 25, and only fragmented edges at 10.
- **The weakest scenario (03) is recovered mostly by merged-blob splitting (+0.224).** Retirement and the
  histogram add another +0.066 and +0.053.
- **Scenario 04 is recovered by gluing pieces (+0.129)** and the three lighting tools, which together cost
  0.022–0.033 each when removed.
- The histogram does not help on 02 (look-alikes): the objects have the same colors, so position does all
  the work.

### 4.2 Swap one method for another

| Choice | Options (score) | Scn |
|---|---|---|
| Lighting compensation | **gain 0.951**, shift 0.893 | 04 |
| Color space | **HSV 0.951**, Lab 0.951, RGB 0.940 | 04 |
| Color space | HSV = RGB = Lab = 0.916 | 02 |
| Histogram metric | Bhattacharyya = correlation = intersection = 0.916 | 02 |
| Association | Hungarian = greedy (0.916 on 02, 0.796 on 03) | 02, 03 |

Exposure is a multiplication, so dividing (gain) beats subtracting (shift) by 0.058. RGB is the only color
space that mixes brightness into every channel, and it is the one that loses under the lamp switch.
Hungarian vs greedy and the histogram metric make no difference: our clips have at most 2–3 objects that
stay apart except while crossing, so the distance gate and the split-merged step already decide every
match, and the histogram (weight 0.3) is only a tie-breaker.

### 4.3 Step order

| Variant | Scn 03 | Scn 04 | Scn 02 |
|---|---|---|---|
| **Blur BEFORE subtraction (default)** | **0.796** | **0.951** | |
| Blur AFTER subtraction | 0.647 | 0.902 | |
| No blur | 0.697 | 0.888 | |
| Centroid gate before / after histogram | 0.796 / 0.796 | | 0.916 / 0.916 |

Blurring the frame first removes camera noise before it can become a "difference". Blurring the
difference image afterwards smears thin parts of the mask away, which costs −0.149 on 03.

### 4.4 Parameter sweeps (plots in `results/sweep_*.png`)

| Parameter | Scn | Values → Tracking Score | Chosen |
|---|---|---|---|
| `min_area` | 01 | 300 → 0.723, 900 → 0.858, 2500 → 0.946, **3000 → 0.946**, 4000 → 0.931 | 3000 |
| `max_cost` | 06 | 0.2 → 0.656 (12 switches), 0.4 → 0.863, 0.6 → 0.910, **0.8 → 0.985**, 1.0 → 0.985 | 0.8 for scn 06 |
| `max_missed` | 03 | 2 → 0.741, 5–15 → 0.750, **30 → 0.796**, 60 → 0.796 | 30 |
| `hist_bins` | 05 | 4–32 → 0.819, 64 → 0.779 | 16 |

Below 2500 px, noise blobs start getting IDs. A cost limit that is too tight breaks fast motion into many
short tracks (12 switches at 0.2). With 64 bins the histogram becomes too sparse to match the same
object frame to frame.

An earlier grid search over the merge-splitting settings (`tune_merge.py`, `results/merge_grid.md`, run
on an older version of the tracker) chose `merge_min_hits = 15, merge_max_frames = 400`.

---

## 5. Bonus 1: live web dashboard (Streamlit)

`streamlit run dashboard_app.py`

- **Sources:** a live webcam, or a video file replay. If a `.gt.json` exists next to the replayed video,
  the ID-switch count is **exact** (scored live against the ground truth) and the final coverage,
  consistency, completeness and Tracking Score are shown at the end. For the 6 scenario clips the replay
  uses exactly the scored configuration (replaying scenario 06 gives 0.98).
- **The six live readouts:** elapsed time / frame number, processing FPS, objects in view, unique objects
  seen, frame coverage (%), and ID switches (exact in replay, a proxy on the webcam). There is also a
  seventh readout: blobs found in this frame.
- **Detector mask view** (black/white) next to the camera, with a yellow box on every blob found, so you
  can see what the detector sees.
- **Settings in a form:** nothing restarts while you move a slider, only when you press *Apply / Start*.
  The webcam is opened once and reused, because re-opening it on every rerun crashed the server on Windows.
- All pipeline options can be switched from the sidebar: color space, histogram metric, Hungarian or
  greedy assignment, prediction, white-object filter, long-occlusion mode, re-identification, and the
  object-only settings.

### Webcam "object-only" mode (held objects)
The scored clips are recorded in a fixed way. A live webcam with a hand holding an object close to the
camera needs different settings (`tracker.webcam_config()`):

| Problem seen live | Fix |
|---|---|
| The arm and the object form one box | **The hand/arm is removed by skin color** (YCrCb: Cr 135–175, Cb 80–127). Unlike the tip trim, this works for any object size. |
| Noise IDs while the camera's auto-exposure settles (IDs starting at 11) | **Warm-up**: the first 45 frames only learn the background; a blob needs **6** frames in a row for an ID |
| An object held still fades into the background | **No background learning inside tracked boxes** (`freeze_bg_in_tracks`) |
| A pale object on a pale wall breaks into pieces | Threshold 18 instead of 25, holes inside blobs are filled, pieces within 20 px are glued |

Measured on a 20 s test clip (a phone and an earbuds case held in front of a wall, `clips/my_test.mp4`):
unique IDs dropped **from 18 to 8**, and the tracker reports exactly 2 objects in **75 %** of the frames
(was 53 %). The phone keeps **one ID for the whole clip**.

---

## 6. Bonus 2: motion prediction through long occlusions

Scenario 03's overlaps last only about 10 frames. To test much longer occlusions in a controlled way,
`make_occlusion_clips.py` builds 5 clips from our own footage. The background is the empty wall of
scenario 05, a "pillar" in the middle is the wooden picture frame of scenario 04, and the objects are the
pink and purple mugs cut out of scenario 03. The two mugs cross the picture in opposite directions at
2 px/frame and both go behind the pillar at the same time, so they also cross while hidden. Only the
pillar width changes, so only the hidden time changes: **0.3 / 1 / 2 / 3 / 4 s** fully hidden. Counting
the partly hidden frames, a track is really unseen for 56 to 166 frames. The ground truth is exact,
because we placed the mugs ourselves.

**New options** (all off by default; `tracker.LONG_OCCLUSION` turns them all on, and the dashboard has a
check box for it):
- `max_missed` 30 → 200: remember a lost track for 6.7 s.
- `pred_horizon` 10 → 1000: keep moving the predicted position for the whole gap.
- `gate_grow`: the matching gate grows by 0.4 % of the frame width per unseen frame.
- **Edge velocity** (`vel_guard`): learn the velocity from the box edge that moved most, not the box
  centre. Half behind the pillar, one edge is stuck, so the centre moves at half speed (measured: it drops
  from 2.0 to about 1.0 px/frame).
- `exit_kill`: delete a lost track as soon as its prediction leaves the picture.

**Mugs that come out with the same ID they went in with** (`run_occlusion_test.py`, full table in
`results/occlusion_test.md`, plot in `results/occlusion_test.png`):

| Variant | 0.3 s | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|---|
| A. scored config | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| B. long memory, no prediction | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| C. long memory, no prediction, growing gate | 0/2 (IDs swapped) | 0/2 (swapped) | 0/2 (swapped) | 0/2 (swapped) | 0/2 (swapped) |
| D. long memory + prediction (centre velocity) | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| E. D + edge velocity | 2/2 | 1/2 | 1/2 | 1/2 | 1/2 |
| F. D + growing gate | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| **G. full (all of the above)** | **2/2** | **2/2** | **2/2** | **2/2** | **2/2** |

The Tracking Score goes from about **0.81** (A–D) to **0.98** (F, G) on every clip.

- Memory alone does nothing: the lost track waits where it was last seen.
- Without prediction, a wider gate makes it worse: each mug comes out next to where the **other** mug
  vanished, so the two IDs are **swapped**. Only the direction of motion tells them apart.
- A centre-based velocity is biased low by the partial occlusion, so the guess falls short. Edge velocity
  removes the bias. The growing gate absorbs what is left. In an extra run with a smaller growth (0.001
  per frame), adding edge velocity kept both mugs at 4 s, and without it neither was kept. So edge
  velocity lets the gate stay tighter.
- **Trade-off:** with `LONG_OCCLUSION` on, scenario 03 drops from 0.796 to 0.695 and scenario 05 from
  0.819 to 0.785, because stale tracks with a big gate grab other people's blobs. That is why it is an
  option, not the default.

---

## 6b. Bonus 3: re-identification after leaving the picture

In the scored config an object that walks out of the picture is retired after 30 frames and comes back
with a **new** ID. `make_reentry_clips.py` builds 7 clips with exact ground truth from our own footage
(wall of scenario 05, the two mugs of scenario 03): both mugs walk out, the picture stays empty for
**1 / 3 / 6 / 10 s**, and they come back **from the opposite side and on the other lane**, 10 % bigger and
8 % darker. So each mug re-enters where the *other* one left. Three more clips bring back only the pink mug
plus a **new** object that must get a **new** ID: the red notebook (scenario 04), the lilac bottle
(scenario 05), and a look-alike "vase" (the purple mug stretched to twice its height: same colors).

**New options** (all off by default; `tracker.REENTRY_REID` turns them on, the dashboard has a
"Re-identification" check box and shows how many old IDs were given back):
- `reid_exit`: a track whose last box touched the **picture edge** (`reid_exit_border = 0.05`) and that was
  followed for 20+ frames is kept in a "gone" list for 30 s: ID, color histogram and size, both saved only
  while the object was **fully** inside the picture.
- When a new track is confirmed, it gets the gone ID with the closest histogram, if the distance is
  ≤ 0.5, the best beats the 2nd best by 0.05 (`reid_exit_margin`), and the size is within 1.5x
  (`reid_exit_size`, only the side the picture edge does not cut is compared). Otherwise it is new.

**Returning objects that get their old ID / objects that get another object's ID**
(`run_reentry_test.py`, `results/reentry_test.md`, `results/bonus_reidentification.md`):

| Variant | 1 s | 3 s | 6 s | 10 s | new notebook | new bottle | look-alike vase |
|---|---|---|---|---|---|---|---|
| A. scored config | 0/2 | 0/2 | 0/2 | 0/2 | 0/1 | 0/1 | 0/1 |
| B. by position (nearest exit) | 0/2, 2 wrong | 0/2, 2 wrong | 0/2, 2 wrong | 0/2, 2 wrong | 2 wrong | 2 wrong | 2 wrong |
| C. by color only | 2/2 | 2/2 | 2/2 | 2/2 | 1/1 | 1/1 | 1/1, **1 wrong** |
| **D. full (color + margin + size)** | **2/2** | **2/2** | **2/2** | **2/2** | **1/1** | **1/1** | **1/1, 0 wrong** |

The Tracking Score goes from **0.828 to 0.996** on the gap clips (4 IDs → 2, 2 switches → 0) and from
**0.938 to 0.996** on the new-object clips (4 IDs → 3).
- Position is the wrong cue: each mug comes back where the other left, so the IDs swap every time.
- Color separates the objects clearly: a returning mug, only partly in view and darker, scores 0.36-0.37
  against its own fingerprint, every other object 0.91 or more. The gap length does not matter.
- Color alone gives the look-alike vase the purple mug's ID (the Tracking Score cannot see this, because
  the vase was never labelled before, so we count "wrong old IDs" separately). The size check stops it.
- It works with the motion-prediction bonus on as well, and that bonus's results are unchanged.
- **On the 6 scored scenarios** with re-ID on: 5 are identical, 05 (a *different* object enters) still gets
  a new ID, and 03 gives 2 old IDs back (0.796 → 0.809). Mean 0.902 → 0.904. It stays **off** for the
  scored runs, so the official numbers above do not change.

**Which two bonuses to claim.** The task allows at most two. All three are implemented and kept behind
options, so the choice does not change any code: pick two of dashboard, motion prediction and
re-identification, and describe the third as extra work (or leave it out of the report).

---

## 7. Known limitations

- **Motion-based detection:** an object that stops moving for long is slowly learned into the background
  (except in webcam mode, where the background is frozen inside tracked boxes).
- **Crossing (03)** is still the weakest scenario: while two objects form one blob, their boxes are
  estimated, not measured.
- **Re-identification is off in the scored runs.** With the bonus option off (the default), an object that
  leaves the picture and comes back gets a new ID. With it on, the fingerprint is color + size only, so a
  new look-alike of the same size can take a gone object's ID (section 6b).
- **Skin-color hand removal** depends on the lighting and skin tone, and a skin-colored object (a
  pink or beige case) would be partly removed. Parts of the hand in shadow can still be boxed as small
  extra objects.
- **Constant velocity** assumes steady motion while hidden. An object that stops or turns behind an
  occluder will not be found. The long-occlusion clips use straight motion on purpose.
- The ground truth is sparse (every 10th frame) and drawn by hand; IoU 0.3 is a loose match.

---

## 8. How to run

```bash
pip install -r requirements.txt            # opencv-python, numpy, scipy, streamlit, matplotlib, ...

# live dashboard (webcam or replay)
streamlit run dashboard_app.py

# quick OpenCV preview window
python tracker.py --cam 0
python tracker.py --video clips/scenario_01_warmup.mp4

# score all 6 scenarios + full ablation study  -> results/
python run_ablation.py

# find where/why a scenario misses labelled objects
python diagnose.py --scenario 3

# record + label your own clip, then replay it in the dashboard for exact scores
python record_clip.py --out clips/my_test.mp4 --seconds 20
python annotate_gt.py --video clips/my_test.mp4

# bonus: long-occlusion test
python make_occlusion_clips.py
python run_occlusion_test.py

# bonus: re-identification test (objects leave the picture and come back)
python make_reentry_clips.py
python run_reentry_test.py
```

## 9. Files

| File | Purpose |
|---|---|
| `tracker.py` | the whole pipeline (`Config`, `Tracker`, scenario / webcam / long-occlusion presets) |
| `dashboard_app.py` | Streamlit live dashboard |
| `evaluate_tracking.py` | metrics and online scorer |
| `run_ablation.py` | per-scenario results and the 4 ablation sections |
| `diagnose.py`, `tune_merge.py` | debugging / tuning helpers |
| `record_clip.py`, `annotate_gt.py` | record clips and label ground truth |
| `make_occlusion_clips.py`, `run_occlusion_test.py` | bonus: long-occlusion test |
| `make_reentry_clips.py`, `run_reentry_test.py` | bonus: re-identification test |
| `clips/` | 6 scenario clips + `.gt.json`, plus 5 occlusion clips and 7 re-entry clips |
| `results/` | all tables and plots quoted above |
