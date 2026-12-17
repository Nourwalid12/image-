## Bonus: motion prediction through long occlusions

**Goal.** Scenario 03 only has short overlaps (about 10 frames). Here the test is whether constant-velocity
prediction keeps an object's ID when it is hidden for much longer.

**Test design (controlled, exact ground truth).** `make_occlusion_clips.py` builds 5 clips from our own
footage: the empty wall of scenario 05 as background, the wooden picture frame of scenario 04 stretched
into a "pillar" in the middle, and the pink and purple mugs cut out of scenario 03. The two mugs cross
the picture in opposite directions at a steady 2 px/frame and both go behind the pillar at the same time,
so they also cross each other while hidden. The only thing that changes between clips is the pillar
width, so the only thing that changes is the hidden time: 10, 30, 60, 90 and 120 frames (0.3 to 4 s)
fully hidden. A mug that is less than 40 % visible is not labelled. In practice the detector loses a mug
a little earlier, when its visible part drops below `min_area`. Counting those partly hidden frames, a
track is really unseen for 56 to 166 frames (1.9 to 5.5 s). Because we placed the mugs ourselves, the
ground truth is exact (every 5th frame) and no hand-labelling was needed. A little sensor noise and a
small hand wobble are added.

**What we changed** (all are `Config` fields, all OFF by default, so the 6 scored results do not change):

| Field | What it does | Why it is needed |
|---|---|---|
| `max_missed` 30 → 200 | remember a lost track for 6.7 s instead of 1 s | otherwise the track is deleted while still hidden |
| `pred_horizon` 10 → 1000 | keep moving the predicted position for the whole gap | the old code stopped the guess after 10 frames |
| `gate_grow` 0 → 0.004 | the matching gate grows by 0.4 % of the frame width per unseen frame | the longer an object is unseen, the less sure we are where it is |
| `vel_guard` | learn the velocity from the box **edge** that moved most, not the box centre | half behind the pillar, one edge is stuck at the pillar, so the visible centre moves at **half** speed. Measured: the centre velocity drops from 2.0 to about 1.0 px/frame just before the mug vanishes. |
| `exit_kill` | delete a lost track as soon as its prediction leaves the picture | an object that walked out of the picture should not stay alive for 6.7 s |

`tracker.LONG_OCCLUSION` holds these settings, and the dashboard has a "Long occlusions" check box.

**Results** (`run_occlusion_test.py`, full table in `results/occlusion_test.md`, plot in
`results/occlusion_test.png`). "Kept" = how many of the 2 mugs come out with the same ID they went in with.

| Variant | 0.3 s | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|---|
| A. scored config | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| B. long memory, no prediction | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| C. long memory, no prediction, growing gate | 0/2 (IDs **swapped**) | 0/2 (swapped) | 0/2 (swapped) | 0/2 (swapped) | 0/2 (swapped) |
| D. long memory + prediction (centre velocity) | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| E. D + edge velocity | 2/2 | 1/2 | 1/2 | 1/2 | 1/2 |
| F. D + growing gate | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| **G. full (D + edge velocity + growing gate + exit kill)** | **2/2** | **2/2** | **2/2** | **2/2** | **2/2** |

Tracking Score goes from about 0.81 (A to D) to 0.98 (F and G) on every clip.

**Interpretation.**
- *Memory alone does nothing* (B). The lost track stays where it was last seen, and the mug comes out
  on the other side of the pillar, far outside the gate, so it gets a new ID.
- *Without prediction, a wider gate is worse than useless* (C). Each mug comes out right next to where
  the OTHER mug was last seen, so the two IDs are swapped (2 switches, still only 2 unique IDs). This is
  exactly the case where prediction is needed: only the direction of motion tells the mugs apart.
- *Prediction with a biased velocity misses* (D). The centre-based velocity is about half the true speed,
  so after 56+ frames the guess falls short by more than the gate.
- *Edge velocity fixes the bias* (E). With a fixed gate it is enough for short gaps, but over longer gaps
  the small remaining errors (wobble, reappearing as a sliver) still push one mug out of the gate.
- *A gate that grows with the time unseen* (F, G) absorbs those errors. On these clips F alone already
  keeps both IDs. In an extra run with a smaller growth (0.001 per frame), adding edge velocity kept both
  mugs at 4 s, while without it neither mug was kept. So the edge velocity lets the gate stay tighter,
  which lowers the risk of grabbing the wrong object.

**Limits / trade-off (why it is OFF for the scored runs).** Constant velocity assumes the object keeps
moving the same way while hidden. A hand that stops or turns behind the occluder will not be found,
and the test clips use straight, steady motion on purpose. Keeping lost tracks alive longer also has a
cost on our scored clips. With `LONG_OCCLUSION` switched on, scenario 03 drops from 0.796 to 0.695 and
scenario 05 from 0.819 to 0.785, because stale tracks with a big gate grab blobs that belong to someone
else (arms crossing, a new object entering). So it is an option for scenes with long occlusions, not a
default.
