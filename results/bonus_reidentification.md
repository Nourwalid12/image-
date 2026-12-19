## Bonus: re-identification (an object that leaves the picture and comes back keeps its old ID)

**Goal.** In the scored config, an object that walks out of the picture is retired after 30 frames,
and when it comes back it is a brand-new track with a brand-new ID. The only re-ID we had was after a
lamp switch. Here the test is whether the tracker can recognise an object that **fully left the
picture** and later **re-enters**, and give it its **old ID**, while a **new** object still gets a
**new** ID.

**Test design (controlled, exact ground truth).** `make_reentry_clips.py` builds 7 clips from our own
footage, the same way as the long-occlusion clips: the empty wall of scenario 05 as background, the pink
and purple mugs cut out of scenario 03, and three objects that were never seen before (the red notebook
of scenario 04, the lilac bottle of scenario 05, and a "vase": the purple mug's own picture stretched to
twice its height, so exactly the same colors with a different shape).

1. Phase 1: the pink mug crosses left to right on the top lane, the purple mug right to left on the
   middle lane, and both walk **out** of the picture.
2. Gap: the picture is empty for 1, 3, 6 or 10 s.
3. Phase 2: they come back **from the opposite side and on the other lane**. The pink mug now enters
   from the left, where the purple one left. So "the old ID that left nearest to here" gives each mug
   the **other** mug's ID, and only the appearance can tell them apart. Coming back, they are also
   10 % bigger (closer to the camera) and 8 % darker.

In the three "new object" clips only the pink mug comes back, and a new object comes in instead of the
purple mug. It must get a **new** ID. Because we placed every object ourselves, the ground truth is
exact (every 5th frame). A returning object keeps its gt_id, so giving it a new ID costs an ID switch.

**What we added** (`Config` fields, all OFF by default, so the 6 scored results do not change;
`tracker.REENTRY_REID` turns it on, and the dashboard has a "Re-identification" check box):

| Field | What it does | Why it is needed |
|---|---|---|
| `reid_exit` | keep a "gone" list: ID, color histogram, size, where and when it left | a retired track used to be forgotten completely |
| `reid_exit_border` 0.05 | only a track whose last box touched the picture edge counts as "left" | an object that stops and fades into the wall, or hides behind something, did not leave |
| `reid_exit_min_hits` 20 | only objects followed for real for 20+ frames are remembered | 1-2 s noise blobs should not hold an ID |
| fingerprint while fully inside (`core_hist`, `core_wh`) | the histogram and size are saved only while the box does not touch the edge | half out of the picture, the histogram and size are of a piece of the object |
| `reid_exit_max_dist` 0.5 | the new track's histogram must be this close to the old one | same "trustworthy match" line the tracker already uses to update a histogram |
| `reid_exit_margin` 0.05 | the best old ID must beat the 2nd best by this much | two gone objects that look alike: give a new ID instead of guessing |
| `reid_exit_size` 1.5 | the size may differ at most 1.5x; only the side the picture edge does not cut is compared | same colors, different shape (the vase) is a different object |
| `reid_exit_memory` 900 | the gone list is kept for 30 s | |

The decision is made once, when a new track is confirmed (after 3 frames), so the returning object never
shows a wrong ID first. It also covers a track that is lost but not retired yet (it came back within 1 s).
The lamp-switch re-ID runs first and is unchanged.

**Results** (`run_reentry_test.py`, full table in `results/reentry_test.md`, plot in
`results/reentry_test.png`). "Back" = returning objects that get their old ID. "Wrong" = objects that
get an ID that belonged to a **different** object (the dangerous error).

| Variant | 1 s | 3 s | 6 s | 10 s | new notebook | new bottle | look-alike vase |
|---|---|---|---|---|---|---|---|
| A. scored config (no re-ID) | 0/2 back | 0/2 | 0/2 | 0/2 | 0/1 | 0/1 | 0/1 |
| B. re-ID by position (nearest exit point) | 0/2, **2 wrong** | 0/2, 2 wrong | 0/2, 2 wrong | 0/2, 2 wrong | 0/1, 2 wrong | 0/1, 2 wrong | 0/1, 2 wrong |
| C. re-ID by color only (no size check, no margin) | 2/2 | 2/2 | 2/2 | 2/2 | 1/1 | 1/1 | 1/1, **1 wrong** |
| **D. full (color + margin + size check)** | **2/2** | **2/2** | **2/2** | **2/2** | **1/1** | **1/1** | **1/1, 0 wrong** |
| E. D + long-occlusion bonus on | 2/2 | 2/2 | 2/2 | 2/2 | 1/1 | 1/1 | 1/1 |

| Clip | Tracking Score A → D | ID switches A → D | Unique IDs A → D (ideal) |
|---|---|---|---|
| 1 / 3 / 6 / 10 s gap | 0.828 → **0.996** | 2 → 0 | 4 → 2 (2) |
| new notebook / new bottle / look-alike vase | 0.938 → **0.996** | 1 → 0 | 4 → 3 (3) |

**Interpretation.**
- *Without re-ID* (A) every returning mug gets a new ID: 4 IDs for 2 mugs, 2 switches, completeness drops.
- *Position is the wrong cue* (B). Each mug comes back where the **other** one left, so the IDs are
  swapped every time (2 wrong), and the new notebook, bottle and vase take a mug's ID. The Tracking Score
  does not even move (0.828), because a wrong old ID is still an ID switch.
- *Color works* (C, D). The pink mug, only partly in the picture and 8 % darker, scores 0.36-0.37
  against its own fingerprint; every other object scores 0.91 or more. The gap length does not matter
  (1 to 10 s give the same result), because the fingerprint does not change while the object is away.
- *Color alone is fooled by a look-alike* (C). The vase has exactly the purple mug's colors (distance
  0.26), so color-only re-ID gives it the purple mug's ID. The Tracking Score cannot see this mistake
  (the vase was never labelled before, so there is no "switch"), which is why we count wrong old IDs
  separately. The size check (D) sees that the vase is twice as tall (186 vs 95 px) and gives it a new ID.
- *It works together with the motion-prediction bonus* (E: same numbers). The long-occlusion results are
  unchanged when re-ID is off (G: 2/2 kept on all 5 clips, same scores as before).

**On the 6 scored scenarios** (`results/reentry_scenarios.md`): with re-ID on, 5 of the 6 scenarios give
exactly the same numbers. Scenario 05 (one object leaves, a **different** one enters) correctly gets a
new ID. Scenario 03 gives 2 old IDs back (an arm that leaves the picture and comes back) and goes from
0.796 to 0.809 (5 → 4 ID switches, unique IDs 20 → 18). Mean 0.902 → 0.904. We still keep it OFF for
the scored runs, so the official numbers stay exactly as they were. On the live webcam test clip
(`clips/my_test.mp4`, no ground truth) unique IDs go from 8 to 6 with re-ID on.

**Limits.**
- It is a color + size fingerprint. Two objects with the same colors **and** the same size (the two white
  mugs of scenario 02) cannot be told apart. If both have left, the margin rule gives a new ID instead of
  guessing. If one has left and a NEW look-alike of the same size comes in, it gets the gone one's ID. Our clips do not test
  the margin rule (no two look-alikes leave together).
- An object that comes back under very different light, or turned so that another color faces the camera,
  can score above 0.5 and get a new ID.
- "Left the picture" means the last box touched the edge. An object that vanishes in the middle of the
  picture (behind a door) is not remembered: that is the long-occlusion bonus's job.
- The test clips are composed (pasted objects on a real wall) so that the ground truth is exact, like the
  long-occlusion clips. The objects keep their shape while away (only scale and brightness change).
