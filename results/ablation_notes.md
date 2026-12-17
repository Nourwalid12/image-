# Ablation notes (why some rows show no change)

All overrides were checked in the code: every flag reaches its code path (verified by running each
variant on all 6 scenarios; the ones listed below are flat on **every** scenario, not just the one shown).

- **Frame-diff only (diff_thresh = 25): coverage 0.** Not a bug. At ~30 fps the change between two
  consecutive frames is only ~10-25 grey levels for normal hand speed, below the threshold, so the mask
  is empty. With the threshold lowered to 10 (second row) frame-diff finds blobs but only their moving
  edges, so the boxes are too small/fragmented and the score is still far below background subtraction.
  This is the evidence for choosing a running-average background.
- **Colour space (lab), histogram metric (correlation / intersection), greedy vs Hungarian,
  gate before/after histogram, hist_bins 4-32: no change on any scenario.** Our clips have at most
  2-3 objects that stay far apart except during the crossing, and the distance gate + split-merged
  blobs already decide every match. The histogram is only a tie-breaker (w_hist = 0.3), so how it is
  computed or compared does not change any assignment. Checked again with w_hist = 0.7 and with the
  gate switched off (gate_frac = 1.0): still no change (scenario 3 moves by at most 0.01).
- **No histogram matching on scenario 2 (look-alikes): no change.** Expected: the look-alike objects
  have the same colours, so the histogram cannot separate them anyway; position does the work.
  On scenario 3 (crossing) removing it costs 0.053.
- **No track retirement / max_missed on scenario 5: no change.** The score only looks at tracks that
  are matched in the current frame, and the evaluator does not penalise a new object that re-uses an
  old ID. A track that should have died is invisible in the score. On scenario 3 it matters
  (no retirement -0.066, max_missed = 2 -0.055), so those rows now use scenario 3.
- **Ghost removal:** only scenario 6 has an object in view when the background is learned, so only
  there does turning it off hurt (-0.019).
- **Blur order:** no effect on 1 and 6 (strong contrast), but blur AFTER / no blur hurts scenario 3
  (-0.149 / -0.099) and 4 (-0.049 / -0.063), so step-order now uses 3 and 4.
