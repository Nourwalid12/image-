# Track Challenge Report

**Group members:** ...   **Date:** ...

## 1. Main pipeline
Describe each stage and WHY you chose it (this is the "Pipeline design & reasoning" mark).
- **Detect:** running-average background subtraction on color (max change over B,G,R), global-brightness compensation, threshold, open/close, contours, minimum area.
- **Represent:** HSV hue-saturation histogram (16x16 bins) of the blob's own pixels, L1-normalised. Why: brightness (V) is left out so lamp changes matter less.
- **Associate:** cost = 0.5 * Bhattacharyya distance + 0.5 * normalised centroid distance (to the *predicted* position); Hungarian assignment; matches rejected above cost 0.6 or beyond the distance gate.
- **Manage tracks:** a track gets an ID after 3 matches in a row; dies after 30 missed frames; histogram adapts slowly (EMA 0.3).
- **Refine:** constant-velocity prediction keeps a track alive through short occlusions.
- Final parameter values and how you picked them: ...

## 2. Evaluation method
Detection coverage (IoU >= 0.3), ID consistency, track completeness, Tracking Score. Weighting used: ...  Why: ...
(Coverage is counted per ground-truth box, which is stricter than "frame has at least one box".)

## 3. Per-scenario results
Paste `results/per_scenario.md` here. Overall Tracking Score: ...

## 4. Ablation study  (paste from results/ablation_*.md, then interpret each)
### 4.1 Leave one out
Expected to break -> which scenario -> what actually happened -> why.
### 4.2 Swap the method
### 4.3 Parameter sweep  (include the sweep_*.png plots)
### 4.4 Step order

## 5. Discussion
- Which scenarios were hardest and why (link to the ablation evidence).
- Known limitations (objects that stop moving fade into the background; merged blobs during crossing; ...).
- What you would change next.

## 6. Experiment log
| # | What changed | Scenario | Result | Decision |
|---|---|---|---|---|
| 1 | | | | |
