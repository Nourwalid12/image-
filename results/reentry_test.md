### Re-entry test (bonus: re-identification)

Objects leave the picture and come back from the OPPOSITE side, on the other lane, 10 % bigger and 8 % darker (`make_reentry_clips.py`). Ground truth keeps the same gt_id for a returning object. Ideal: every returning object back with its old ID, 0 wrong old IDs, unique IDs = number of different objects.

| Clip | Out of picture | Variant | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Back with old ID | Wrong old ID | Unique IDs (ideal) |
|---|---|---|---|---|---|---|---|---|---|---|
| reentry_gap030 | 1 s | A. scored config (no re-ID) | 0.828 | 0.994 | 0.989 | 0.500 | 2 | 0/2 | 0 | 4 (2) |
| reentry_gap030 | 1 s | B. re-ID by position (nearest exit point) | 0.828 | 0.994 | 0.989 | 0.500 | 2 | 0/2 | 2 | 2 (2) |
| reentry_gap030 | 1 s | C. re-ID by color only (no size check, no margin) | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap030 | 1 s | D. FULL: color + margin + size check | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap030 | 1 s | E. D + long-occlusion bonus on too | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap090 | 3 s | A. scored config (no re-ID) | 0.828 | 0.994 | 0.989 | 0.500 | 2 | 0/2 | 0 | 4 (2) |
| reentry_gap090 | 3 s | B. re-ID by position (nearest exit point) | 0.828 | 0.994 | 0.989 | 0.500 | 2 | 0/2 | 2 | 2 (2) |
| reentry_gap090 | 3 s | C. re-ID by color only (no size check, no margin) | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap090 | 3 s | D. FULL: color + margin + size check | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap090 | 3 s | E. D + long-occlusion bonus on too | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap180 | 6 s | A. scored config (no re-ID) | 0.828 | 0.994 | 0.989 | 0.500 | 2 | 0/2 | 0 | 4 (2) |
| reentry_gap180 | 6 s | B. re-ID by position (nearest exit point) | 0.828 | 0.994 | 0.989 | 0.500 | 2 | 0/2 | 2 | 2 (2) |
| reentry_gap180 | 6 s | C. re-ID by color only (no size check, no margin) | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap180 | 6 s | D. FULL: color + margin + size check | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap180 | 6 s | E. D + long-occlusion bonus on too | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap300 | 10 s | A. scored config (no re-ID) | 0.828 | 0.994 | 0.989 | 0.500 | 2 | 0/2 | 0 | 4 (2) |
| reentry_gap300 | 10 s | B. re-ID by position (nearest exit point) | 0.828 | 0.994 | 0.989 | 0.500 | 2 | 0/2 | 2 | 2 (2) |
| reentry_gap300 | 10 s | C. re-ID by color only (no size check, no margin) | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap300 | 10 s | D. FULL: color + margin + size check | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_gap300 | 10 s | E. D + long-occlusion bonus on too | 0.996 | 0.994 | 1.000 | 0.994 | 0 | 2/2 | 0 | 2 (2) |
| reentry_newobject | 3 s | A. scored config (no re-ID) | 0.938 | 0.994 | 0.994 | 0.826 | 1 | 0/1 | 0 | 4 (3) |
| reentry_newobject | 3 s | B. re-ID by position (nearest exit point) | 0.938 | 0.994 | 0.994 | 0.826 | 1 | 0/1 | 2 | 2 (3) |
| reentry_newobject | 3 s | C. re-ID by color only (no size check, no margin) | 0.996 | 0.994 | 1.000 | 0.992 | 0 | 1/1 | 0 | 3 (3) |
| reentry_newobject | 3 s | D. FULL: color + margin + size check | 0.996 | 0.994 | 1.000 | 0.992 | 0 | 1/1 | 0 | 3 (3) |
| reentry_newobject | 3 s | E. D + long-occlusion bonus on too | 0.996 | 0.994 | 1.000 | 0.992 | 0 | 1/1 | 0 | 3 (3) |
| reentry_newbottle | 3 s | A. scored config (no re-ID) | 0.938 | 0.994 | 0.994 | 0.826 | 1 | 0/1 | 0 | 4 (3) |
| reentry_newbottle | 3 s | B. re-ID by position (nearest exit point) | 0.938 | 0.994 | 0.994 | 0.826 | 1 | 0/1 | 2 | 2 (3) |
| reentry_newbottle | 3 s | C. re-ID by color only (no size check, no margin) | 0.996 | 0.994 | 1.000 | 0.992 | 0 | 1/1 | 0 | 3 (3) |
| reentry_newbottle | 3 s | D. FULL: color + margin + size check | 0.996 | 0.994 | 1.000 | 0.992 | 0 | 1/1 | 0 | 3 (3) |
| reentry_newbottle | 3 s | E. D + long-occlusion bonus on too | 0.996 | 0.994 | 1.000 | 0.992 | 0 | 1/1 | 0 | 3 (3) |
| reentry_lookalike | 3 s | A. scored config (no re-ID) | 0.938 | 0.994 | 0.994 | 0.826 | 1 | 0/1 | 0 | 4 (3) |
| reentry_lookalike | 3 s | B. re-ID by position (nearest exit point) | 0.938 | 0.994 | 0.994 | 0.826 | 1 | 0/1 | 2 | 2 (3) |
| reentry_lookalike | 3 s | C. re-ID by color only (no size check, no margin) | 0.996 | 0.994 | 1.000 | 0.992 | 0 | 1/1 | 1 | 2 (3) |
| reentry_lookalike | 3 s | D. FULL: color + margin + size check | 0.996 | 0.994 | 1.000 | 0.992 | 0 | 1/1 | 0 | 3 (3) |
| reentry_lookalike | 3 s | E. D + long-occlusion bonus on too | 0.996 | 0.994 | 1.000 | 0.992 | 0 | 1/1 | 0 | 3 (3) |
