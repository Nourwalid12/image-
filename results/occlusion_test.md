### Long-occlusion test (bonus: motion prediction)

Two mugs cross the picture in opposite directions at 2 px/frame and pass behind a pillar at the same time (they also cross each other while hidden). Only the pillar width changes, so only the hidden time changes. Scenario 03's overlaps last about 10 frames. 2 objects per clip, so the ideal is kept 2/2, 0 ID switches and 2 unique IDs.

| Hidden | Variant | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Kept ID through occlusion | Unique IDs | Frames the kept track was unseen |
|---|---|---|---|---|---|---|---|---|---|
| 10 f (0.3 s) | A. scored config (predict <= 10 f, forget after 30 f) | 0.818 | 0.982 | 0.981 | 0.491 | 2 | 0/2 | 4 | - |
| 10 f (0.3 s) | B. long memory, NO prediction | 0.818 | 0.982 | 0.981 | 0.491 | 2 | 0/2 | 4 | - |
| 10 f (0.3 s) | C. long memory, NO prediction, growing gate | 0.818 | 0.982 | 0.981 | 0.491 | 2 | 0/2 | 2 | - |
| 10 f (0.3 s) | D. long memory + prediction (centre velocity) | 0.818 | 0.982 | 0.981 | 0.491 | 2 | 0/2 | 4 | - |
| 10 f (0.3 s) | E. D + edge velocity | 0.988 | 0.982 | 1.000 | 0.982 | 0 | 2/2 | 2 | 56 |
| 10 f (0.3 s) | F. D + growing gate (no edge velocity) | 0.988 | 0.982 | 1.000 | 0.982 | 0 | 2/2 | 2 | 56 |
| 10 f (0.3 s) | G. FULL: D + edge velocity + growing gate + exit kill | 0.988 | 0.982 | 1.000 | 0.982 | 0 | 2/2 | 2 | 56 |
| 30 f (1.0 s) | A. scored config (predict <= 10 f, forget after 30 f) | 0.814 | 0.971 | 0.980 | 0.490 | 2 | 0/2 | 4 | - |
| 30 f (1.0 s) | B. long memory, NO prediction | 0.814 | 0.971 | 0.980 | 0.490 | 2 | 0/2 | 4 | - |
| 30 f (1.0 s) | C. long memory, NO prediction, growing gate | 0.814 | 0.971 | 0.980 | 0.490 | 2 | 0/2 | 2 | - |
| 30 f (1.0 s) | D. long memory + prediction (centre velocity) | 0.814 | 0.971 | 0.980 | 0.490 | 2 | 0/2 | 4 | - |
| 30 f (1.0 s) | E. D + edge velocity | 0.894 | 0.971 | 0.990 | 0.721 | 1 | 1/2 | 3 | 77 |
| 30 f (1.0 s) | F. D + growing gate (no edge velocity) | 0.981 | 0.971 | 1.000 | 0.971 | 0 | 2/2 | 2 | 77 |
| 30 f (1.0 s) | G. FULL: D + edge velocity + growing gate + exit kill | 0.981 | 0.971 | 1.000 | 0.971 | 0 | 2/2 | 2 | 77 |
| 60 f (2.0 s) | A. scored config (predict <= 10 f, forget after 30 f) | 0.811 | 0.967 | 0.977 | 0.489 | 2 | 0/2 | 4 | - |
| 60 f (2.0 s) | B. long memory, NO prediction | 0.811 | 0.967 | 0.977 | 0.489 | 2 | 0/2 | 4 | - |
| 60 f (2.0 s) | C. long memory, NO prediction, growing gate | 0.811 | 0.967 | 0.977 | 0.489 | 2 | 0/2 | 2 | - |
| 60 f (2.0 s) | D. long memory + prediction (centre velocity) | 0.811 | 0.967 | 0.977 | 0.489 | 2 | 0/2 | 4 | - |
| 60 f (2.0 s) | E. D + edge velocity | 0.891 | 0.967 | 0.989 | 0.717 | 1 | 1/2 | 3 | 107 |
| 60 f (2.0 s) | F. D + growing gate (no edge velocity) | 0.978 | 0.967 | 1.000 | 0.967 | 0 | 2/2 | 2 | 107 |
| 60 f (2.0 s) | G. FULL: D + edge velocity + growing gate + exit kill | 0.978 | 0.967 | 1.000 | 0.967 | 0 | 2/2 | 2 | 107 |
| 90 f (3.0 s) | A. scored config (predict <= 10 f, forget after 30 f) | 0.812 | 0.974 | 0.974 | 0.487 | 2 | 0/2 | 4 | - |
| 90 f (3.0 s) | B. long memory, NO prediction | 0.812 | 0.974 | 0.974 | 0.487 | 2 | 0/2 | 4 | - |
| 90 f (3.0 s) | C. long memory, NO prediction, growing gate | 0.812 | 0.974 | 0.974 | 0.487 | 2 | 0/2 | 2 | - |
| 90 f (3.0 s) | D. long memory + prediction (centre velocity) | 0.812 | 0.974 | 0.974 | 0.487 | 2 | 0/2 | 4 | - |
| 90 f (3.0 s) | E. D + edge velocity | 0.895 | 0.974 | 0.987 | 0.725 | 1 | 1/2 | 3 | 136 |
| 90 f (3.0 s) | F. D + growing gate (no edge velocity) | 0.983 | 0.974 | 1.000 | 0.975 | 0 | 2/2 | 2 | 136 |
| 90 f (3.0 s) | G. FULL: D + edge velocity + growing gate + exit kill | 0.983 | 0.974 | 1.000 | 0.975 | 0 | 2/2 | 2 | 136 |
| 120 f (4.0 s) | A. scored config (predict <= 10 f, forget after 30 f) | 0.808 | 0.970 | 0.969 | 0.485 | 2 | 0/2 | 4 | - |
| 120 f (4.0 s) | B. long memory, NO prediction | 0.808 | 0.970 | 0.969 | 0.485 | 2 | 0/2 | 4 | - |
| 120 f (4.0 s) | C. long memory, NO prediction, growing gate | 0.808 | 0.970 | 0.969 | 0.485 | 2 | 0/2 | 2 | - |
| 120 f (4.0 s) | D. long memory + prediction (centre velocity) | 0.808 | 0.970 | 0.969 | 0.485 | 2 | 0/2 | 4 | - |
| 120 f (4.0 s) | E. D + edge velocity | 0.892 | 0.970 | 0.984 | 0.721 | 1 | 1/2 | 3 | 166 |
| 120 f (4.0 s) | F. D + growing gate (no edge velocity) | 0.980 | 0.970 | 1.000 | 0.971 | 0 | 2/2 | 2 | 166 |
| 120 f (4.0 s) | G. FULL: D + edge velocity + growing gate + exit kill | 0.980 | 0.970 | 1.000 | 0.971 | 0 | 2/2 | 2 | 166 |
