### leave_one_out

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| no background subtraction (frame-diff only) | 01 | 0.333 | 0.000 | 1.000 | 0.000 | 0 | 23.47 |
| frame-diff only, threshold lowered to 10 | 01 | 0.350 | 0.051 | 0.978 | 0.022 | 3 | 23.70 |
| no gluing of left-over pieces | 01 | 0.929 | 0.919 | 0.985 | 0.882 | 2 | 26.14 |
| no histogram matching (centroid only) | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 25.78 |
| no gluing of left-over pieces | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.41 |
| no background subtraction (frame-diff only) | 03 | 0.333 | 0.000 | 1.000 | 0.000 | 0 | 23.29 |
| frame-diff only, threshold lowered to 10 | 03 | 0.366 | 0.072 | 0.980 | 0.046 | 3 | 24.25 |
| no histogram matching (centroid only) | 03 | 0.743 | 0.678 | 0.967 | 0.586 | 5 | 26.73 |
| no track retirement | 03 | 0.730 | 0.678 | 0.953 | 0.559 | 7 | 27.11 |
| no merged-blob splitting | 03 | 0.572 | 0.474 | 0.967 | 0.276 | 5 | 27.03 |
| no gluing of left-over pieces | 03 | 0.774 | 0.750 | 0.960 | 0.612 | 6 | 26.68 |
| no lighting compensation | 04 | 0.929 | 0.926 | 0.983 | 0.877 | 2 | 23.77 |
| no fast re-learn after lamp switch | 04 | 0.918 | 0.877 | 1.000 | 0.877 | 0 | 25.58 |
| no ghost removal | 04 | 0.951 | 0.926 | 1.000 | 0.926 | 0 | 16.51 |
| no gluing of left-over pieces | 04 | 0.822 | 0.828 | 0.967 | 0.672 | 4 | 25.29 |
| no re-ID after lamp switch | 04 | 0.929 | 0.926 | 0.983 | 0.877 | 2 | 26.58 |
| no track retirement | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 30.96 |
| no ghost removal | 06 | 0.966 | 0.952 | 1.000 | 0.945 | 0 | 20.39 |
