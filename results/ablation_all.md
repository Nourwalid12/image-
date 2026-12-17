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


### swap_method

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| color space = hsv (default) | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.59 |
| color space = rgb | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.24 |
| color space = lab (a,b only) | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.24 |
| metric = bhattacharyya (default) | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.59 |
| metric = correlation | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.81 |
| metric = intersection | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 27.40 |
| association = hungarian (default) | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.59 |
| association = greedy | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 27.41 |
| association = hungarian (default) | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.67 |
| association = greedy | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 25.85 |
| lighting = gain (default) | 04 | 0.951 | 0.926 | 1.000 | 0.926 | 0 | 25.17 |
| lighting = shift | 04 | 0.893 | 0.893 | 0.983 | 0.803 | 2 | 24.00 |
| color space = hsv (default) | 04 | 0.951 | 0.926 | 1.000 | 0.926 | 0 | 25.17 |
| color space = rgb | 04 | 0.940 | 0.926 | 0.992 | 0.902 | 1 | 24.58 |
| color space = lab (a,b only) | 04 | 0.951 | 0.926 | 1.000 | 0.926 | 0 | 25.10 |


### param_sweep

#### hist_bins

![sweep hist_bins](sweep_hist_bins.png)

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| hist_bins = 4 | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 31.07 |
| hist_bins = 8 | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 31.25 |
| hist_bins = 16 | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 31.18 |
| hist_bins = 32 | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 30.20 |
| hist_bins = 64 | 05 | 0.779 | 0.750 | 0.987 | 0.599 | 1 | 29.35 |

#### max_cost

![sweep max_cost](sweep_max_cost.png)

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| max_cost = 0.2 | 06 | 0.656 | 0.881 | 0.854 | 0.233 | 12 | 30.53 |
| max_cost = 0.3 | 06 | 0.761 | 0.940 | 0.939 | 0.403 | 5 | 30.11 |
| max_cost = 0.4 | 06 | 0.863 | 0.976 | 0.963 | 0.651 | 3 | 31.47 |
| max_cost = 0.6 | 06 | 0.910 | 0.976 | 0.988 | 0.767 | 1 | 32.60 |
| max_cost = 0.8 | 06 | 0.985 | 0.988 | 1.000 | 0.967 | 0 | 32.51 |
| max_cost = 1.0 | 06 | 0.985 | 0.988 | 1.000 | 0.967 | 0 | 30.76 |

#### min_area

![sweep min_area](sweep_min_area.png)

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| min_area = 300 | 01 | 0.723 | 0.713 | 0.970 | 0.485 | 4 | 26.63 |
| min_area = 600 | 01 | 0.765 | 0.824 | 0.963 | 0.507 | 5 | 26.94 |
| min_area = 900 | 01 | 0.858 | 0.853 | 0.993 | 0.728 | 1 | 26.65 |
| min_area = 1500 | 01 | 0.853 | 0.846 | 0.993 | 0.721 | 1 | 26.63 |
| min_area = 2500 | 01 | 0.946 | 0.919 | 1.000 | 0.919 | 0 | 26.41 |
| min_area = 3000 | 01 | 0.946 | 0.919 | 1.000 | 0.919 | 0 | 26.62 |
| min_area = 4000 | 01 | 0.931 | 0.897 | 1.000 | 0.897 | 0 | 27.03 |

#### max_missed

![sweep max_missed](sweep_max_missed.png)

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| max_missed = 2 | 03 | 0.741 | 0.697 | 0.967 | 0.559 | 5 | 25.52 |
| max_missed = 5 | 03 | 0.750 | 0.697 | 0.973 | 0.579 | 4 | 25.87 |
| max_missed = 10 | 03 | 0.750 | 0.697 | 0.973 | 0.579 | 4 | 26.24 |
| max_missed = 15 | 03 | 0.750 | 0.697 | 0.973 | 0.579 | 4 | 25.47 |
| max_missed = 30 | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.67 |
| max_missed = 60 | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.37 |


### step_order

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| centroid gate BEFORE histogram (default) | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.59 |
| centroid gate AFTER histogram | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.86 |
| blur BEFORE subtraction (default) | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.67 |
| blur AFTER subtraction | 03 | 0.647 | 0.612 | 0.973 | 0.355 | 4 | 25.76 |
| no blur | 03 | 0.697 | 0.684 | 0.953 | 0.454 | 7 | 26.92 |
| centroid gate BEFORE histogram (default) | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.67 |
| centroid gate AFTER histogram | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.45 |
| blur BEFORE subtraction (default) | 04 | 0.951 | 0.926 | 1.000 | 0.926 | 0 | 25.17 |
| blur AFTER subtraction | 04 | 0.902 | 0.885 | 0.992 | 0.828 | 1 | 26.13 |
| no blur | 04 | 0.888 | 0.844 | 0.992 | 0.828 | 1 | 24.74 |
