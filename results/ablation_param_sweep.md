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
