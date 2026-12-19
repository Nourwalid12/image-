# TRACK CHALLENGE PROJECT

## Multi-Object Tracking Using Classical Computer Vision

**Student name:** Hana Hazem 221000313 - Nour Walid 221000936 - Kenzy Baher 221010290

## 1. Introduction and objectives

Multi-object tracking is a computer vision technique to detect multiple objects as they move through a video. The main purpose is to recognize each object across different frames by assigning each object a unique ID. This can be difficult when objects look similar, overlap, move quickly, or when lightning changes. In this project we developed a tracking system using classic computer vision techniques including background subtraction, color histograms, and distance-based matching. The system also includes a dashboard to display the tracked objects and tracking information while the video is running.

## 2. Tracking pipeline

### 2.1 System overview

The system receives video frames from the web cam or recorded video then it processes each frame to detect the moving objects. After that, it extracts information about each detected object, matches matches it with existing tracks, and assigns new IDs when new objects appear or updates existing tracks

### 2.2 Detection and object representation

The system detects the objects by:

1. Background subtraction: The system compares the current frame with the background to identify changes.
2. Moving regions: These changes help identify areas containing moving objects.
3. Blobs: The detected regions are then represented as blobs with bounding boxes.
4. Color Histograms: The system extracts color information from the detected regions.
5. Purpose: This information helps the tracker distinguish between objects when matching them across frames

Before background subtraction, the system applies Gaussian blur with a 5x5 kernel to reduce image noise. Moreover, morphological opening and closing are used to remove small noise region improving the detected blobs. Each detected object is represented using and HSV color histogram with 16x16 bins which helps the tracker compare objects across frames.

![](report_images/dashboard_1.png)

### 2.3 Data association and track management

After the system detects the object. First, the system compares new detections with objects that were already tracked. Then, the system uses the positions of objects to find the closest possible match, if a detection doesn't match an existing track the system creates a new ID. Also, if an object disappears temporarily, the tracker can keep its track for a limited number of frames before retiring it.

1. Hungarian algorithm: The tracker uses the Hungarian algorithm to assign detections to existing tracks based on matching costs. To match a new blob with an existing track, we calculate a cost using both colour and position. We give the histogram distance a weight of 0.3 and the centroid distance a weight of 0.7. we chose to give position more weight because some objects have similar colours. The tracker rejects detections that are farther than 25% of the frame width from the predicted position. It then uses the Hungarian algorithm to find the best overall matching. Matches with a cost above 0.6 are rejected.
2. Colour matching: It compares colour histograms as well as object positions to help maintain object identities.
3. Track confirmation: A new track is confirmed after 3 consecutive detections.
4. Track retirement: A track is removed after 30 consecutive missed frames in the default configuration.
5. Motion prediction: we used constant velocity prediction to estimate where an object would move next by using the object's last movement to predict its position.
6. Handling overlapping objects: when 2 objects overlap or cross, the detecter can see them as one large blob. Therefore, to handle this we added a method that uses the predicted positions of existing tracks to create separate boxes and this helps the tracker keep the original IDs during a short lap but these boxes are estimated, so they may be less accurate while the objects are crossing.

### 2.4 Dashboard

The Dashboard displays the video from the webcam or a recorded video. Bounding boxes appear around the detected objects and each object has a unique ID. It also displays FPS and frame number, it shows the number of objects that are currently visible and the total unique IDs, and it shows frame coverage and ID switches.

### 2.5 Evaluation Method

1. The project uses ground-truth bounding boxes to evaluate the tracker
2. A prediction is considered a match when its IoU with a ground-truth box is at least 0.3
3. Detection coverage measures how many ground-truth boxes were successfully detected
4. ID consistency measures how well the tracker maintains object identities
5. Track completeness measures how consistently an object keeps the same ID.
6. ID consistency is calculated as 1 minus the number of ID switches divided by the number of opportunities to switch
7. The Tracking Score is calculated as the average of detection coverage, ID consistency, and track completeness
8. Ground-truth annotations are provided every 10th frame of each video

## 3. Per-scenario results

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| scenario 01 warmup | 01 | 0.946 | 0.919 | 1.000 | 0.919 | 0 | 26.62 |
| scenario 02 lookalikes | 02 | 0.916 | 0.883 | 0.993 | 0.870 | 1 | 26.59 |
| scenario 03 crossing | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.67 |
| scenario 04 lighting | 04 | 0.951 | 0.926 | 1.000 | 0.926 | 0 | 25.17 |
| scenario 05 revolving | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 31.18 |
| scenario 06 quickhands | 06 | 0.985 | 0.988 | 1.000 | 0.967 | 0 | 32.51 |

**Overall Tracking Score (mean of 6 scenarios): 0.902**  (weights coverage/consistency/completeness = (1, 1, 1))

**Scenario 01: Warm up:**
The tracker achieved a score of 0.946 in this scenario where the objects moved at a steady pace with good lighting, no overlap or any obstacles which made detection and ID matching easier.

**Scenario 02: Look alikes:**
This scenario achieved a score of 0.916. since the objects had similar colors, their histograms were less useful for distinguishing them. Therefore, the tracker relied more on their positions to maintain the correct IDs.

**Scenario 03: Crossing paths:**
This scenario achieved the lowest score of 0.796, with 5 ID switches. When the objects crossed, the detector sometimes combined them into one blob so the tracker created separate boxes and this helps the tracker keep the original IDs during a short lap but these boxes are estimated, so they may be less accurate while the objects are crossing.

**Scenario 04: Lights out, lights on:**
It achieved a score of 0.951. the lighting compensation helped the tracker handle the change in brightness when the lamp was switched. This reduced the effort of the lighting change on detection.

**Scenario 05: Revolving door:**
It achieved a score of 0.819. when one object left and another entered, the tracker needed several frames to confirm the new track. This reduced detection coverage and track completeness.

**Scenario 06: Quick hands:**
It achieved the highest score of 0.985, with no ID switches. Arm trimming and a wider matching distance helped the tracker handle fast movement.

Therefore, our overall score is 0.902.

## 4. Ablation study

The ablation study we did was to study when we remove or change one part of the tracking system how would this affect its performance

### 4.1 Leave-one-out experiments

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

We removed one part of the tracker at a time to see how much it affected the score.

**Background subtraction**
Removing it dropped the score in Scenario 01 from 0.946 to 0.333. The tracker struggled to detect the full objects using frame differencing alone.

**Merged-blob splitting**
In Scenario 03, the score dropped from 0.796 to 0.572. Splitting merged blobs helped the tracker keep both objects separate during the crossing.

**Histogram matching**
Without histogram matching, Scenario 03 scored 0.743 instead of 0.796. Scenario 02 stayed at 0.916, probably because the objects had similar colors.

**Track retirement**
Keeping old tracks lowered the Scenario 03 score from 0.796 to 0.730. Scenario 05 showed no change.

**Lighting compensation and ghost removal**
Removing lighting compensation lowered the Scenario 04 score from 0.951 to 0.929. Removing ghost removal lowered the Scenario 06 score from 0.985 to 0.966.

**Joining nearby pieces**
When we turned this step off, Scenario 04 dropped from 0.951 to 0.822. Joining the pieces helped when the lighting change caused objects to appear in separate parts.

Overall, we found that blob splitting was especially useful during crossings, while joining pieces helped most during lighting changes.

### 4.2 Method swaps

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

We tried different methods to see which ones worked best.

**Color spaces**
We compared HSV, RGB and Lab to see how they handled changes in lighting. In Scenario 04, HSV and Lab both scored 0.951, while RGB scored 0.940. We kept HSV because it handled the lighting change well.

**Histogram distances**
We tested Bhattacharyya, correlation and intersection to see which method was better at matching objects by color. The three histogram methods gave the same score of 0.916 in Scenario 02. The objects had similar colors, so changing the method made little difference.

**Association methods**
Hungarian and greedy also gave the same scores in Scenarios 02 and 03. We kept Hungarian as our default because it considers all possible matches together.

**Lighting compensation**
We also compared gain and shift compensation in Scenario 04. Gain scored 0.951, while shift scored 0.893. Gain worked better when the lamp was switched.

Overall, most of the methods gave similar results in our tests. The clearest difference was between gain and shift compensation. We kept HSV, Bhattacharyya and Hungarian as our default methods because they worked well with our tracker.

### 4.3 Parameter sweep

**hist_bins**

![sweep hist_bins](results/sweep_hist_bins.png)

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| hist_bins = 4 | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 31.07 |
| hist_bins = 8 | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 31.25 |
| hist_bins = 16 | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 31.18 |
| hist_bins = 32 | 05 | 0.819 | 0.750 | 1.000 | 0.708 | 0 | 30.20 |
| hist_bins = 64 | 05 | 0.779 | 0.750 | 0.987 | 0.599 | 1 | 29.35 |

**max_cost**

![sweep max_cost](results/sweep_max_cost.png)

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| max_cost = 0.2 | 06 | 0.656 | 0.881 | 0.854 | 0.233 | 12 | 30.53 |
| max_cost = 0.3 | 06 | 0.761 | 0.940 | 0.939 | 0.403 | 5 | 30.11 |
| max_cost = 0.4 | 06 | 0.863 | 0.976 | 0.963 | 0.651 | 3 | 31.47 |
| max_cost = 0.6 | 06 | 0.910 | 0.976 | 0.988 | 0.767 | 1 | 32.60 |
| max_cost = 0.8 | 06 | 0.985 | 0.988 | 1.000 | 0.967 | 0 | 32.51 |
| max_cost = 1.0 | 06 | 0.985 | 0.988 | 1.000 | 0.967 | 0 | 30.76 |

**min_area**

![sweep min_area](results/sweep_min_area.png)

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| min_area = 300 | 01 | 0.723 | 0.713 | 0.970 | 0.485 | 4 | 26.63 |
| min_area = 600 | 01 | 0.765 | 0.824 | 0.963 | 0.507 | 5 | 26.94 |
| min_area = 900 | 01 | 0.858 | 0.853 | 0.993 | 0.728 | 1 | 26.65 |
| min_area = 1500 | 01 | 0.853 | 0.846 | 0.993 | 0.721 | 1 | 26.63 |
| min_area = 2500 | 01 | 0.946 | 0.919 | 1.000 | 0.919 | 0 | 26.41 |
| min_area = 3000 | 01 | 0.946 | 0.919 | 1.000 | 0.919 | 0 | 26.62 |
| min_area = 4000 | 01 | 0.931 | 0.897 | 1.000 | 0.897 | 0 | 27.03 |

**max_missed**

![sweep max_missed](results/sweep_max_missed.png)

| Variant | Scn | Tracking Score | Coverage | ID consistency | Completeness | ID switches | Runtime (s) |
|---|---|---|---|---|---|---|---|
| max_missed = 2 | 03 | 0.741 | 0.697 | 0.967 | 0.559 | 5 | 25.52 |
| max_missed = 5 | 03 | 0.750 | 0.697 | 0.973 | 0.579 | 4 | 25.87 |
| max_missed = 10 | 03 | 0.750 | 0.697 | 0.973 | 0.579 | 4 | 26.24 |
| max_missed = 15 | 03 | 0.750 | 0.697 | 0.973 | 0.579 | 4 | 25.47 |
| max_missed = 30 | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.67 |
| max_missed = 60 | 03 | 0.796 | 0.757 | 0.967 | 0.664 | 5 | 26.37 |

We tested different parameter values to see which ones worked best.

- **Minimum area:** Values of 2500 and 3000 both scored 0.946 in Scenario 01. We chose 3000 to reduce small noise blobs.
- **Maximum cost:** In Scenario 06, increasing the limit from 0.2 to 0.8 improved the score from 0.656 to 0.985. This helped the tracker match fast-moving objects.
- **Maximum missed frames:** We chose 30 frames because it gave Scenario 03 a score of 0.796. Higher values did not improve the score.
- **Histogram bins:** Values from 4 to 32 gave the same score of 0.819 in Scenario 05. At 64 bins, the score dropped to 0.779, so we kept 16.

### 4.4 Step-order experiments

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

We tested whether changing the order of the processing steps affected tracking.

In Scenario 03, blurring before background subtraction scored 0.796, while blurring afterwards scored 0.647. Without blur, the score was 0.697. We kept the blur before subtraction because it helped reduce noise.

We also tested checking the centroid distance before and after comparing histograms. Both orders gave the same scores and ID-switch counts in Scenarios 02 and 03, so we kept the original order.

## 5. Discussion

Our tracker achieved an overall score of 0.902 and scenario 6 had the highest score of 0.985, with no ID switches . scenario 3 was the most challenging part of scoring 0.709 with 5 ID switches. When the objects crossed, they sometimes appeared as one blob. One limitation of the tracker is that objects with similar colours can be difficult to distinguish . moreover, fast movement and longer periods of occlusion can also cause the tracker to lose an object. To improve the tracker , we would use the shape merged blobs to place the boxes more accurately and test more crossing scenarios and label more frames to understand when id switches happen.

## 6. Optional improvements / bonus experiments

![Figure 1, Object identity retention under different long-occlusion configurations](results/occlusion_test.png)

*Figure 1, Object identity retention under different long-occlusion configurations*

We tested whether the tracker could keep the same IDs when 2 mugs were hidden behind an obstacle for 0.3 to 4 seconds. We increased the time tracks where remembered and allowed the tracker to predict their positions throughout the occlusion. With the full method, both mugs kept their original IDs in every test. The score had improved from 0.81 to 0.98. however, this setting lowered performance in some of the original scenarios, so we kept it optional.

### 6.2 Re-identification after leaving the frame

![Figure 2. Re-identification performance for objects returning after different time intervals](results/reentry_test.png)

*Figure 2. Re-identification performance for objects returning after different time intervals*

We tested whether objects could keep their original IDs after leaving the frame and returning. The tracker remembered their colour and size to help identify them when they came back. In our tests, the full method recovered both mugs' original IDs after gaps of 1,3,6 and 10 seconds. The score improved from 0.828 to 0.996, and ID switches dropped from 2 to 0.

## 7. Experiment log

| # | What changed | Scenario / test | Result | Decision / note |
|---|---|---|---|---|
| 1 | Removed background subtraction | Scenario 01 | Score decreased from 0.946 to 0.333 | Keep background subtraction |
| 2 | Removed merged blob splitting | Scenario 03 | Score decreased from 0.796 to 0.572 | Keep blob splitting |
| 3 | Compared lighting compensation methods | Scenario 04 | Gain: 0.951, Shift: 0.893 | Gain performed better |
| 4 | Tested different minimum area values | Scenario 01 | Best score: 0.946 at 2500 and 3000 | Use a minimum area of 2500 or 3000 |
| 5 | Changed blur processing order | Scenario 03 and 04 | Blur before subtraction achieved 0.796 in scenario 03 and 0.951 in scenario 04 | Keep blur before subtraction |
| 6 | Added long occlusion prediction | Bonus Experiment | Retained 2/2 IDs across all tested durations (from 0.3 to 4 seconds) | Keep as optional feature |
| 7 | Added re identification | Bonus Experiment | Score reached 0.996, with 0 ID switches. 2/2 returning objects correctly re indentified in the controlled test | Keep as optional feature |

## 8. Conclusion

In this project, we built a multi object tracker using classical computer version where we used background subtraction (segmentation), colour histograms and distance based matching to track objects across frames. Our overall tracking score was 0.902 where scenario 06 gave the best result and scenario 03 was the hardest as the objects overlapped. The bonusses we did was motion prediction and re identification where it helped preserve IDs when objects were hidden or left the frame.

## Appendix A. Additional screenshots and evidence

![](report_images/dashboard_2.png)

![](report_images/dashboard_3.png)

![](report_images/dashboard_4.png)

![](report_images/dashboard_5.png)
