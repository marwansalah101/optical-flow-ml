# optical-flow-ml

Sparse optical flow estimation using boundary-based feature extraction and supervised machine learning with Random Forest, without deep learning.

Everything is in **one file, `main.py`**. It has one short section per block of the system diagram:

1. **Image acquisition:** Kaggle frames (Middlebury "other-data") plus the official Middlebury ground-truth flow (frame10 → frame11).
2. **Boundary-based segmentation:** hand-written Sobel gradients. OpenCV Canny turns the strongest gradients into thin, connected boundaries, and the strongest boundary pixel in each 8×8 block becomes a keypoint.
3. **Boundary-based description:** for each point, the local Sobel gradient patch, a histogram of boundary orientations, and an OpenCV SIFT descriptor.
4. **Supervised learning:** each keypoint is paired with every boundary pixel within 24 px in the next frame. A pair is labelled *match* if it is within 1.5 px of the true position and *no match* if it is more than 3 px away.
5. **Random Forest:** classifies each pair as match or no match.
6. **Optical flow:** the most probable candidate becomes the new position, giving the motion vector (x1, y1) → (x2, y2). Lucas-Kanade then refines that position to sub-pixel accuracy. It starts from the forest's match, runs with no image pyramid (no blurring), and may move a point by at most 2 px, so it never overrules the forest.
7. **Results:** test images with arrows, a confusion matrix, accuracy, precision, recall, F1 and EPE.

It uses no deep learning, no object recognition and no image enhancement or restoration.

The Random Forest trains on 4 sequences (Dimetrodon, Grove3, Hydrangea, Urban3). It is tested on 4 sequences it has never seen: Grove2, RubberWhale, Urban2 and Venus.

## Run on Google Colab
1. Open a new notebook and upload `main.py` using the folder icon on the left.
2. In a cell, run:
   ```
   %run main.py
   ```

To use your own phone frames, upload a video or a folder of 2–30 images. Then change the last line of `main.py` to, for example, `track("my_video.mp4")`.

## Run locally
```
pip install -r requirements.txt
python main.py
```

## Results (held-out test sequences)
| Metric | Value |
|---|---|
| Mean EPE | 0.64 px |
| Median EPE | 0.09 px |
| Vectors with EPE < 3 px | 93.7% |
| Accuracy (match / no match) | 0.997 |
| Precision (match) | 0.895 |
| Recall (match) | 0.787 |
| F1 (match) | 0.837 |

**Coverage:** about 93% of keypoints get a vector. The rest are rejected because the forest is not confident enough (probability ≤ 0.5).

**Runtime:** about 75 seconds on a 12-core PC. Colab's free CPU runtime is slower, so expect a few minutes.

**What each OpenCV addition contributed:**

| Version | F1 | Mean EPE |
|---|---|---|
| Sobel + Random Forest only | 0.696 | 0.83 px |
| + Canny + SIFT | 0.837 | 0.95 px (also matches harder points) |
| + Lucas-Kanade refinement | 0.837 | **0.64 px** |
