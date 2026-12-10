# Sparse optical flow: boundary features + Random Forest (no deep learning)

## Constraints (from the user)
- Classical ML only (Random Forest), no deep learning, no object recognition, no image enhancement/restoration.
- Sobel written by hand. Runs on Google Colab. As simple as possible: one short file.

## v2: simplified to a single file (user: "simplify it to the max, ~10% of the code")
- [x] Rewrite as one `main.py` (155 lines incl. comments, 130 code lines; was 1,333 lines in 12 files)
- [x] Keep all 7 diagram blocks, Middlebury GT train/test split, confusion matrix, accuracy, EPE, phone input
- [x] Drop: package, CLI, config, notebook, synthetic data, CSV export, NMS, extra metrics
- [x] Tune with experiments (not guesses): class weighting, thresholds, negative sampling, NMS, cornerness, forest size
- [x] Remove old package / notebook / zip; README rewritten

## Review (v2)
- Held-out Grove2, RubberWhale, Urban2, Venus: EPE mean 0.83 px, median 0.43 px, 96.1% < 3 px, accuracy 0.992,
  ~86% of keypoints get a vector. (v1, 1,333 lines: 0.95 px mean, 98% coverage.)
- Biggest win: no class weighting. "balanced" made almost every best candidate exceed 0.5, so ambiguous
  points (straight edges, stripes) were accepted (1.54 px). Unweighted forest rejects them.
- max_samples=0.1, min_samples_leaf=50: training ~70 s on 2 cores (Colab-like) instead of ~5 min.
- Tried and dropped (no gain): edge thinning (NMS), cornerness keypoints, hard-negative sampling.
- Verified on Python 3.12: full run ~1 min (12 cores); dataset sequence demo; phone video via track().
- Not tested: an actual Colab session, a real phone video.

## v3: OpenCV additions (user request: improve matching, recall, F1)
- [x] Tested on the same held-out data before adding (scratchpad experiments):
  - XGBoost instead of RF: F1 +0.02 but mean EPE 0.83 -> 1.18 px; rejected (and the spec says Random Forest).
  - cv2.Canny boundaries: F1 0.736. cv2 SIFT features: F1 0.815. Canny + SIFT: F1 0.837, recall 0.787.
  - Harris (keypoints / features): small gains (EPE 0.83 -> 0.77); not added.
  - Lucas-Kanade after the RF (maxLevel=0, start at RF match, max 2 px shift): mean EPE 0.83 -> 0.52, median 0.43 -> 0.09.
- [x] Added Canny + SIFT + LK refinement to main.py (170 lines, 143 code lines); prints classification_report.
- Result (held-out): F1 0.837, precision 0.895, recall 0.787, accuracy 0.997, EPE mean 0.64 / median 0.09 px,
  93.7% < 3 px, ~93% of keypoints get a vector. 75 s on 12 cores.
- Side effect: the Beanbags demo shows more (wrong) vectors on the striped blinds, because more matches are accepted.
