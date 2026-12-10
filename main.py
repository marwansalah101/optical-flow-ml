"""Sparse optical flow: boundary features + Random Forest (classical ML, no deep learning).

Image acquisition -> boundary segmentation (Sobel + Canny) -> boundary description (gradient patch, orientation
histogram, SIFT) -> supervised learning -> Random Forest (match / no match) -> optical flow (x1,y1)->(x2,y2),
refined to sub-pixel accuracy with Lucas-Kanade -> results (confusion matrix, accuracy, precision, recall, F1, EPE)

Google Colab: paste this file into a cell and run it (or upload it and run  %run main.py)
"""
import glob, os, urllib.request, zipfile
import cv2, numpy as np, matplotlib.pyplot as plt, kagglehub
from PIL import Image
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

R, P, CELL = 24, 7, 8   # candidate search radius, descriptor patch radius, keypoint spacing (px)
TRAIN, TEST = ["Dimetrodon", "Grove3", "Hydrangea", "Urban3"], ["Grove2", "RubberWhale", "Urban2", "Venus"]

# 1. Image acquisition: Kaggle frames + official Middlebury ground-truth flow (frame10 -> frame11)
DATA = glob.glob(kagglehub.dataset_download("dineshjeewantha/8-frames-dataset-for-optical-flow")
                 + "/**/other-data", recursive=True)[0]
if not os.path.isdir("other-gt-flow"):
    url = "https://vision.middlebury.edu/flow/data/comp/zip/other-gt-flow.zip"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})) as r:
        open("gt.zip", "wb").write(r.read())
    zipfile.ZipFile("gt.zip").extractall(".")

def load(image):  # grayscale in [0, 1], longest side at most 640 px (no enhancement)
    image = image.convert("L")
    image.thumbnail((640, 640))
    return np.asarray(image, np.float32) / 255

u8 = lambda img: np.round(img * 255).astype(np.uint8)   # back to 8-bit for OpenCV

def sequence(name):  # frame10, frame11, true flow, mask of pixels with known flow
    data = np.fromfile(f"other-gt-flow/{name}/flow10.flo", np.float32)
    w, h = data[1:3].view(np.int32)
    flow = data[3:].reshape(h, w, 2)
    frames = [load(Image.open(f"{DATA}/{name}/frame{k}.png")) for k in (10, 11)]
    return *frames, flow, np.abs(flow).max(2) < 1e9

# 2. Boundary-based segmentation: hand-written Sobel gradients + OpenCV Canny for thin, connected boundaries
def boundaries(img):
    p = np.pad(img, 1, mode="edge")
    gx = p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:] - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2]
    gy = p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:] - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]
    mag = np.hypot(gx, gy)
    high = np.percentile(mag, 90) * 255                           # strongest 10% of the Sobel gradients
    canny = cv2.Canny(u8(img), 0.5 * high, high, L2gradient=True) > 0
    edges = np.zeros(img.shape, bool)
    edges[P:-P, P:-P] = canny[P:-P, P:-P]
    return gx, gy, mag, edges

def keypoints(mag, edges):  # sparse: the strongest boundary pixel of every CELL x CELL block
    pts = []
    for y in range(0, mag.shape[0] - CELL + 1, CELL):
        for x in range(0, mag.shape[1] - CELL + 1, CELL):
            block = np.where(edges[y:y + CELL, x:x + CELL], mag[y:y + CELL, x:x + CELL], 0)
            if block.max() > 0:
                dy, dx = np.unravel_index(block.argmax(), block.shape)
                pts.append((x + dx, y + dy))
    return np.array(pts)

# 3. Boundary-based description: local gradient patch + boundary-orientation histogram + OpenCV SIFT descriptor
SIFT = cv2.SIFT_create()

def describe(img, gx, gy, mag, pts):
    o = np.arange(-P, P + 1)
    ys, xs = pts[:, 1, None, None] + o[:, None], pts[:, 0, None, None] + o
    patch = np.concatenate([gx[ys, xs], gy[ys, xs]], 1).reshape(len(pts), -1)
    bins = ((np.arctan2(gy[ys, xs], gx[ys, xs]) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    hist = np.bincount((np.arange(len(pts))[:, None, None] * 8 + bins).ravel(),
                       mag[ys, xs].ravel(), len(pts) * 8).reshape(-1, 8)
    sift = SIFT.compute(u8(img), [cv2.KeyPoint(float(x), float(y), 16, 0) for x, y in pts])[1]  # upright, 16 px
    unit = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)
    return unit(patch), unit(hist), unit(sift)

# 4. Supervised learning: every keypoint paired with every frame-2 boundary pixel within R px
def candidate_pairs(img1, img2):
    gx1, gy1, m1, e1 = boundaries(img1)
    gx2, gy2, m2, e2 = boundaries(img2)
    kp, cand = keypoints(m1, e1), np.argwhere(e2)[:, ::-1]          # (x, y) points
    (d1, h1, s1), (d2, h2, s2) = describe(img1, gx1, gy1, m1, kp), describe(img2, gx2, gy2, m2, cand)
    X, owner, idx = [], [], []
    for i, near in enumerate(cKDTree(cand).query_ball_point(kp, R)):
        if not near:
            continue
        sim, hd = d2[near] @ d1[i], np.abs(h2[near] - h1[i]).sum(1)  # patch similarity, histogram distance
        ss = s2[near] @ s1[i]                                        # SIFT similarity
        far = np.linalg.norm(cand[near] - cand[near][sim.argmax()], axis=1) > 3
        unique = sim.max() - (sim[far].max() if far.any() else 0)    # how clearly the best one wins
        X.append(np.c_[sim, hd, sim.max() - sim, hd - hd.min(), np.full(len(near), unique), ss, ss.max() - ss])
        owner += [i] * len(near)
        idx += near
    return kp, cand[idx], np.array(owner), np.vstack(X)

def labels(kp, pos, owner, flow, known):  # 1 = match (<= 1.5 px from truth), 0 = no match (> 3 px), -1 = unused
    target = kp + flow[kp[:, 1], kp[:, 0]]
    dist = np.linalg.norm(pos - target[owner], axis=1)
    y = np.where(dist <= 1.5, 1, np.where(dist > 3, 0, -1))
    y[~known[kp[owner, 1], kp[owner, 0]]] = -1
    return y

# 5. Random Forest classifier: match / no match, trained on the TRAIN sequences only
X_train, y_train = [], []
for name in TRAIN:
    img1, img2, flow, known = sequence(name)
    kp, pos, owner, X = candidate_pairs(img1, img2)
    y = labels(kp, pos, owner, flow, known)
    X_train.append(X[y >= 0]), y_train.append(y[y >= 0])
forest = RandomForestClassifier(100, min_samples_leaf=50, max_samples=0.1, n_jobs=-1, random_state=0)
forest.fit(np.vstack(X_train), np.concatenate(y_train))

# 6. Optical flow estimation: most probable candidate of each keypoint -> (x1, y1) -> (x2, y2)
def estimate_flow(img1, img2):
    kp, pos, owner, X = candidate_pairs(img1, img2)
    prob = forest.predict_proba(X)[:, 1]
    order = np.lexsort((-prob, owner))
    best = order[np.r_[True, np.diff(owner[order]) != 0]]
    best = best[prob[best] > 0.5]                                   # confident matches only
    p1, p2 = kp[owner[best]], pos[best].astype(np.float32)
    if len(p1):  # sub-pixel refinement: Lucas-Kanade starts at the Random Forest match (no pyramid, no blurring)
        lk, ok, _ = cv2.calcOpticalFlowPyrLK(u8(img1), u8(img2), p1.astype(np.float32), p2.copy(), winSize=(15, 15),
                                             maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        lk = lk.reshape(-1, 2)
        keep = (ok.ravel() == 1) & (np.linalg.norm(lk - p2, axis=1) < 2)   # LK only polishes, never overrules
        p2[keep] = lk[keep]
    return p1, p2, (kp, pos, owner, prob)

def draw(ax, img, p1, p2, color="lime"):
    ax.imshow(img, cmap="gray")
    ax.quiver(*p1.T, *(3 * (p2 - p1)).T, color=color, angles="xy", scale_units="xy", scale=1, width=0.003)
    ax.axis("off")

# 7. Experimental results on the held-out TEST sequences
y_true, y_pred, epe = [], [], []
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
for name, ax in zip(TEST, axes.ravel()):
    img1, img2, flow, known = sequence(name)
    p1, p2, (kp, pos, owner, prob) = estimate_flow(img1, img2)
    y = labels(kp, pos, owner, flow, known)
    y_true += list(y[y >= 0])
    y_pred += list((prob[y >= 0] > 0.5).astype(int))
    err = np.linalg.norm(p2 - p1 - flow[p1[:, 1], p1[:, 0]], axis=1)   # end-point error
    ok = known[p1[:, 1], p1[:, 0]]
    epe += list(err[ok])
    draw(ax, img1, p1, p2, np.where(err < 3, "lime", "red"))
    ax.set_title(f"{name}: {len(p1)} vectors, mean EPE {err[ok].mean():.2f} px (green: EPE < 3 px, arrows x3)")
plt.show()
print(classification_report(y_true, y_pred, target_names=["no match", "match"], digits=3))
print(f"EPE: mean {np.mean(epe):.3f} px, median {np.median(epe):.3f} px, < 3 px {np.mean(np.array(epe) < 3):.1%}")
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=["no match", "match"], values_format="d")
plt.show()

# Dataset sequence or phone camera: a folder of 2-30 images, or a video
def track(path):
    if os.path.isdir(path):
        frames = [load(Image.open(f)) for f in sorted(glob.glob(path + "/*"))[:30]]
    else:
        video, frames = cv2.VideoCapture(path), []
        while len(frames) < 30 and (frame := video.read())[0]:
            frames.append(load(Image.fromarray(frame[1][..., ::-1])))
    for k in range(len(frames) - 1):
        p1, p2, _ = estimate_flow(frames[k], frames[k + 1])
        fig, ax = plt.subplots(figsize=(8, 6))
        draw(ax, frames[k], p1, p2)
        ax.set_title(f"frame {k} -> {k + 1}: {len(p1)} motion vectors (arrows x3)")
        plt.show()

track(f"{DATA}/Beanbags")   # replace with your own folder or video, e.g. track("my_video.mp4")
