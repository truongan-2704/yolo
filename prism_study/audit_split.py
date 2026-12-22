from collections import defaultdict, Counter
from .study import DATA
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np
import csv
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else DATA.parent)
groups = defaultdict(list)
images, splits, names = [], [], []
for split in ("train", "valid", "test"):
    for f in sorted((root / split / "images").glob("*.jpg")):
        groups[f.name.split(".rf.")[0]].append(len(images))
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        images.append(cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA))
        splits.append(split)
        names.append(f.name)


def normalize(a):
    a = a.reshape(len(a), -1).astype(np.float32)
    a -= a.mean(axis=1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


array = np.stack(images)
indices = np.array(splits)
z = normalize(array)
same = [
    (i, j)
    for group in groups.values()
    for i, j in combinations(group, 2)
    if splits[i] != splits[j]
]
print(
    "IDs",
    len(groups),
    "cross-split IDs",
    sum(len(set(indices[g])) > 1 for g in groups.values()),
    "pairs",
    len(same),
)
rows = []
for a, b in combinations(("train", "valid", "test"), 2):
    i, j = np.where(indices == a)[0], np.where(indices == b)[0]
    best = np.full((len(i), len(j)), -2.0)
    for k in range(4):
        rotated = np.rot90(array[j], k, axes=(1, 2))
        for x in (rotated, rotated[:, :, ::-1]):
            best = np.maximum(best, z[i] @ normalize(x).T)
    print(a, b, "max correlation", best.max(), "above .9", (best > 0.9).sum())
    for n, m in zip(*np.where(best > 0.9)):
        rows.append((a, names[i[n]], b, names[j[m]], best[n, m]))
    print(
        "matching IDs max",
        max(
            (
                best[np.searchsorted(i, r), np.searchsorted(j, c)]
                for r, c in same
                if splits[r] == a and splits[c] == b
            ),
            default=None,
        ),
    )
if rows:
    with open("check_overlap.csv", "w", newline="") as f:
        csv.writer(f).writerows(sorted(rows, key=lambda r: -r[-1]))

# Verify candidates using spatially consistent local matches, including reflected images.
from functools import lru_cache

det = cv2.SIFT_create(nfeatures=650)
matcher = cv2.BFMatcher()


@lru_cache(maxsize=128)
def features(i, flip=False):
    x = cv2.imread(str(root / splits[i] / "images" / names[i]), 0)
    k, d = det.detectAndCompute(cv2.flip(x, 1) if flip else x, None)
    return np.float32([q.pt for q in k]), d


candidates = set(same)
for a, f, b, g, _ in rows:
    candidates.add((names.index(f), names.index(g)))
verified = []
for i, j in sorted(candidates):
    pts, d = features(i)
    for flip in [False, True]:
        q, e = features(j, flip)
        if d is None or e is None or len(e) < 2:
            continue
        good = [
            m for m, n in matcher.knnMatch(d, e, k=2) if m.distance < 0.7 * n.distance
        ]
        if len(good) < 12:
            continue
        left = pts[[m.queryIdx for m in good]]
        right = q[[m.trainIdx for m in good]]
        M, mask = cv2.estimateAffine2D(left, right, ransacReprojThreshold=3)
        if M is not None and mask.sum() >= 12 and mask.mean() > 0.5:
            verified.append(
                (
                    splits[i],
                    names[i],
                    splits[j],
                    names[j],
                    flip,
                    int(mask.sum()),
                    len(good),
                )
            )
            break
print("strong pairs", len(verified), Counter((a, b) for a, _, b, *_ in verified))
with open("spatial_matches.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["split_a", "file_a", "split_b", "file_b", "flip", "inliers", "matches"]
    )
    writer.writerows(verified)
