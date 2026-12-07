"""과제 4 - SLIC Superpixel Segmentation (강의 노트 5강 p.26)

실행:  .venv/bin/python slic_superpixel.py [영상 경로]
  - 경로를 안 주면 inputs/coffee.png 를 쓰고, 없으면 skimage.data.coffee() 로 만든다.
  - 결과는 results/<영상 이름>/ 아래에 저장된다.
"""
import csv
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import color, data, measure
from skimage.segmentation import mark_boundaries, slic
from skimage.util import regular_grid

K_SWEEP, M_FIXED = [100, 400, 1600], 10      # K 비교 (m 고정)
M_SWEEP, K_FIXED = [1, 10, 20, 40], 400      # m 비교 (K 고정)
MAX_ITER = 10                                # skimage 기본값 그대로

path = sys.argv[1] if len(sys.argv) > 1 else "inputs/coffee.png"
if not os.path.exists(path) and path == "inputs/coffee.png":
    os.makedirs("inputs", exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR))
bgr = cv2.imread(path)
assert bgr is not None, f"영상을 읽지 못함: {path}"
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
lab = color.rgb2lab(rgb)
H, W = rgb.shape[:2]
out = os.path.join("results", os.path.splitext(os.path.basename(path))[0])


def run(K, m, sub):
    labels = slic(rgb, n_segments=K, compactness=m, max_num_iter=MAX_ITER, start_label=0)
    assert labels.shape == (H, W) and labels.min() >= 0
    vis = mark_boundaries(rgb, labels, color=(1, 1, 0))  # 노란 경계 (강의 p.8과 같은 색)
    os.makedirs(os.path.join(out, sub), exist_ok=True)
    fn = os.path.join(out, sub, f"K{K}_m{m}.png")
    cv2.imwrite(fn, cv2.cvtColor((vis * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    # 과제 요구 밖: 실제 개수가 K와 다른 이유를 보려는 값
    n_seeds = int(np.prod([len(range(*sl.indices(n))) for sl, n in zip(regular_grid((H, W), K), (H, W))]))
    raw = slic(rgb, n_segments=K, compactness=m, max_num_iter=MAX_ITER, start_label=0, enforce_connectivity=False)
    n_pieces = int(measure.label(raw + 1, connectivity=1, background=0).max())  # 연결성 보정 전 4-연결 조각 수
    props = measure.regionprops(labels + 1)
    area = np.array([p.area for p in props])
    round_ = np.array([4 * np.pi * p.area / p.perimeter**2 for p in props if p.perimeter > 0])
    lab_std = np.array([np.sqrt(lab[labels == p.label - 1].var(0).sum()) for p in props])
    row = dict(sweep=sub, K_requested=K, m=m, S_grid=round(float(np.sqrt(H * W / K)), 1),
               n_superpixels=len(props), n_seeds=n_seeds, n_pieces_before_merge=n_pieces, area_mean=round(float(area.mean()), 1), area_std=round(float(area.std()), 1),
               roundness_mean=round(float(round_.mean()), 3), lab_std_mean=round(float(lab_std.mean()), 2), png=fn)
    print(row)
    return row, vis


def grid(results, title, fn):
    fig, axes = plt.subplots(1, len(results) + 1, figsize=(4.2 * (len(results) + 1), 3.4))
    axes[0].imshow(rgb); axes[0].set_title("original")
    for ax, (r, vis) in zip(axes[1:], results):
        ax.imshow(vis); ax.set_title(f"K={r['K_requested']}, m={r['m']}  (actual {r['n_superpixels']})")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title); fig.tight_layout()
    fig.savefig(os.path.join(out, fn), dpi=150); plt.close(fig)


k_res = [run(K, M_FIXED, "K_sweep") for K in K_SWEEP]
m_res = [run(K_FIXED, m, "m_sweep") for m in M_SWEEP]
grid(k_res, f"K sweep (m={M_FIXED} fixed)", "grid_K.png")
grid(m_res, f"m sweep (K={K_FIXED} fixed)", "grid_m.png")
with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(k_res[0][0]))
    w.writeheader()
    w.writerows(r for r, _ in k_res + m_res)
print("saved to", out)
