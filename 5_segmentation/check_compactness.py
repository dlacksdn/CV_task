"""skimage slic 의 compactness 가 강의 노트 p.7 거리식의 m 과 같은지 확인한다.

  D = sqrt(d_c^2 + (m/S)^2 d_s^2),  d_c: LAB 색 거리, d_s: 화소 좌표 거리, S: 격자 간격
skimage slic 을 max_num_iter=2 (연결성 보정 끔)로 돌린 라벨과,
같은 초기 격자에서 위 식으로 직접 "할당 → 중심 갱신 → 할당"을 한 라벨이 몇 % 일치하는지 출력한다.
실행:  .venv/bin/python check_compactness.py [영상 경로]
"""
import sys

import cv2
import numpy as np
from skimage import color
from skimage.segmentation import slic
from skimage.segmentation.slic_superpixels import _get_grid_centroids  # 비공개 함수: skimage와 같은 초기 격자를 얻기 위함

rgb = cv2.cvtColor(cv2.imread(sys.argv[1] if len(sys.argv) > 1 else "inputs/coffee.png"), cv2.COLOR_BGR2RGB)
H, W = rgb.shape[:2]
f = rgb.astype(float)
lab = color.rgb2lab((f - f.min()) / (f.max() - f.min()))  # skimage 내부와 같이 [0,1]로 정규화 후 LAB
yy, xx = np.mgrid[:H, :W]


def assign(cy, cx, cc, S, m):
    best, L = np.full((H, W), np.inf), np.full((H, W), -1)
    for k in range(len(cy)):  # 각 중심의 2S x 2S 주변만 탐색 (강의 p.7 2단계)
        y0, y1 = int(max(cy[k] - 2 * S, 0)), int(min(cy[k] + 2 * S + 1, H))
        x0, x1 = int(max(cx[k] - 2 * S, 0)), int(min(cx[k] + 2 * S + 1, W))
        dc2 = ((lab[y0:y1, x0:x1] - cc[k]) ** 2).sum(-1)
        ds2 = (yy[y0:y1, x0:x1] - cy[k]) ** 2 + (xx[y0:y1, x0:x1] - cx[k]) ** 2
        D2 = dc2 + (m / S) ** 2 * ds2
        u = D2 < best[y0:y1, x0:x1]
        best[y0:y1, x0:x1][u] = D2[u]
        L[y0:y1, x0:x1][u] = k
    return L


for K, m in [(100, 1), (400, 10), (400, 40), (1600, 5)]:
    c, steps = _get_grid_centroids(lab[None], K)
    S, cy, cx = steps.max(), c[:, 1].astype(float), c[:, 2].astype(float)
    # skimage 첫 반복은 중심 색이 0으로 초기화되어 있어 사실상 공간 거리만으로 할당된다 → 같은 조건으로 재현
    L = assign(cy, cx, np.zeros((len(cy), 3)), S, m)
    idx = range(len(cy))
    L = assign(np.array([yy[L == k].mean() for k in idx]), np.array([xx[L == k].mean() for k in idx]),
               np.array([lab[L == k].mean(0) for k in idx]), S, m)
    sk = slic(rgb, n_segments=K, compactness=m, max_num_iter=2, enforce_connectivity=False, start_label=0)
    agree = (L == sk).mean()
    print(f"K={K:5d} m={m:3d} S={S:.0f}  일치율={agree * 100:.2f}%")
    assert agree > 0.95
