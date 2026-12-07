"""과제 3: BSDS 이미지 1장에 Sobel / LoG / Canny 를 적용하고 parameter sweep 으로 GT boundary 대비 P/R/F1 을 잰다.

실행:  .venv/bin/python edge_eval.py [이미지.jpg] [GT.mat]
       (인자를 생략하면 data/BSDS500/12003.jpg, 12003.mat)
결과:  results/<이미지 이름>/  아래 csv 와 png

평가 기준:
- 검출 결과는 모두 skeletonize 로 1픽셀 두께로 만든 뒤 평가한다.
- annotator 마다 따로 1:1 매칭(거리 <= tol 인 쌍 중 최대 매칭)한다.
- Precision = 어느 annotator 에든 매칭된 검출 픽셀 / 전체 검출 픽셀
- Recall    = sum_i(annotator i 에서 매칭된 GT 픽셀) / sum_i(annotator i 의 GT 픽셀)
- tol 기본값 = 0.0075 * 영상 대각선 (BSDS 벤치마크 maxDist 기본값과 같은 값)
"""
import csv
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from skimage.morphology import skeletonize

IMG = sys.argv[1] if len(sys.argv) > 1 else "data/BSDS500/12003.jpg"
GT = sys.argv[2] if len(sys.argv) > 2 else "data/BSDS500/12003.mat"
OUT = os.path.join("results", os.path.splitext(os.path.basename(IMG))[0])

# 탐색 범위. sigma = 미분 전에 거는 Gaussian blur 의 표준편차(0 이면 blur 없음)
GRID = {
    "Sobel": [(s, t) for s in [0, 1, 2, 3] for t in np.round(np.arange(0.04, 0.42, 0.02), 2)],
    "LoG": [(s, t) for s in [1, 1.5, 2, 2.5, 3, 4] for t in [0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]],
    "Canny": [(s, hi, r) for s in [0, 1, 2, 3] for hi in range(25, 325, 25) for r in [0.25, 0.5, 0.75, 1.0]],
}
PARAM_NAMES = {"Sobel": ["sigma", "t_rel"], "LoG": ["sigma", "t_rel"], "Canny": ["sigma", "T_high", "low_ratio"]}


# ---------------- 검출기 ----------------
def blur(g, s):
    return g if s == 0 else cv2.GaussianBlur(g, (0, 0), s)


def sobel(g, s, t):
    """|∇f| = sqrt(fx^2 + fy^2) (강의 p.24) 를 최댓값 대비 비율 t 로 임계."""
    b = blur(g, s)
    mag = cv2.magnitude(cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3))
    return mag >= t * mag.max()


def log(g, s, t):
    """Gaussian(s) 후 Laplacian(4-이웃, f(x+1)-2f(x)+f(x-1) 의 2D 판) 의 zero-crossing.
    이웃과 부호가 바뀌고 두 값 차이가 (최대 차이 * t) 이상이면, |값|이 작은 쪽 픽셀을 에지로 둔다."""
    L = cv2.Laplacian(blur(g, s), cv2.CV_32F, ksize=1)
    e = np.zeros(L.shape, bool)
    pairs = [(L[:, :-1], L[:, 1:], (slice(None), slice(None, -1)), (slice(None), slice(1, None))),
             (L[:-1, :], L[1:, :], (slice(None, -1), slice(None)), (slice(1, None), slice(None)))]
    vmax = max(np.abs(a - b).max() for a, b, _, _ in pairs)
    for a, b, ia, ib in pairs:
        zc = (a * b < 0) & (np.abs(a - b) >= t * vmax)
        a_closer = np.abs(a) <= np.abs(b)
        e[ia] |= zc & a_closer
        e[ib] |= zc & ~a_closer
    return e


def canny(g, s, hi, r):
    b = np.clip(blur(g, s), 0, 255).astype(np.uint8)
    return cv2.Canny(b, r * hi, hi, L2gradient=True) > 0


DETECT = {"Sobel": sobel, "LoG": log, "Canny": canny}


# ---------------- 평가 ----------------
def match(det, gt, tol):
    """det, gt 픽셀 사이 거리 <= tol 인 쌍으로 이분 그래프를 만들어 최대 1:1 매칭. (매칭된 det 맵, 매칭된 gt 맵) 반환."""
    dy, dx = np.nonzero(det)
    gy, gx = np.nonzero(gt)
    dm, gm = np.zeros(det.shape, bool), np.zeros(gt.shape, bool)
    if len(dy) == 0 or len(gy) == 0:
        return dm, gm
    gid = -np.ones(gt.shape, np.int64)
    gid[gy, gx] = np.arange(len(gy))
    H, W = gt.shape
    r = int(tol)
    rows, cols = [], []
    for oy in range(-r, r + 1):
        for ox in range(-r, r + 1):
            if oy * oy + ox * ox > tol * tol:
                continue
            y, x = dy + oy, dx + ox
            ok = np.flatnonzero((y >= 0) & (y < H) & (x >= 0) & (x < W))
            g = gid[y[ok], x[ok]]
            rows.append(ok[g >= 0])
            cols.append(g[g >= 0])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(dy), len(gy)))
    m = maximum_bipartite_matching(A, perm_type="column")  # m[i] = det i 에 매칭된 gt 번호, 없으면 -1
    dm[dy[m >= 0], dx[m >= 0]] = True
    gm[gy[m[m >= 0]], gx[m[m >= 0]]] = True
    return dm, gm


def evaluate(edge, gts, tol):
    det = skeletonize(edge)
    tp_det = np.zeros(det.shape, bool)
    fn = np.zeros(det.shape, bool)
    n_match = n_gt = 0
    r_each = []
    for g in gts:
        dm, gm = match(det, g, tol)
        tp_det |= dm
        fn |= g & ~gm
        n_match += gm.sum()
        n_gt += g.sum()
        r_each.append(gm.sum() / g.sum())
    P = tp_det.sum() / max(det.sum(), 1)
    R = n_match / n_gt
    F = 2 * P * R / (P + R) if P + R > 0 else 0.0
    return dict(P=P, R=R, F=F, n_det=int(det.sum()), R_each=r_each), (det, tp_det, fn)


def self_check():
    a = np.zeros((40, 40), bool)
    a[20, 5:35] = True
    assert evaluate(a, [a], 2)[0]["F"] == 1
    assert evaluate(np.roll(a, 2, 0), [a], 2)[0]["F"] == 1     # 2px 어긋남, tol 2 -> 일치
    assert evaluate(np.roll(a, 3, 0), [a], 2)[0]["F"] == 0     # 3px 어긋남, tol 2 -> 불일치
    two = a | np.roll(a, 2, 0)                                   # 같은 GT 옆 이중선: 1:1 이라 절반만 TP
    assert abs(evaluate(two, [a], 3)[0]["P"] - 0.5) < 1e-9


# ---------------- 실행 ----------------
def main():
    self_check()
    os.makedirs(OUT, exist_ok=True)
    bgr = cv2.imread(IMG)
    assert bgr is not None, f"이미지를 읽지 못함: {IMG}"
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gts = [s["Boundaries"][0, 0].astype(bool) for s in sio.loadmat(GT)["groundTruth"][0]]
    assert gts[0].shape == gray.shape, "이미지와 GT 크기가 다름"
    tol_bsds = 0.0075 * np.hypot(*gray.shape)
    tols = [tol_bsds, 2.0, 1.0]
    print(f"{IMG}: {gray.shape}, annotator {len(gts)}명, GT 픽셀 수 {[int(g.sum()) for g in gts]}, tol_bsds={tol_bsds:.2f}px")

    rows = []
    for meth, grid in GRID.items():
        for p in grid:
            e = DETECT[meth](gray, *p)
            det = skeletonize(e)
            for tol in tols:
                res, _ = evaluate(det, gts, tol)
                rows.append(dict(method=meth, params=dict(zip(PARAM_NAMES[meth], p)), tol=round(tol, 2), **res))
        print(meth, "done")

    with open(f"{OUT}/sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "params", "tol_px", "precision", "recall", "f1", "n_edge_px"])
        for r in rows:
            w.writerow([r["method"], " ".join(f"{k}={v}" for k, v in r["params"].items()), r["tol"],
                        f"{r['P']:.4f}", f"{r['R']:.4f}", f"{r['F']:.4f}", r["n_det"]])

    # tol 별로 방법마다 F1 최대인 parameter
    best = {}
    with open(f"{OUT}/best.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tol_px", "method", "params", "precision", "recall", "f1", "n_edge_px", "recall_per_annotator", "at_grid_edge"])
        for tol in tols:
            for meth in GRID:
                cand = [r for r in rows if r["method"] == meth and r["tol"] == round(tol, 2)]
                b = max(cand, key=lambda r: r["F"])
                edge = [k for k, v in b["params"].items()
                        if v in (min(c["params"][k] for c in cand), max(c["params"][k] for c in cand))]
                w.writerow([b["tol"], meth, " ".join(f"{k}={v}" for k, v in b["params"].items()),
                            f"{b['P']:.4f}", f"{b['R']:.4f}", f"{b['F']:.4f}", b["n_det"],
                            " ".join(f"{x:.3f}" for x in b["R_each"]), " ".join(edge)])
                if tol == tol_bsds:
                    best[meth] = b
    print(open(f"{OUT}/best.csv").read())

    figures(bgr, gray, gts, rows, best, tol_bsds)


def figures(bgr, gray, gts, rows, best, tol):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    count = np.sum(gts, axis=0)
    cv2.imwrite(f"{OUT}/original.png", bgr)
    cv2.imwrite(f"{OUT}/gt_union.png", np.where(count > 0, 0, 255).astype(np.uint8))

    maps = {}
    for meth, b in best.items():
        res, maps[meth] = evaluate(DETECT[meth](gray, *b["params"].values()), gts, tol)
        cv2.imwrite(f"{OUT}/best_{meth}.png", np.where(maps[meth][0], 0, 255).astype(np.uint8))

    def title(m):
        b = best[m]
        p = ", ".join(f"{k}={v}" for k, v in b["params"].items())
        return f"{m} ({p})\nP={b['P']:.3f} R={b['R']:.3f} F1={b['F']:.3f}"

    # 1) 원본 / GT / 각 방법 최적 결과
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    ax[0, 0].imshow(rgb); ax[0, 0].set_title("Original")
    ax[0, 1].imshow(count == 0, cmap="gray"); ax[0, 1].set_title(f"GT boundary (union of {len(gts)} annotators)")
    im = ax[0, 2].imshow(np.ma.masked_equal(count, 0), cmap="viridis", vmin=1, vmax=len(gts))
    ax[0, 2].set_title("GT: number of annotators per pixel"); fig.colorbar(im, ax=ax[0, 2], fraction=0.035)
    for a, m in zip(ax[1], best):
        a.imshow(~maps[m][0], cmap="gray"); a.set_title(title(m), fontsize=10)
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_overview.png", dpi=130); plt.close(fig)

    # 2) GT 와 겹쳐 보기: TP 초록, FP 빨강, FN 파랑
    base = np.repeat((gray * 0.4 + 255 * 0.6)[..., None], 3, 2).astype(np.uint8)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
    for a, m in zip(ax, best):
        det, tp, fn = maps[m]
        v = base.copy()
        v[fn] = (40, 90, 255); v[det & ~tp] = (230, 30, 30); v[tp] = (0, 170, 0)
        a.imshow(v); a.set_title(title(m) + "\ngreen=TP  red=FP  blue=FN (GT missed)", fontsize=10); a.axis("off")
        cv2.imwrite(f"{OUT}/overlay_{m}.png", cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_overlay.png", dpi=130); plt.close(fig)

    # 3) parameter 별 F1 곡선 (tol_bsds)
    sel = [r for r in rows if r["tol"] == round(tol, 2)]
    # Canny 는 parameter 가 3개라 두 칸으로: (sigma 별, low_ratio 는 최적값 고정) / (low_ratio 별, sigma 는 최적값 고정)
    cb = best["Canny"]["params"]
    panels = [("Sobel", "t_rel", "sigma", {}), ("LoG", "t_rel", "sigma", {}),
              ("Canny", "T_high", "sigma", {"low_ratio": cb["low_ratio"]}),
              ("Canny", "T_high", "low_ratio", {"sigma": cb["sigma"]})]
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))
    for a, (m, xkey, lkey, fixed) in zip(ax, panels):
        groups = {}
        for r in sel:
            p = r["params"]
            if r["method"] == m and all(p[k] == v for k, v in fixed.items()):
                groups.setdefault(p[lkey], []).append((p[xkey], r["F"]))
        for lv, pts in groups.items():
            a.plot(*zip(*sorted(pts)), marker=".", label=f"{lkey}={lv}")
        a.set_title(m + "".join(f"  ({k}={v} fixed)" for k, v in fixed.items()))
        a.set_xlabel(xkey); a.set_ylabel("F1"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_param_f1.png", dpi=130); plt.close(fig)

    # 4) 모든 설정의 Precision-Recall 산점도 + iso-F1 곡선
    fig, a = plt.subplots(figsize=(6.5, 6))
    for f in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        rr = np.linspace(f / (2 - f) + 1e-3, 1, 100)
        a.plot(rr, f * rr / (2 * rr - f), color="0.85", lw=0.8)
    for m in best:
        pts = [(r["R"], r["P"]) for r in sel if r["method"] == m]
        c = a.scatter(*zip(*pts), s=10, alpha=.5, label=m).get_facecolor()[0][:3]
        a.scatter(best[m]["R"], best[m]["P"], s=160, marker="*", color=c, edgecolor="k", zorder=3)
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xlabel("Recall"); a.set_ylabel("Precision")
    a.set_title(f"All settings (tol={tol:.2f}px), star = best F1"); a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_pr_scatter.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
