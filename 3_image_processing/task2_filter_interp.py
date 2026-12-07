"""과제 2 — Filtering 및 Geometric Operation 분석 (강의 노트 p.9–14, p.23–26, 과제 원문 p.29–30)

실행: .venv/bin/python task2_filter_interp.py
결과: results/task2/partA (filtering), results/task2/partB (interpolation)
영상을 바꾸려면 IMAGE 경로와 (필요하면) CROPS 좌표만 바꾸면 된다.
"""
import csv
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IMAGE = "inputs/astronaut.png"  # 그레이스케일로 읽는다
SEED = 0
NOISE_SIGMA = 20.0  # Gaussian noise 표준편차 (0–255 스케일)
KSIZES = [3, 5, 9]
SCALE = 8  # 1/8 축소
DOWN_INTERP = cv2.INTER_AREA  # 축소는 세 방법 공통으로 INTER_AREA
UP_INTERPS = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}
# 확대 비교용 영역 (x, y, w, h). astronaut 512x512 기준으로 고른 값.
CROPS = {"edge": (112, 144, 128, 128), "texture": (160, 8, 128, 128)}
EDGE_TOP_PCT = 10  # 원본 gradient 크기 상위 10% 화소 = edge 영역
FLAT_BOTTOM_PCT = 50  # 하위 50% 화소 = 평탄 영역
OUT = "results/task2"
COLORS = {"mean": "#257de0", "gaussian": "#f47230", "median": "#00b894",
          "nearest": "#257de0", "bilinear": "#f47230", "bicubic": "#00b894"}


def mse(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    return d[mask].mean() if mask is not None else d.mean()


def psnr(m):
    return 10 * np.log10(255.0**2 / m)


def region_masks(f):
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return mag >= np.percentile(mag, 100 - EDGE_TOP_PCT), mag <= np.percentile(mag, FLAT_BOTTOM_PCT)


def metrics(ref, img, edge, flat):
    m, me, mf = mse(ref, img), mse(ref, img, edge), mse(ref, img, flat)
    return {"MSE": m, "PSNR": psnr(m), "MSE_edge": me, "PSNR_edge": psnr(me), "MSE_flat": mf, "PSNR_flat": psnr(mf)}


def crop(img, key):
    x, y, w, h = CROPS[key]
    return img[y:y + h, x:x + w]


def save_table(rows, path):
    keys = list(rows[0].keys())
    with open(path + ".csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, keys)
        w.writeheader()
        w.writerows(rows)
    with open(path + ".md", "w") as fp:
        fp.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in rows:
            fp.write("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.values()) + " |\n")
    print(open(path + ".md").read())


def show_grid(panels, ncols, path, title, cell=3.0):
    nrows = -(-len(panels) // ncols)
    fig, ax = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * nrows + 0.4), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, (label, img) in zip(ax.ravel(), panels):
        a.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        a.set_title(label, fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def line_panels(rows, xkey, groups, path, title):
    """PSNR 전체/edge/flat 을 같은 y축의 small multiple 로 그린다."""
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for a, (col, name) in zip(ax, [("PSNR", "whole image"), ("PSNR_edge", f"edge region (top {EDGE_TOP_PCT}% grad.)"),
                                   ("PSNR_flat", f"flat region (bottom {FLAT_BOTTOM_PCT}% grad.)")]):
        for g in groups:
            rs = [r for r in rows if r["method"] == g]
            xs = [r[xkey] for r in rs]
            ys = [r[col] for r in rs]
            a.plot(xs, ys, color=COLORS[g], lw=2, marker="o", ms=8, label=g)
            a.annotate(g, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
        base = [r for r in rows if r["method"] in ("noisy", "-")]
        if base:
            a.axhline(base[0][col], color="#9c9c9c", ls="--", lw=1)
            a.text(a.get_xlim()[0], base[0][col], " noisy input", va="bottom", fontsize=7, color="#555555")
        a.set_title(name, fontsize=9)
        a.set_xlabel(xkey, fontsize=8)
        a.grid(alpha=0.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0].set_ylabel("PSNR [dB]")
    ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def part_a(f, edge, flat):
    out = f"{OUT}/partA"
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    noisy = np.clip(np.round(f + rng.normal(0, NOISE_SIGMA, f.shape)), 0, 255).astype(np.uint8)
    cv2.imwrite(f"{out}/noisy.png", noisy)

    rows = [{"method": "noisy", "ksize": "-", "gauss_sigma": "-", **metrics(f, noisy, edge, flat)}]
    results = {}
    for k in KSIZES:
        sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8  # OpenCV 가 sigma=0 일 때 ksize 로 계산하는 값
        results[("mean", k)] = cv2.blur(noisy, (k, k))
        results[("gaussian", k)] = cv2.GaussianBlur(noisy, (k, k), sigma)
        results[("median", k)] = cv2.medianBlur(noisy, k)
        for m in ("mean", "gaussian", "median"):
            rows.append({"method": m, "ksize": k, "gauss_sigma": round(sigma, 2) if m == "gaussian" else "-",
                         **metrics(f, results[(m, k)], edge, flat)})
    for (m, k), img in results.items():
        cv2.imwrite(f"{out}/{m}_{k}x{k}.png", img)
    order_m = ["noisy", "mean", "gaussian", "median"]
    save_table(sorted(rows, key=lambda r: (order_m.index(r["method"]), str(r["ksize"]))), f"{out}/metrics")

    order = [(m, k) for m in ("mean", "gaussian", "median") for k in KSIZES]
    show_grid([("original", f), (f"noisy (σ={NOISE_SIGMA:g})", noisy), ("", np.full_like(f, 255))]
              + [(f"{m} {k}x{k}  PSNR {psnr(mse(f, results[(m, k)])):.2f}", results[(m, k)]) for m, k in order],
              3, f"{out}/full_grid.png", "Part A: denoising (rows: original/noisy, mean, gaussian, median)")
    for key in CROPS:
        show_grid([("original", crop(f, key)), ("noisy", crop(noisy, key)), ("", np.full((8, 8), 255, np.uint8))]
                  + [(f"{m} {k}x{k}", crop(results[(m, k)], key)) for m, k in order],
                  3, f"{out}/crop_{key}.png", f"Part A: {key} crop {CROPS[key]} (x, y, w, h)")
    line_panels([r for r in rows], "ksize", ["mean", "gaussian", "median"], f"{out}/psnr_vs_ksize.png",
                "Part A: PSNR vs kernel size (dashed = noisy input)")


def part_b(f, edge, flat):
    out = f"{OUT}/partB"
    os.makedirs(out, exist_ok=True)
    h, w = f.shape
    small = cv2.resize(f, (w // SCALE, h // SCALE), interpolation=DOWN_INTERP)
    cv2.imwrite(f"{out}/small_1_{SCALE}.png", small)
    rows, ups = [], {}
    for name, flag in UP_INTERPS.items():
        up = cv2.resize(small, (w, h), interpolation=flag)
        assert up.shape == f.shape  # self-check: 원래 크기로 복원됐는지
        ups[name] = up
        cv2.imwrite(f"{out}/up_{name}.png", up)
        rows.append({"method": name, **metrics(f, up, edge, flat)})
    save_table(rows, f"{out}/metrics")

    show_grid([("original", f), (f"1/{SCALE} ({small.shape[1]}x{small.shape[0]}, INTER_AREA)", small)]
              + [(f"{n}  PSNR {r['PSNR']:.2f}", ups[n]) for n, r in zip(ups, rows)],
              5, f"{out}/full_grid.png", f"Part B: downscale 1/{SCALE} then upscale", cell=3.2)
    for key in CROPS:
        show_grid([("original", crop(f, key))] + [(n, crop(u, key)) for n, u in ups.items()],
                  4, f"{out}/crop_{key}.png", f"Part B: {key} crop {CROPS[key]} (x, y, w, h)", cell=3.4)
        # 개별 crop 을 4배 nearest 로 키워 저장 (보고서에 그대로 넣기 쉽게)
        for n, img in [("original", f), *ups.items()]:
            cv2.imwrite(f"{out}/crop_{key}_{n}_x4.png", cv2.resize(crop(img, key), None, fx=4, fy=4,
                                                                   interpolation=cv2.INTER_NEAREST))


def main():
    f = cv2.imread(IMAGE, cv2.IMREAD_GRAYSCALE)
    assert f is not None, f"cannot read {IMAGE}"
    f = f[: f.shape[0] // SCALE * SCALE, : f.shape[1] // SCALE * SCALE]  # 8의 배수로 잘라 축소·확대 후 크기를 맞춘다
    z = np.zeros((4, 4), np.uint8)
    assert mse(f, f) == 0 and abs(psnr(mse(z, z + 1)) - 48.13) < 0.01  # self-check: 오차 1 이면 PSNR=20log10(255)
    edge, flat = region_masks(f)
    os.makedirs(OUT, exist_ok=True)
    vis = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
    vis[edge] = (48, 112, 244)
    vis[flat] = (vis[flat] * 0.5 + np.array([224, 125, 37]) * 0.5).astype(np.uint8)
    for key, (x, y, w, h) in CROPS.items():
        cv2.rectangle(vis, (x, y), (x + w - 1, y + h - 1), (0, 255, 255), 2)
        cv2.putText(vis, key, (x + 3, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imwrite(f"{OUT}/regions.png", vis)  # 주황=edge 영역, 파랑=flat 영역, 노랑 박스=crop
    print("== Part A ==")
    part_a(f, edge, flat)
    print("== Part B ==")
    part_b(f, edge, flat)


if __name__ == "__main__":
    main()
