"""과제 1 — Point Operation 기반 영상 분석 (강의 노트 p.4–8, 과제 원문 p.28)

실행: .venv/bin/python task1_point_operation.py
결과: results/task1/ (비교 그림, 개별 결과 영상, stats.csv, stats.md)
영상을 바꾸려면 IMAGES 의 경로만 바꾸면 된다.
"""
import csv
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IMAGES = {  # 이름: 경로. 모두 그레이스케일로 읽는다.
    "dark_rocket": "inputs/rocket.png",
    "bright_ihc": "inputs/immunohistochemistry.png",
    "lowcontrast_moon": "inputs/moon.png",
}
L = 256
BRIGHTNESS_A = 50  # linear brightness: f' = clip(f ± a)
GAMMAS = [0.5, 1.0, 2.0]
OUT = "results/task1"
BAR = "#257de0"


def linear_brightness(f, a):
    # p.4 선형 명암 조절: f' = min(f + a, L-1) / max(f - a, 0)
    return np.clip(f.astype(np.int16) + a, 0, L - 1).astype(np.uint8)


def gamma(f, g):
    # p.5: f' = (L-1) * (f / (L-1))^γ
    lut = np.round((L - 1) * (np.arange(L) / (L - 1)) ** g).astype(np.uint8)
    return lut[f]


def hist_equalize(f):
    # p.6: l' = round(h̃(l) * (L-1)), h̃ = 정규화 누적 히스토그램
    # (cv2.equalizeHist 는 cdf_min 을 빼서 다시 늘리므로 강의 수식과 미세하게 다르다)
    cdf = np.cumsum(np.bincount(f.ravel(), minlength=L)) / f.size
    lut = np.round(cdf * (L - 1)).astype(np.uint8)
    return lut[f]


def stats(img):
    h = np.bincount(img.ravel(), minlength=L)
    return {
        "mean": img.mean(),
        "std": img.std(),
        "min": int(img.min()),
        "max": int(img.max()),
        "levels_used": int((h > 0).sum()),
        "pct_at_0": 100 * h[0] / img.size,
        "pct_at_255": 100 * h[L - 1] / img.size,
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, path in IMAGES.items():
        f = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        assert f is not None, f"cannot read {path}"
        results = {
            "original": f,
            f"linear +{BRIGHTNESS_A}": linear_brightness(f, BRIGHTNESS_A),
            f"linear -{BRIGHTNESS_A}": linear_brightness(f, -BRIGHTNESS_A),
            **{f"gamma {g}": gamma(f, g) for g in GAMMAS},
            "hist. equalization": hist_equalize(f),
        }
        assert np.array_equal(results["gamma 1.0"], f)  # self-check: γ=1 은 항등 변환

        n = len(results)
        fig, ax = plt.subplots(3, n, figsize=(2.6 * n, 7.6))
        hists = {k: np.bincount(v.ravel(), minlength=L) / v.size for k, v in results.items()}
        # 0/255 포화 막대는 y축 계산에서 빼고 넘치면 % 로 표시 (다른 히스토그램이 납작해지지 않게)
        ymax = max(h[1:-1].max() for h in hists.values()) * 1.15
        for i, (label, img) in enumerate(results.items()):
            s = stats(img)
            rows.append({"image": name, "operation": label, **s})
            cv2.imwrite(f"{OUT}/{name}__{label.replace(' ', '_').replace('.', '')}.png", img)
            ax[0, i].imshow(img, cmap="gray", vmin=0, vmax=255)
            ax[0, i].set_title(f"{label}\nmean {s['mean']:.1f} / std {s['std']:.1f}", fontsize=9)
            ax[0, i].axis("off")
            ax[1, i].bar(np.arange(L), hists[label], width=1.0, color=BAR)
            ax[1, i].set_xlim(-1, L)
            ax[1, i].set_ylim(0, ymax)
            for lv, ha in ((0, "left"), (L - 1, "right")):
                if hists[label][lv] > ymax:
                    ax[1, i].text(lv, ymax * 0.97, f"{100 * hists[label][lv]:.1f}% at {lv}", ha=ha, va="top", fontsize=7)
            ax[1, i].set_xlabel("gray level", fontsize=8)
            # 누적 히스토그램: 평활화 후 대각선(직선)에 가까워지는지 확인용 (p.6 h̃)
            ax[2, i].plot(np.arange(L), np.cumsum(hists[label]), color=BAR, lw=2)
            ax[2, i].plot([0, L - 1], [0, 1], color="#9c9c9c", lw=1, ls="--")
            ax[2, i].set_xlim(-1, L)
            ax[2, i].set_ylim(0, 1.02)
            ax[2, i].set_xlabel("gray level", fontsize=8)
            for r in (1, 2):
                ax[r, i].tick_params(labelsize=7)
                for sp in ("top", "right"):
                    ax[r, i].spines[sp].set_visible(False)
        ax[1, 0].set_ylabel("fraction of pixels", fontsize=8)
        ax[2, 0].set_ylabel("cumulative fraction", fontsize=8)
        fig.suptitle(f"{name}  ({path})", fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{OUT}/{name}_compare.png", dpi=130)
        plt.close(fig)

    keys = list(rows[0].keys())
    with open(f"{OUT}/stats.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, keys)
        w.writeheader()
        w.writerows(rows)
    with open(f"{OUT}/stats.md", "w") as fp:
        fp.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in rows:
            fp.write("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.values()) + " |\n")
    print(open(f"{OUT}/stats.md").read())


if __name__ == "__main__":
    main()
