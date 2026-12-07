"""과제 (3D Vision, 강의 노트 기말 1) p.54): StereoSGBM 시차 맵 → 깊이 z = bf/p → 실제 거리와 비교.

실행:  .venv/bin/python stereo_depth.py [설정 파일]      (기본: config_middlebury_piano.json)
결과:  results/<설정의 name>/  (그림 PNG + metrics.md)
설정 파일 항목: left, right(영상 경로), scale(축소 비율), baseline_m(카메라 간 거리), focal_px(초점거리), sgbm(StereoSGBM 인자), points(실측 거리를 잰 화소와 거리).
"""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

TEX_STD_THR = 3.0   # 질감 없음: blockSize×blockSize 창 안 밝기 표준편차 < 3 (0~255 기준)
EDGE_JUMP_PX = 1.0  # 물체 경계: 이웃 화소 사이 시차 차이 > 1 px
EDGE_BAND_PX = 3    # 경계 띠 반폭(px). blockSize 창이 경계에 걸치는 범위를 덮도록
PATCH = 2           # 실측 지점 깊이 = (2*PATCH+1)^2 창 안 유효 화소의 중앙값
BIN_M = 0.25        # 거리 구간 폭(m)


def depth_from_disp(p, b, f):
    """식 (12.11) z = b f / p. p <= 0 이거나 NaN이면 NaN."""
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, b * f / p, np.nan)


# 자체 확인: 강의 p.31 표 (b = 12 cm, f = 700 px → p = 84, 16.8, 8.4 px 이면 1, 5, 10 m)
assert np.allclose(depth_from_disp([84, 16.8, 8.4], 0.12, 700), [1, 5, 10])
assert np.isnan(depth_from_disp([0, -1], 0.12, 700)).all()


def read_pfm(path):
    # cv2.imread 로 읽은 값이 헤더 규격대로 읽은 값과 달라 직접 읽는다
    with open(path, "rb") as fh:
        kind, size, scale = (fh.readline().strip() for _ in range(3))
        assert kind == b"Pf", f"흑백 PFM만 지원: {path}"
        w, h = map(int, size.split())
        a = np.fromfile(fh, "<f4" if float(scale) < 0 else ">f4", w * h).reshape(h, w)
    return a[::-1].astype(np.float64)  # PFM은 아래 행부터 저장


def sift_matches(a, b_):
    """SIFT + 비율 검사 + RANSAC(기초 행렬 F)으로 남은 대응점 (강의 p.35)."""
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(a, None)
    k2, d2 = sift.detectAndCompute(b_, None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    assert len(good) >= 8, f"대응점이 {len(good)}개뿐이라 정렬 확인을 할 수 없음"
    F, inl = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.999)
    inl = inl.ravel() == 1
    return p1[inl], p2[inl], F


def align_stats(p1, p2):
    dy, dx = p2[:, 1] - p1[:, 1], p1[:, 0] - p2[:, 0]
    ady = np.abs(dy)
    st = {"median abs(dy) px": np.median(ady), "95% abs(dy) px": np.percentile(ady, 95), "max abs(dy) px": ady.max(),
          "dx (= d) min px": dx.min(), "dx (= d) median px": np.median(dx), "dx (= d) max px": dx.max()}
    return {"matches": len(dy), **{k_: float(v) for k_, v in st.items()}}


# ---------------------------------------------------------------- 설정, 입력
cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config_middlebury_piano.json"
with open(cfg_path, encoding="utf-8") as fh:
    cfg = json.load(fh)
s = cfg["scale"]
b = cfg.get("baseline_m")
NO_B = b is None                        # baseline을 아직 모르면 깊이를 b 단위(z/b = f/p)로만 낸다
if NO_B:
    b = 1.0
ZU = "b" if NO_B else "m"              # 깊이 단위
f = cfg["focal_px"] * s                 # 영상을 s배로 줄이면 f(px)도 s배
doffs = cfg.get("doffs_px", 0.0) * s    # 두 주점의 x 차이 (카메라 한 대를 옮겨 찍었으면 0)
banner = cfg.get("banner", "")
sg = dict(cfg["sgbm"])
mode = sg.pop("mode", "SGBM")
out = os.path.join("results", cfg["name"])
os.makedirs(out, exist_ok=True)


def load(path):
    im = cv2.imread(path)
    assert im is not None, f"영상을 읽지 못함: {path}"
    return im if s == 1 else cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


L, R = load(cfg["left"]), load(cfg["right"])
assert L.shape == R.shape, f"좌·우 영상 크기가 다름: {L.shape} vs {R.shape}"
H, W = L.shape[:2]
shift_y = cfg.get("right_shift_y_px", 0) * s   # 과제 원문 요구 밖: 오른쪽 영상 세로 평행이동(원본 px 기준 값)
if shift_y:
    R = cv2.warpAffine(R, np.float32([[1, 0, 0], [0, 1, shift_y]]), (W, H))
gl, gr = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (L, R))

# ---------------------------------------------------------------- 정렬 확인 (+ 선택: 보정)
p1, p2, F = sift_matches(gl, gr)
align = {"after y-shift" if shift_y else "before": align_stats(p1, p2)}
if cfg.get("rectify", False):
    # 과제 원문 요구 밖. 보정 호모그래피가 f와 주점을 바꾸므로 이후 z는 근사값이다.
    ok, H1, H2 = cv2.stereoRectifyUncalibrated(p1, p2, F, (W, H))
    assert ok, "stereoRectifyUncalibrated 실패"
    L, R = cv2.warpPerspective(L, H1, (W, H)), cv2.warpPerspective(R, H2, (W, H))
    gl, gr = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (L, R))
    align["after rectify"] = align_stats(*sift_matches(gl, gr)[:2])

# ---------------------------------------------------------------- StereoSGBM → 시차 → 깊이
sgbm = cv2.StereoSGBM_create(**sg, mode=getattr(cv2, f"StereoSGBM_MODE_{mode}"))
raw = sgbm.compute(gl, gr)
assert raw.dtype == np.int16 and cv2.StereoMatcher_DISP_SCALE == 16
d = raw.astype(np.float64) / cv2.StereoMatcher_DISP_SCALE   # 고정소수점(소수 4비트) → px
rejected = raw < sg["minDisparity"] * cv2.StereoMatcher_DISP_SCALE  # 무효 화소는 (minDisparity-1)*16
d[rejected] = np.nan
p = d + doffs                                   # 식 (12.11)의 p (주점 기준 x 좌표 차이)
z = depth_from_disp(p, b, f)
nonpos = ~rejected & ~(p > 0)                   # 매칭은 됐지만 p <= 0 → 깊이 정의 안 됨
strip = np.zeros((H, W), bool)
strip[:, :sg["minDisparity"] + sg["numDisparities"]] = True   # 탐색 범위가 영상 밖으로 나가는 왼쪽 띠
invalid = np.isnan(z)
evalm = ~strip                                  # 통계는 왼쪽 띠를 뺀 영역에서

gt_d = z_gt = None
if cfg.get("gt_disparity"):
    g = read_pfm(cfg["gt_disparity"])
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_NEAREST) * s   # 시차(px)도 s배
    gt_d = np.where(np.isfinite(g), g, np.nan)
    z_gt = depth_from_disp(gt_d + doffs, b, f)

# ---------------------------------------------------------------- 영역 구분 (질감 없음 / 물체 경계 / 나머지)
k = sg["blockSize"]
g32 = gl.astype(np.float64)
mu = cv2.blur(g32, (k, k))
tex_std = np.sqrt(np.maximum(cv2.blur(g32 * g32, (k, k)) - mu * mu, 0))
ref = gt_d if gt_d is not None else d           # GT가 없으면 SGBM 시차의 급변으로 경계를 잡는다
jump = np.zeros((H, W), bool)
with np.errstate(invalid="ignore"):
    jx = np.abs(np.diff(ref, axis=1)) > EDGE_JUMP_PX
    jy = np.abs(np.diff(ref, axis=0)) > EDGE_JUMP_PX
jump[:, 1:] |= jx; jump[:, :-1] |= jx; jump[1:] |= jy; jump[:-1] |= jy
boundary = cv2.dilate(jump.astype(np.uint8), np.ones((2 * EDGE_BAND_PX + 1,) * 2, np.uint8)) > 0
textureless = (tex_std < TEX_STD_THR) & ~boundary
regions = {"all": np.ones((H, W), bool), "object boundary": boundary,
           "textureless (non-boundary)": textureless, "other": ~boundary & ~textureless}
occluded = None
if gt_d is not None:
    # 가림: 왼쪽 화소 x가 오른쪽 영상 xr = x - d 로 가는데, 그 오른쪽의 더 가까운 화소가 xr 이하로 가면 가려진다
    xr = np.where(np.isnan(gt_d), np.inf, np.arange(W) - gt_d)
    rmin = np.minimum.accumulate(xr[:, ::-1], axis=1)[:, ::-1]
    occluded = np.isfinite(xr) & (np.hstack([rmin[:, 1:], np.full((H, 1), np.inf)]) < xr)
    regions["occluded in right view (GT, overlaps rows above)"] = occluded

# ---------------------------------------------------------------- 수치
lines = []
if banner:
    lines += [f"> **{banner}** / 임시 영상 결과, 제출용 아님", ""]
lines += [f"설정: `{cfg_path}`", "",
          f"영상 크기(축소 후): {W}×{H}, scale = {s}", f"b = {'미정 (깊이는 b 단위, z/b = f/p)' if NO_B else str(b) + ' m'}, f = {cfg['focal_px']} × {s} = {f:.3f} px, "
          f"doffs = {cfg.get('doffs_px', 0.0)} × {s} = {doffs:.4f} px", "",
          f"SGBM: {cfg['sgbm']}", ""]

lines += ["## 정렬 확인 (SIFT + RANSAC 인라이어, dy = y_right - y_left)", "",
          "| 단계 | " + " | ".join(next(iter(align.values()))) + " |", "|---" * (len(next(iter(align.values()))) + 1) + "|"]
for kname, st in align.items():
    lines.append(f"| {kname} | " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in st.values()) + " |")
last = list(align.values())[-1]   # SGBM에 실제로 들어간 영상 기준
dmin, dmax = last["dx (= d) min px"], last["dx (= d) max px"]
mind = int(np.floor(dmin))
lines += ["", f"참고: SGBM 입력 영상의 대응점 dx 범위 {dmin:.1f} ~ {dmax:.1f} px → 이 범위를 덮으려면 "
          f"minDisparity <= {mind}, numDisparities >= {int(np.ceil((dmax - mind + 1) / 16) * 16)} (16의 배수). "
          f"현재 {sg['minDisparity']}, {sg['numDisparities']}. SIFT 대응점이 없는 질감 없는 곳은 이 범위 밖일 수 있으니 여유를 둔다.", ""]
if shift_y:
    lines += [f"주의: 오른쪽 영상을 세로로 {shift_y:+.2f} px(축소 후) 평행이동했다 (right_shift_y_px, 과제 원문 요구 밖).", ""]
if "after rectify" in align:
    lines += ["주의: rectify=true (과제 요구 밖). 보정 호모그래피가 f, 주점, 가로 위치를 바꾸므로 z = bf/p 결과를 믿을 수 없다. "
              "정렬 확인용으로만 쓴다.", ""]

ev = evalm
lines += ["## 무효 화소 (왼쪽 띠 포함 전체 화소 기준)", "",
          "| 구분 | 화소 비율 |", "|---|---|",
          f"| 유효 (깊이 있음) | {(~invalid).mean():.2%} |",
          f"| 왼쪽 띠 (x < minDisparity+numDisparities = {sg['minDisparity'] + sg['numDisparities']}) | {strip.mean():.2%} |",
          f"| SGBM 거부 (왼쪽 띠 밖) | {(rejected & ev).mean():.2%} |",
          f"| p <= 0 (왼쪽 띠 밖) | {(nonpos & ev).mean():.2%} |", ""]

hdr = "| 영역 | 화소 비율 | 무효 비율 |"
if gt_d is not None:
    hdr += " GT 비교 화소 | median abs(dz) m | mean abs(dz) m | median abs(dz)/z | bad1 (abs(dd)>1px) |"
lines += ["## 영역별 통계 (왼쪽 띠 제외)", "",
          f"질감 없음: {k}×{k} 창 밝기 표준편차 < {TEX_STD_THR}. 물체 경계: "
          f"{'GT' if gt_d is not None else 'SGBM'} 시차가 이웃과 {EDGE_JUMP_PX} px 넘게 다른 곳에서 ±{EDGE_BAND_PX} px 띠. "
          "dz, dd는 유효 화소 중 GT가 있는 화소만.", "", hdr, "|" + "---|" * (hdr.count("|") - 1)]
for rname, m in regions.items():
    m = m & ev
    row = f"| {rname} | {m.sum() / ev.sum():.2%} | {invalid[m].mean():.2%} |"
    if gt_d is not None:
        c = m & ~invalid & np.isfinite(gt_d)
        dz = np.abs(z[c] - z_gt[c])
        row += (f" {c.sum()} | {np.median(dz):.3f} | {dz.mean():.3f} | {np.median(dz / z_gt[c]):.2%} |"
                f" {(np.abs(d[c] - gt_d[c]) > 1).mean():.2%} |")
    lines.append(row)
lines.append("")

if gt_d is not None:
    lines += ["## GT 거리 구간별 (왼쪽 띠 제외)", "",
              "이론 dz(1px) = z^2 / (b f): 시차 오차 1 px가 만드는 깊이 오차 (강의 p.31), z는 구간 중앙.", "",
              "| GT z 구간 (m) | 화소 수 | 무효 비율 | median abs(dd) px | median abs(dz) m | 이론 dz(1px) m |",
              "|---|---|---|---|---|---|"]
    zg = np.where(ev & np.isfinite(z_gt), z_gt, np.nan)
    bins_ = np.arange(np.floor(np.nanmin(zg) / BIN_M) * BIN_M, np.nanmax(zg) + BIN_M, BIN_M)
    bin_rows = []
    for lo, hi in zip(bins_[:-1], bins_[1:]):
        m = (zg >= lo) & (zg < hi)
        if m.sum() < 500:   # 화소가 너무 적은 구간은 생략
            continue
        c = m & ~invalid
        zm = (lo + hi) / 2
        r_ = (lo, hi, m.sum(), invalid[m].mean(), np.median(np.abs(d[c] - gt_d[c])),
              np.median(np.abs(z[c] - z_gt[c])), zm * zm / (b * f))
        bin_rows.append(r_)
        lines.append(f"| {lo:.2f}–{hi:.2f} | {r_[2]} | {r_[3]:.2%} | {r_[4]:.3f} | {r_[5]:.3f} | {r_[6]:.3f} |")
    lines.append("")

lines += ["## 실측 지점", "",
          f"(u, v)는 원본 영상 좌표. 깊이는 축소 영상에서 {2 * PATCH + 1}×{2 * PATCH + 1} 창의 유효 화소 중앙값. "
          "z_true 출처가 GT면 공개 기준 시차(disp0.pfm)에서 같은 식으로 환산한 값이며 실측이 아니다.", "",
          f"| # | 이름 | (u, v) | z_true m | z_true 출처 | z_stereo {ZU} | p px | 창 안 유효 비율 | abs err m | rel err | 이론 dz(1px) m |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
pts = []
for i, pt in enumerate(cfg.get("points", []), 1):
    u, v = int(round(pt["u"] * s)), int(round(pt["v"] * s))
    assert 0 <= u < W and 0 <= v < H, f"지점 {pt['name']} 좌표가 영상 밖"
    win = np.s_[max(v - PATCH, 0):v + PATCH + 1, max(u - PATCH, 0):u + PATCH + 1]
    zw = z[win][np.isfinite(z[win])]
    zs = np.median(zw) if zw.size else np.nan
    pw = p[win][np.isfinite(p[win])]
    zt, src = pt.get("z_true_m"), "measured"
    if zt is None and z_gt is not None and np.isfinite(z_gt[win]).any():
        zt, src = np.nanmedian(z_gt[win]), "GT disparity"
    zt = np.nan if zt is None or NO_B else float(zt)   # b를 모르면 m 단위 비교 불가
    pts.append((i, u, v, zs, zt))
    lines.append(f"| {i} | {pt['name']} | ({pt['u']}, {pt['v']}) | {zt:.3f} | {src} | {zs:.3f} | "
                 f"{np.median(pw) if pw.size else np.nan:.2f} | {zw.size / z[win].size:.0%} | {abs(zs - zt):.3f} | "
                 f"{abs(zs - zt) / zt:.2%} | {zt * zt / (b * f):.3f} |")
lines.append("")

with open(os.path.join(out, "metrics.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("\n".join(lines))

# ---------------------------------------------------------------- 그림 (한글 폰트가 없어 그림 글자는 영어)
INVALID_C = "#e8710a"
OCC_C = "#7b3fb5"
rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
if "after rectify" in align:
    banner = (banner + " / " if banner else "") + "UNCALIBRATED RECTIFY: depth not reliable"
title = lambda t: f"{t}\n[{banner}]" if banner else t


def save(fig, name):
    fig.savefig(os.path.join(out, name), dpi=130, bbox_inches="tight")
    plt.close(fig)


def mark_points(ax, color="black"):
    for i, u, v, zs, zt in pts:
        ax.plot(u, v, "o", ms=8, mfc="white", mec=color, mew=2)
        ax.annotate(str(i), (u, v), xytext=(6, -6), textcoords="offset points", fontsize=10,
                    fontweight="bold", color=color, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def map_panel(ax, img, cmap, label, vmin, vmax, bad):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(bad)
    im = ax.imshow(np.ma.masked_invalid(img), cmap=cm, vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02).set_label(label)
    ax.axis("off")


# 1) 좌·우 입력 + 수평선 (정렬돼 있으면 같은 물체가 같은 선 위에 있다)
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for ax, im, t in zip(axs, (L, R), ("left (reference)", "right")):
    ax.imshow(rgb(im))
    for y in np.linspace(0, H, 12)[1:-1]:
        ax.axhline(y, color="#00a2ff", lw=0.8)
    ax.set_title(t)
    ax.axis("off")
fig.suptitle(title(f"Input stereo pair ({W}x{H}); median |dy| of SIFT matches = "
                   f"{list(align.values())[-1]['median abs(dy) px']:.2f} px"))
save(fig, "01_inputs.png")

# 2) 시차 맵
fig, ax = plt.subplots(figsize=(9, 6))
dv = np.nanpercentile(d, [1, 99])
map_panel(ax, d, "Blues", "disparity d [px] (SGBM output / 16)", dv[0], dv[1], INVALID_C)
ax.legend(handles=[Patch(color=INVALID_C, label="invalid")], loc="lower right", fontsize=9)
ax.set_title(title(f"Disparity map (StereoSGBM, numDisparities={sg['numDisparities']}, blockSize={k})"))
save(fig, "02_disparity.png")

# 3) 깊이 맵 + 실측 지점
zrange = np.nanpercentile(z_gt if z_gt is not None else z, [1, 99])
fig, ax = plt.subplots(figsize=(9, 6))
map_panel(ax, z, "Blues", "z / b = f / p  (baseline units)" if NO_B else "depth z = b f / p [m]", zrange[0], zrange[1], INVALID_C)
mark_points(ax)
ax.legend(handles=[Patch(color=INVALID_C, label="invalid (no depth)")], loc="lower right", fontsize=9)
ax.set_title(title(("Depth / baseline map (b not yet measured," if NO_B else f"Depth map (b={b} m,") + f" f={f:.1f} px, doffs={doffs:.2f} px); numbers = measured points"))
save(fig, "03_depth.png")

# 4) 무효 화소 구분
cat = np.zeros((H, W), int)
cat[strip & invalid] = 1
cat[rejected & ~strip] = 2
cat[nonpos & ~strip] = 3
cols = ["#d9d9d9", "#6b6b6b", "#2a78d6", INVALID_C]
names = ["valid", "left strip: search range outside image", "rejected by SGBM (uniqueness / L-R check / speckle)", "matched but p <= 0"]
fig, ax = plt.subplots(figsize=(9, 6))
ax.imshow(np.array([matplotlib.colors.to_rgb(c) for c in cols])[cat])
ax.legend(handles=[Patch(color=c, label=f"{n} ({(cat == j).mean():.1%})") for j, (c, n) in enumerate(zip(cols, names))],
          loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=9, frameon=False)
ax.set_title(title("Invalid-disparity pixels by cause"))
ax.axis("off")
save(fig, "04_invalid.png")

# 5) 영역 구분
over = np.dstack([gl] * 3).astype(np.float64) / 255 * 0.6 + 0.4
over[textureless] = matplotlib.colors.to_rgb("#2a78d6")
over[boundary] = matplotlib.colors.to_rgb(INVALID_C)
if occluded is not None:
    over[occluded] = matplotlib.colors.to_rgb(OCC_C)
over[strip] *= 0.5
fig, ax = plt.subplots(figsize=(9, 6))
ax.imshow(over)
ax.legend(handles=[Patch(color="#2a78d6", label=f"textureless (local std < {TEX_STD_THR})"),
                   Patch(color=INVALID_C, label=f"object boundary (+-{EDGE_BAND_PX} px, from {'GT' if gt_d is not None else 'SGBM'} disparity)"),
                   Patch(color="#555555", label="left strip (excluded from stats)")]
          + ([Patch(color=OCC_C, label="occluded in right view (from GT)")] if occluded is not None else []),
          loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=9, frameon=False)
ax.set_title(title("Regions used in the statistics"))
ax.axis("off")
save(fig, "05_regions.png")

if gt_d is not None:
    # 6) GT 깊이 / SGBM 깊이 / 절대 오차
    err = np.abs(z - z_gt)
    fig, axs = plt.subplots(1, 3, figsize=(20, 5))
    map_panel(axs[0], z_gt, "Blues", "GT depth [m]", zrange[0], zrange[1], "#9e9e9e")
    axs[0].set_title("GT depth (from published disparity, gray = no GT)")
    map_panel(axs[1], z, "Blues", "SGBM depth [m]", zrange[0], zrange[1], INVALID_C)
    axs[1].set_title("SGBM depth (orange = invalid)")
    map_panel(axs[2], err, "Reds", "|z_SGBM - z_GT| [m]", 0, np.nanpercentile(err, 95), "#9e9e9e")
    axs[2].set_title("Absolute depth error (gray = invalid or no GT)")
    fig.suptitle(title("SGBM vs published ground truth"))
    save(fig, "06_gt_vs_sgbm.png")

    # 7) 거리별 오차와 이론 dz(1px)
    br = np.array(bin_rows)
    zc = (br[:, 0] + br[:, 1]) / 2
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(zc, br[:, 5], "-o", lw=2, ms=8, color="#2a78d6", label="measured: median |z_SGBM - z_GT|")
    ax.plot(zc, br[:, 6], "--", lw=2, color="#6b6b6b", label="theory: z^2/(b f) x 1 px")
    ax.set_xlabel("GT depth z [m] (bin centre)")
    ax.set_ylabel("depth error [m]")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax.set_title(title("Depth error vs distance"))
    save(fig, "07_error_vs_depth.png")

print(f"\n저장: {out}/")
