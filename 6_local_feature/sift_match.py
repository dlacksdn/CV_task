"""과제 5: SIFT 검출·매칭, ratio test(0.6/0.75/0.9), RANSAC 전/후 비교.

사용법
  .venv/bin/python sift_match.py   # inputs/ -> results/

<입력폴더>/<조건이름>/ 에 영상 2장을 넣는다. 파일 이름순으로 첫 장 = 기준, 둘째 장 = 변화 영상.
H_gt.txt(기준 -> 변화 정답 homography, 원본 해상도 기준)가 있으면 정답 기준 검증 열을 추가한다.
"""
import argparse
import csv
import glob
import os

import cv2
import numpy as np

RATIOS = [0.6, 0.75, 0.9]          # 과제 원문 p.57
MAX_SIDE = 1000                    # 긴 변이 이보다 크면 축소 (휴대폰 사진 4000px 대비 속도·표시용)
RANSAC_THRESH = 5.0                # 재투영 오차 τ [px], 강의 노트 p.55 OpenCV 예시 값
RANSAC_ITERS = 2000                # OpenCV 기본값
RANSAC_CONF = 0.995                # OpenCV 기본값
GT_THRESH = 5.0                    # 정답 H 로 옮긴 위치와의 거리가 이 이하면 '정답 매칭'
MAX_DRAW = 200                     # 매칭 그림에 그릴 최대 선 수 (수치는 항상 전체 매칭으로 셈)
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".ppm", ".pgm")
GREEN, RED, BLUE = (0, 200, 0), (0, 0, 255), (255, 120, 0)


def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # 휴대폰 사진의 EXIF 회전 정보는 imread가 반영
    if img is None:
        raise SystemExit(f"영상을 읽지 못함: {path}")
    s = min(1.0, MAX_SIDE / max(img.shape[:2]))
    if s < 1.0:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, s


def banner(img, temp):
    if temp:
        cv2.rectangle(img, (0, 0), (img.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(img, "TEMP IMAGES - NOT FOR SUBMISSION", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return img


def draw(img1, kp1, img2, kp2, matches, colors, label):
    """매칭 선을 색별로 그린다. colors[i] 는 matches[i] 의 색. 많으면 MAX_DRAW 개만 무작위(고정 seed)로 그린다."""
    out = cv2.drawMatches(img1, kp1, img2, kp2, [], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    w = img1.shape[1]
    idx = range(len(matches))
    if len(matches) > MAX_DRAW:
        idx = sorted(np.random.default_rng(0).choice(len(matches), MAX_DRAW, replace=False))
        label += f"  (drawn {MAX_DRAW} random of {len(matches)})"
    for m, c in ((matches[i], colors[i]) for i in idx):
        p1 = tuple(map(round, kp1[m.queryIdx].pt))
        x2, y2 = kp2[m.trainIdx].pt
        p2 = (round(x2) + w, round(y2))
        cv2.line(out, p1, p2, c, 1, cv2.LINE_AA)
        cv2.circle(out, p1, 3, c, 1, cv2.LINE_AA)
        cv2.circle(out, p2, 3, c, 1, cv2.LINE_AA)
    h = out.shape[0]
    cv2.rectangle(out, (0, h - 34), (out.shape[1], h), (0, 0, 0), -1)
    cv2.putText(out, label, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def gt_error(kp1, kp2, matches, H_gt):
    """정답 H 로 기준 영상 점을 옮긴 위치와 변화 영상 매칭점 사이 거리 [px]."""
    if H_gt is None or not matches:
        return None
    p1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    p2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    return np.linalg.norm(cv2.perspectiveTransform(p1, H_gt).reshape(-1, 2) - p2, axis=1)


def run_condition(cond_dir, out_dir, temp):
    files = sorted(f for f in glob.glob(os.path.join(cond_dir, "*")) if f.lower().endswith(IMG_EXT))
    if len(files) != 2:
        print(f"건너뜀 {cond_dir}: 영상이 {len(files)}장 (2장이어야 함)")
        return []
    cond = os.path.basename(cond_dir.rstrip("/"))
    os.makedirs(out_dir, exist_ok=True)
    (img1, s1), (img2, s2) = load(files[0]), load(files[1])
    H_gt = None
    if os.path.exists(os.path.join(cond_dir, "H_gt.txt")):
        # 원본 해상도 기준 H 를 축소된 좌표계로 옮김: H' = S2 · H · S1^-1
        H_gt = np.diag([s2, s2, 1]) @ np.loadtxt(os.path.join(cond_dir, "H_gt.txt")) @ np.diag([1 / s1, 1 / s1, 1])

    sift = cv2.SIFT_create()  # 인자 전부 OpenCV 기본값
    kp1, d1 = sift.detectAndCompute(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), None)
    kp2, d2 = sift.detectAndCompute(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), None)

    rich = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS  # 원 크기 = 스케일, 선 = 방향
    kp_img = np.hstack(pad_same_height(cv2.drawKeypoints(img1, kp1, None, BLUE, rich),
                                       cv2.drawKeypoints(img2, kp2, None, BLUE, rich)))
    cv2.imwrite(os.path.join(out_dir, "keypoints.png"), banner(kp_img, temp))

    # 정확한 최근접 이웃(brute-force L2), k=2 -> 1등/2등 거리 비율
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2) if d1 is not None and d2 is not None else []
    rows = []
    for r in RATIOS:
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < r * p[1].distance]
        tag = f"r{r}"
        cv2.imwrite(os.path.join(out_dir, f"ratio_{tag}.png"),
                    banner(draw(img1, kp1, img2, kp2, good, [GREEN] * len(good), f"{cond} ratio<{r}: {len(good)} matches"), temp))

        inl = np.zeros(len(good), bool)
        if len(good) >= 4:  # homography 최소 표본 4쌍
            src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_THRESH, maxIters=RANSAC_ITERS, confidence=RANSAC_CONF)
            if H is not None:
                inl = mask.ravel().astype(bool)
        n, ni = len(good), int(inl.sum())
        colors = [GREEN if i else RED for i in inl]
        cv2.imwrite(os.path.join(out_dir, f"ransac_{tag}_before.png"), banner(draw(
            img1, kp1, img2, kp2, good, colors, f"{cond} ratio<{r} before RANSAC: green inlier {ni} / red outlier {n - ni}"), temp))
        cv2.imwrite(os.path.join(out_dir, f"ransac_{tag}_after.png"), banner(draw(
            img1, kp1, img2, kp2, [m for m, i in zip(good, inl) if i], [GREEN] * ni, f"{cond} ratio<{r} after RANSAC: {ni} inliers"), temp))

        row = dict(condition=cond, ratio=r, kp_ref=len(kp1), kp_changed=len(kp2), ratio_matches=n,
                   inliers=ni, outliers=n - ni, inlier_rate=round(ni / n, 4) if n else "",
                   # 변화 영상의 한 특징점에 몰린 매칭 수의 최댓값 (ratio test 는 한쪽 방향만 보므로 다대일이 생길 수 있음)
                   max_same_target=max(np.bincount([m.trainIdx for m in good])) if n else 0,
                   gray_mean_ref=round(float(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).mean()), 1),
                   gray_mean_changed=round(float(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).mean()), 1))
        if ni:
            # inlier 쌍의 SIFT 방향 차(원형 평균)와 스케일 비(중앙값): 실제로 얼마나 돌고 커졌는지 데이터로 확인
            mi = [m for m, i in zip(good, inl) if i]
            da = np.radians([kp2[m.trainIdx].angle - kp1[m.queryIdx].angle for m in mi])
            row.update(inlier_angle_diff_deg=round(float(np.degrees(np.arctan2(np.sin(da).mean(), np.cos(da).mean()))), 1),
                       inlier_scale_ratio=round(float(np.median([kp2[m.trainIdx].size / kp1[m.queryIdx].size for m in mi])), 3))
        err = gt_error(kp1, kp2, good, H_gt)
        if err is not None:
            ok = err <= GT_THRESH
            row.update(gt_correct_all=int(ok.sum()), gt_correct_in_inliers=int(ok[inl].sum()),
                       gt_correct_in_outliers=int(ok[~inl].sum()),
                       gt_err_inliers_median=round(float(np.median(err[inl])), 2) if ni else "",
                       gt_err_inliers_max=round(float(err[inl].max()), 2) if ni else "")
        rows.append(row)
    print(f"{cond}: kp {len(kp1)}/{len(kp2)}, " + ", ".join(f"r{x['ratio']}: {x['ratio_matches']}->{x['inliers']}" for x in rows))
    return rows


def pad_same_height(a, b):
    h = max(a.shape[0], b.shape[0])
    return [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in (a, b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="?", default="inputs")
    ap.add_argument("out", nargs="?", default="results")
    ap.add_argument("--temp", action="store_true", help="임시 영상: 모든 결과 이미지와 표에 '제출용 아님' 표시")
    a = ap.parse_args()

    cv2.setRNGSeed(0)  # findHomography 의 RANSAC 은 내부에서 고정 seed RNG 를 쓰지만 전역 RNG 도 고정해 둔다
    rows = []
    for d in sorted(glob.glob(os.path.join(a.inputs, "*", ""))):
        rows += run_condition(d, os.path.join(a.out, os.path.basename(d.rstrip("/"))), a.temp)
    if not rows:
        raise SystemExit(f"{a.inputs}/<조건이름>/ 에 영상 2장씩 넣어 주세요.")

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        if a.temp:
            f.write("> **임시 영상 결과, 제출용 아님.** (출처: Oxford VGG Affine 데이터셋, get_temp_inputs.py 참고)\n\n")
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |\n")
    if a.temp:
        open(os.path.join(a.out, "임시영상_결과_제출용아님.txt"), "w").write(
            "이 폴더는 파이프라인 검증용 임시 영상 결과입니다. 보고서에 넣지 마세요.\n")
    print("saved", a.out)


if __name__ == "__main__":
    main()
