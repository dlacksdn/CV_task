# 컴퓨터비전 과제 코드 (AIE3008)

이 저장소는 컴퓨터비전 과제의 실험 코드입니다. 결과 그림과 해석은 제출한 PDF 보고서에 있고, 여기에는 그 결과를 다시 만드는 데 필요한 코드와 입력 영상만 두었습니다.

---

## 폴더와 보고서의 짝

이 표는 "보고서 하나가 어느 폴더의 코드로 만들어졌는가"를 묻습니다.

| 보고서 | 폴더 | 실험 코드 |
|---|---|---|
| 1) Image Processing 과제 1 (점 연산) | `3_image_processing` | `task1_point_operation.py` |
| 2) Image Processing 과제 2 A (필터) | `3_image_processing` | `task2_filter_interp.py` |
| 3) Image Processing 과제 2 B (보간) | `3_image_processing` | `task2_filter_interp.py` |
| 4) Edge | `4_edge` | `edge_eval.py` |
| 5) Segmentation | `5_segmentation` | `slic_superpixel.py` |
| 6) Local feature | `6_local_feature` | `sift_match.py` |
| 7) 3D | `7_3D` | `stereo_depth.py` |
| 8) 딥러닝 | `8_DeepLearning` | `mnist_experiments.py` |
| 9) CNN | `9_CNN` | `cnn_mnist.py` |
| 10) ViT | `10_ViT` | `train.py`, `attn.py`, `plots.py` |

---

## 준비

- 실행한 환경: Ubuntu (WSL2), Python 3.10.12. 8) ~ 10)은 NVIDIA GeForce RTX 4060 Ti 그래픽카드로 학습했습니다.
- 폴더마다 필요한 패키지가 달라서 가상 환경을 따로 만들었습니다. 각 폴더 안에서 아래처럼 준비합니다.

```bash
cd 4_edge
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

- `9_CNN`의 PyTorch는 CUDA 12.4용 판이라 내려받을 주소를 하나 더 줍니다.

```bash
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

- 결과는 각 폴더 안의 `results/`에 새로 생깁니다.

---

## 과제별 실행 방법

모든 명령은 해당 폴더 안에서 실행합니다.

### 1) ~ 3) Image Processing (`3_image_processing`)

```bash
.venv/bin/python task1_point_operation.py   # 과제 1: 선형 밝기, 감마, 평활화 → results/task1/
.venv/bin/python task2_filter_interp.py     # 과제 2 A·B: 필터, 보간 → results/task2/partA, partB
```

- 입력 영상은 `inputs/`에 있습니다 (scikit-image 예제 영상. `get_inputs.py`로 다시 받을 수 있습니다).
- 노이즈 난수는 seed 0으로 고정했습니다.

### 4) Edge (`4_edge`)

```bash
.venv/bin/python edge_eval.py               # Sobel, LoG, Canny 매개변수 조합 → results/12003/
```

- 입력은 BSDS500의 12003번 영상과 사람 5명이 그린 정답 경계(`data/BSDS500/`)입니다.

### 5) Segmentation (`5_segmentation`)

```bash
.venv/bin/python slic_superpixel.py         # K, m을 바꾼 SLIC 결과 → results/coffee/
.venv/bin/python check_compactness.py       # (참고) 라이브러리의 compactness가 강의 식의 m과 같은지 확인
```

### 6) Local feature (`6_local_feature`)

```bash
.venv/bin/python sift_match.py              # 회전, 조명 두 조건 → results/
```

- `inputs/rotation/`, `inputs/illumination/`에 직접 찍은 사진이 2장씩 있습니다. 파일 이름순으로 첫 장이 기준 영상입니다.

### 7) 3D (`7_3D`)

```bash
.venv/bin/python stereo_depth.py config_v2_noshift.json     # 직접 찍은 사진, 세로 이동 없음
.venv/bin/python stereo_depth.py config_v2_yshift.json      # 직접 찍은 사진, 세로 이동 후처리
.venv/bin/python stereo_depth.py config_middlebury_piano.json   # 공개 데이터 (깊이가 틀리는 영역 분석)
```

- 직접 찍은 사진은 `inputs/my_photos_v2/`에 있습니다. 카메라 간 거리, 초점거리, 줄자로 잰 실제 거리는 설정 파일에 있습니다.
- 공개 데이터(Middlebury 2014 Piano)는 용량이 커서 올리지 않았습니다. 아래처럼 받아서 넣습니다.

```bash
curl -O https://vision.middlebury.edu/stereo/data/scenes2014/zip/Piano-perfect.zip
unzip Piano-perfect.zip
cp Piano-perfect/{im0.png,im1.png,disp0.pfm} inputs/middlebury2014_piano/
```

### 8) 딥러닝 (`8_DeepLearning`)

```bash
.venv/bin/python mnist_experiments.py       # 기본 과제 + 비교 실험 → results/
```

- MNIST는 처음 실행할 때 `data/`에 자동으로 받습니다.
- 학습 시간은 모두 합쳐 약 11분이었습니다.

### 9) CNN (`9_CNN`)

```bash
.venv/bin/python cnn_mnist.py               # 모델 7개 학습, 이동 실험, 필터 시각화 → results/
```

- 학습 시간은 모두 합쳐 약 5분이었습니다.

### 10) ViT (`10_ViT`)

```bash
bash run_all.sh                             # 24개 설정 학습 → results/runs/, results/ckpt/
.venv/bin/python attn.py                    # Attention Map, Attention Rollout → results/figures/
.venv/bin/python plots.py                   # 그래프와 수치 표 → results/figures/, results/summary.md
```

- CIFAR-10은 처음 실행할 때 `data/`에 자동으로 받습니다.
- 사전학습 가중치(`deit_tiny_patch16_224.fb_in1k`, `resnet18.a1_in1k`)는 timm이 자동으로 받습니다.
- 24개 설정 학습에 약 96분이 걸렸습니다. 끝난 설정은 다시 돌리지 않으므로, 중간에 끊겨도 다시 실행하면 이어집니다.
- 설정 하나만 돌릴 때: `.venv/bin/python train.py --model vit --init scratch --frac 0.1 --patch 4`

---

## 올리지 않은 것

| 무엇 | 이유 |
|---|---|
| `results/` (결과 그림, 수치 표, 학습된 가중치) | 위 명령으로 다시 만들어집니다. 결과와 해석은 PDF 보고서에 있습니다 |
| `data/` (MNIST, CIFAR-10) | 코드가 자동으로 받습니다 |
| Middlebury 2014 Piano 영상 | 용량이 큽니다. 받는 방법은 7) 3D에 적었습니다 |
| `.venv/` (가상 환경) | `requirements.txt`로 다시 만들 수 있습니다 |

---

## 한눈에 보기

| 보고서 | 실행 | 입력 | 그래픽카드 | 걸린 시간 |
|---|---|---|---|---|
| 1) ~ 3) | `task1_point_operation.py`, `task2_filter_interp.py` | 저장소에 있음 | 필요 없음 | 재지 않음 (짧음) |
| 4) | `edge_eval.py` | 저장소에 있음 | 필요 없음 | 재지 않음 (짧음) |
| 5) | `slic_superpixel.py` | 저장소에 있음 | 필요 없음 | 재지 않음 (짧음) |
| 6) | `sift_match.py` | 저장소에 있음 | 필요 없음 | 재지 않음 (짧음) |
| 7) | `stereo_depth.py` + 설정 파일 | 직접 찍은 사진은 있음, 공개 데이터는 받기 | 필요 없음 | 재지 않음 (짧음) |
| 8) | `mnist_experiments.py` | 자동으로 받음 | 사용 | 약 11분 |
| 9) | `cnn_mnist.py` | 자동으로 받음 | 사용 | 약 5분 |
| 10) | `run_all.sh` → `attn.py` → `plots.py` | 자동으로 받음 | 사용 | 약 96분 |
