"""AIE3008 CNN 과제 (강의 노트 기말 3) p.82): MNIST에서 MLP / 작은 CNN / LeNet-5 / VGG 스타일(+BN, +Dropout) 비교.
실행: .venv/bin/python cnn_mnist.py  → results/ 아래에 수치(json, csv)와 그림(png)을 다시 만든다.
"""
import csv, json, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# ---- 공통 학습 조건 (모든 모델 동일) ----
SEED = 0
EPOCHS = 15
BATCH = 128          # DL 강의 실습 코드의 batch_size (DL p.35)
LR = 1e-3            # Adam (DL 강의 실습 코드의 optimizer, DL p.72)
N_VAL = 6000
MEAN, STD = 0.1307, 0.3081   # MNIST 훈련 집합 평균·표준편차
SHIFTS = [0, 1, 2, 3, 4, 5, 6]
DIRS = {"right": (0, 1), "left": (0, -1), "down": (1, 0), "up": (-1, 0)}

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ---- 모델 ----
class MLP(nn.Module):  # DL 강의 p.35: 784-256-10, 203,530개
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(784, 256), nn.Linear(256, 10)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


class SmallCNN(nn.Module):  # CNN 강의 p.80 그대로, 50,186개
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(64 * 7 * 7, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return self.fc(x.flatten(1))


class LeNet5(nn.Module):  # CNN 강의 p.23~24 구조, 61,706개. 28×28 입력에 padding=2로 C1 출력을 28×28로 맞춤
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, 5, padding=2)   # 28×28×6
        self.c3 = nn.Conv2d(6, 16, 5)             # 10×10×16 (원 논문의 부분 연결 대신 전체 연결)
        self.c5 = nn.Conv2d(16, 120, 5)           # 1×1×120
        self.f6 = nn.Linear(120, 84)
        self.out = nn.Linear(84, 10)              # 원 논문의 RBF 출력 대신 선형 + softmax(CE)
        self.pool = nn.AvgPool2d(2)               # 원 논문의 subsampling(학습 계수 없는 평균 풀링으로 단순화)

    def forward(self, x):
        x = self.pool(torch.tanh(self.c1(x)))
        x = self.pool(torch.tanh(self.c3(x)))
        x = torch.tanh(self.c5(x)).flatten(1)
        return self.out(torch.tanh(self.f6(x)))


class VGG(nn.Module):  # 3×3 conv 2개 + 2×2 max pool 블록 3개 (32-64-128), FC 128 → 10
    def __init__(self, bn=False, dropout=False):
        super().__init__()
        layers, c_in = [], 1
        for c in (32, 64, 128):
            for _ in range(2):
                layers += [nn.Conv2d(c_in, c, 3, padding=1)] + ([nn.BatchNorm2d(c)] if bn else []) + [nn.ReLU()]
                c_in = c
            layers.append(nn.MaxPool2d(2))     # 28 → 14 → 7 → 3
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 128), nn.ReLU(),
            *([nn.Dropout(0.5)] if dropout else []), nn.Linear(128, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


MODELS = {
    "MLP": MLP,
    "SmallCNN": SmallCNN,
    "LeNet5": LeNet5,
    "VGG": lambda: VGG(),
    "VGG_BN": lambda: VGG(bn=True),
    "VGG_Dropout": lambda: VGG(dropout=True),
    "VGG_BN_Dropout": lambda: VGG(bn=True, dropout=True),
}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---- 데이터: 전체를 GPU 텐서로 올려 두고 인덱스로 미니배치를 뽑는다 ----
def load(train):
    ds = datasets.MNIST(ROOT / "data", train=train, download=True)
    return ds.data.float().div(255).unsqueeze(1), ds.targets  # (N,1,28,28) [0,1]


def norm(x):
    return (x - MEAN) / STD


@torch.no_grad()
def predict(model, x, bs=1000):
    model.eval()
    return torch.cat([model(norm(x[i:i + bs])) for i in range(0, len(x), bs)])


def loss_acc(model, x, y):
    logits = predict(model, x)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def train(model, xtr, ytr, xva, yva, gen):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xtr), generator=gen).to(dev)
        tot_loss = tot_correct = 0.0
        for i in range(0, len(xtr), BATCH):
            idx = perm[i:i + BATCH]
            out = model(norm(xtr[idx]))
            loss = F.cross_entropy(out, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_correct += (out.argmax(1) == ytr[idx]).sum().item()
        # 훈련 손실·정확도: 해당 epoch 동안 미니배치(train 모드) 평균
        hist["train_loss"].append(tot_loss / len(xtr))
        hist["train_acc"].append(tot_correct / len(xtr))
        vl, va = loss_acc(model, xva, yva)
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        print(f"  ep{ep + 1:2d} train {hist['train_loss'][-1]:.4f}/{hist['train_acc'][-1]:.4f}  val {vl:.4f}/{va:.4f}")
    return hist


def shift(x, d, dy, dx):
    """d 픽셀만큼 (dy,dx) 방향으로 이동, 빈 자리는 0(배경)으로 채움. x는 정규화 전 [0,1]."""
    out = torch.zeros_like(x)
    sy, sx = dy * d, dx * d
    H, W = x.shape[-2:]
    out[..., max(sy, 0):H + min(sy, 0), max(sx, 0):W + min(sx, 0)] = \
        x[..., max(-sy, 0):H + min(-sy, 0), max(-sx, 0):W + min(-sx, 0)]
    return out


def first_conv(m):
    return next((l for l in m.modules() if isinstance(l, nn.Conv2d)), None)


def main():
    t0 = time.time()
    xall, yall = load(True)
    xte, yte = load(False)
    split = torch.randperm(len(xall), generator=torch.Generator().manual_seed(SEED))
    va_idx, tr_idx = split[:N_VAL], split[N_VAL:]
    xtr, ytr = xall[tr_idx].to(dev), yall[tr_idx].to(dev)
    xva, yva = xall[va_idx].to(dev), yall[va_idx].to(dev)
    xte, yte = xte.to(dev), yte.to(dev)
    print(f"train {len(xtr)}, val {len(xva)}, test {len(xte)}, device {dev}")

    # self-check: 슬라이드 매개변수 수와 일치, 이동 함수 동작
    assert n_params(MLP()) == 203_530 and n_params(SmallCNN()) == 50_186 and n_params(LeNet5()) == 61_706
    t = torch.arange(9.).view(1, 1, 3, 3)
    assert shift(t, 1, 0, 1).tolist() == [[[[0, 0, 1], [0, 3, 4], [0, 6, 7]]]]
    assert shift(t, 1, -1, 0).tolist() == [[[[3, 4, 5], [6, 7, 8], [0, 0, 0]]]]

    models, summary, hists = {}, [], {}
    for name, ctor in MODELS.items():
        torch.manual_seed(SEED)  # 모든 모델 같은 seed로 초기화·미니배치 순서
        m = ctor().to(dev)
        print(f"[{name}] params {n_params(m):,}")
        ts = time.time()
        hists[name] = train(m, xtr, ytr, xva, yva, torch.Generator().manual_seed(SEED))
        sec = time.time() - ts
        models[name] = m
        summary.append({"model": name, "params": n_params(m), "train_sec": round(sec, 1),
                        "final_train_acc": hists[name]["train_acc"][-1],
                        "final_val_acc": hists[name]["val_acc"][-1],
                        "best_val_acc": max(hists[name]["val_acc"]),
                        "best_val_epoch": int(np.argmax(hists[name]["val_acc"])) + 1})

    # ---- 최종 평가 (테스트 집합): 마지막 epoch 모델 그대로 ----
    probs = {}
    for row in summary:
        m = models[row["model"]]
        logits = predict(m, xte)
        probs[row["model"]] = logits.softmax(1)
        row["test_loss"] = F.cross_entropy(logits, yte).item()
        row["test_acc"] = (logits.argmax(1) == yte).float().mean().item()
        row["test_errors"] = int((logits.argmax(1) != yte).sum())

    # ---- 이동 실험 (테스트 집합) ----
    shift_res = {name: {dname: [] for dname in DIRS} for name in models}
    for name, m in models.items():
        for dname, (dy, dx) in DIRS.items():
            for d in SHIFTS:
                shift_res[name][dname].append(loss_acc(m, shift(xte, d, dy, dx), yte)[1])
    total = time.time() - t0

    # ---- 저장: 수치 ----
    json.dump({"config": {"seed": SEED, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "optimizer": "Adam",
                          "n_val": N_VAL, "mean": MEAN, "std": STD, "device": str(dev),
                          "torch": torch.__version__, "total_sec": round(total, 1)},
               "summary": summary, "history": hists, "shift": shift_res},
              open(OUT / "metrics.json", "w"), indent=1)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(OUT / "shift.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "direction"] + [f"{d}px" for d in SHIFTS])
        for name in models:
            for dname in DIRS:
                w.writerow([name, dname] + [f"{a:.4f}" for a in shift_res[name][dname]])
            w.writerow([name, "mean4"] + [f"{np.mean([shift_res[name][k][i] for k in DIRS]):.4f}"
                                          for i in range(len(SHIFTS))])

    # ---- 그림: 학습 곡선 ----
    ep = np.arange(1, EPOCHS + 1)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for name, h in hists.items():
        for j, k in enumerate(("loss", "acc")):
            line, = ax[0, j].plot(ep, h[f"train_{k}"], label=name)
            ax[1, j].plot(ep, h[f"val_{k}"], label=name, color=line.get_color())
    for i, s in enumerate(("train", "val")):
        for j, k in enumerate(("loss", "accuracy")):
            ax[i, j].set(title=f"{s} {k}", xlabel="epoch")
            ax[i, j].grid(alpha=.3)
    ax[0, 1].set_ylim(0.95, 1.0)
    ax[1, 1].set_ylim(0.95, 1.0)
    ax[0, 0].set_yscale("log")
    ax[1, 0].set_yscale("log")
    ax[0, 0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=120)
    plt.close(fig)

    # 모델별 train vs val 곡선 (과적합 확인용)
    fig, ax = plt.subplots(2, len(hists), figsize=(3.2 * len(hists), 6), sharey="row")
    for j, (name, h) in enumerate(hists.items()):
        for k, (key, i) in enumerate((("loss", 0), ("acc", 1))):
            ax[i, j].plot(ep, h[f"train_{key}"], label="train")
            ax[i, j].plot(ep, h[f"val_{key}"], label="val")
            ax[i, j].grid(alpha=.3)
        ax[0, j].set(title=name, yscale="log")
        ax[1, j].set(xlabel="epoch", ylim=(0.97, 1.0))
    ax[0, 0].set_ylabel("loss")
    ax[1, 0].set_ylabel("accuracy")
    ax[0, 0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "curves_per_model.png", dpi=110)
    plt.close(fig)

    # ---- 그림: 매개변수 수 vs 테스트 정확도 ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in summary:
        ax.scatter(r["params"], r["test_acc"] * 100)
        ax.annotate(f"{r['model']}\n{r['params']:,}", (r["params"], r["test_acc"] * 100), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set(xscale="log", xlabel="parameters (log)", ylabel="test accuracy (%)")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "params_vs_test_acc.png", dpi=120)
    plt.close(fig)

    # ---- 그림: 이동 실험 ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for name in models:
        mean4 = [np.mean([shift_res[name][k][i] for k in DIRS]) * 100 for i in range(len(SHIFTS))]
        ax[0].plot(SHIFTS, mean4, "o-", label=name, lw=3 if name in ("MLP", "SmallCNN") else 1.2)
    ax[0].set(title="test accuracy vs shift (mean of 4 directions)", xlabel="shift (px)", ylabel="accuracy (%)")
    for name, ls in (("MLP", "--"), ("SmallCNN", "-")):
        for dname, col in zip(DIRS, ("tab:blue", "tab:orange", "tab:green", "tab:red")):
            ax[1].plot(SHIFTS, np.array(shift_res[name][dname]) * 100, ls, color=col, marker="o", ms=3,
                       label=f"{name} {dname}")
    ax[1].set(title="MLP (dashed) vs SmallCNN (solid), per direction", xlabel="shift (px)", ylabel="accuracy (%)")
    for a in ax:
        a.grid(alpha=.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "shift.png", dpi=120)
    plt.close(fig)

    # 이동된 입력 예시
    fig, ax = plt.subplots(len(DIRS), len(SHIFTS), figsize=(1.4 * len(SHIFTS), 1.5 * len(DIRS)))
    for i, (dname, (dy, dx)) in enumerate(DIRS.items()):
        for j, d in enumerate(SHIFTS):
            ax[i, j].imshow(shift(xte[:1], d, dy, dx)[0, 0].cpu(), cmap="gray")
            ax[i, j].set_title(f"{dname} {d}px", fontsize=7)
            ax[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "shift_examples.png", dpi=110)
    plt.close(fig)

    # ---- 그림: 첫 합성곱층 필터와 특징 맵 (CNN 모델 전부) ----
    fm_idx = [int((yte == c).nonzero()[0]) for c in (0, 3, 7)]  # 테스트 집합에서 0, 3, 7의 첫 영상
    for name, m in models.items():
        conv = first_conv(m)
        if conv is None:
            continue
        w = conv.weight.detach().cpu()[:, 0]  # (C,h,h)
        C = len(w)
        cols = 8 if C > 8 else C
        rows = (C + cols - 1) // cols
        fig, ax = plt.subplots(rows, cols, figsize=(1.3 * cols, 1.4 * rows), squeeze=False)
        for c in range(rows * cols):
            a = ax[c // cols, c % cols]
            a.axis("off")
            if c < C:
                v = w[c].abs().max()
                a.imshow(w[c], cmap="bwr", vmin=-v, vmax=v)  # 필터마다 0이 흰색이 되도록 대칭 범위
                a.set_title(f"#{c}", fontsize=7)
        fig.suptitle(f"{name} first conv filters {tuple(conv.weight.shape)} (red +, blue -)", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / f"filters_{name}.png", dpi=120)
        plt.close(fig)

        # 첫 합성곱층 출력에 활성 함수(ReLU 또는 LeNet5는 tanh)를 적용한 특징 맵
        # VGG 계열은 실제 순서대로 conv(→BN)→ReLU까지 통과시킨다
        with torch.no_grad():
            m.eval()
            xin = norm(xte[fm_idx])
            if hasattr(m, "features"):
                k = next(i for i, l in enumerate(m.features) if isinstance(l, nn.ReLU))
                fmap = m.features[:k + 1](xin).cpu()
            else:
                fmap = (torch.tanh if name == "LeNet5" else F.relu)(conv(xin)).cpu()
        show = min(C, 16)
        fig, ax = plt.subplots(len(fm_idx), show + 1, figsize=(1.1 * (show + 1), 1.3 * len(fm_idx)))
        for r, idx in enumerate(fm_idx):
            ax[r, 0].imshow(xte[idx, 0].cpu(), cmap="gray")
            ax[r, 0].set_title(f"test #{idx}", fontsize=7)
            for c in range(show):
                ax[r, c + 1].imshow(fmap[r, c], cmap="viridis")
                ax[r, c + 1].set_title(f"#{c}", fontsize=7)
            for a in ax[r]:
                a.axis("off")
        fig.suptitle(f"{name} first conv feature maps (after activation, first {show} channels)", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / f"featuremaps_{name}.png", dpi=110)
        plt.close(fig)

    # ---- 오분류 영상: 모델별 csv 전부 + 그림(앞 16개) ----
    with open(OUT / "misclassified.csv", "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["model", "test_idx", "true", "pred"] + [f"p{k}" for k in range(10)])
        for name, p in probs.items():
            pred = p.argmax(1)
            wrong = (pred != yte).nonzero().flatten().tolist()
            for i in wrong:
                wcsv.writerow([name, i, int(yte[i]), int(pred[i])] + [f"{v:.4f}" for v in p[i].tolist()])
            show = wrong[:16]
            fig, ax = plt.subplots(4, 8, figsize=(16, 8.5))
            for k in range(16):
                ai, ab = ax[k // 4, (k % 4) * 2], ax[k // 4, (k % 4) * 2 + 1]
                ai.axis("off")
                ab.axis("off")
                if k >= len(show):
                    continue
                i = show[k]
                ai.imshow(xte[i, 0].cpu(), cmap="gray")
                ai.set_title(f"#{i} true {int(yte[i])} / pred {int(pred[i])}", fontsize=8)
                ab.axis("on")
                colors = ["tab:gray"] * 10
                colors[int(yte[i])] = "tab:green"
                colors[int(pred[i])] = "tab:red"
                ab.bar(range(10), p[i].cpu(), color=colors)
                ab.set(ylim=(0, 1), xticks=range(10))
                ab.tick_params(labelsize=6)
            fig.suptitle(f"{name}: misclassified test images (first 16 of {len(wrong)}), "
                         "bar = softmax prob, green = true, red = pred", fontsize=10)
            fig.tight_layout()
            fig.savefig(OUT / f"misclassified_{name}.png", dpi=100)
            plt.close(fig)

    print(f"\n{'model':16s} {'params':>9s} {'val_acc':>8s} {'test_acc':>8s} {'sec':>6s}")
    for r in summary:
        print(f"{r['model']:16s} {r['params']:9,d} {r['final_val_acc']:8.4f} {r['test_acc']:8.4f} {r['train_sec']:6.1f}")
    print(f"total {total:.1f}s")


if __name__ == "__main__":
    main()
