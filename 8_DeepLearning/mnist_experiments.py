"""MNIST MLP 과제 (강의 노트 기말 2번, PDF p.73-74) - 기본 과제 + 비교 실험 A~E.

실행: .venv/bin/python mnist_experiments.py
결과: results/ 아래 PNG, metrics.json, tables.md
"""
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # 결정적 cuBLAS (use_deterministic_algorithms 요구)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision import datasets

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results")
SEED = 0
BATCH = 128
EPOCHS = 50
BASE_LR = 0.1
HIDDEN = 256
DEV = "cuda" if torch.cuda.is_available() else "cpu"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # dataviz 기본 범주형 팔레트 1~4번
STYLES = ["-", "--", "-.", ":"]  # 색만으로 구분하지 않도록 선 모양도 다르게

torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)


# ---------------- 데이터 ----------------
def load():
    tr = datasets.MNIST(os.path.join(ROOT, "data"), train=True, download=True)
    te = datasets.MNIST(os.path.join(ROOT, "data"), train=False, download=True)
    tr_idx, va_idx = random_split(range(60000), [54000, 6000], generator=torch.Generator().manual_seed(SEED))
    tr_idx, va_idx = torch.tensor(list(tr_idx)), torch.tensor(list(va_idx))
    X = tr.data.float().div(255)
    mean, std = X[tr_idx].mean().item(), X[tr_idx].std().item()  # 훈련 54,000개로만 정규화 통계 계산
    norm = lambda x: ((x - mean) / std).unsqueeze(1).to(DEV)  # (N,1,28,28)
    d = {
        "train": (norm(X[tr_idx]), tr.targets[tr_idx].to(DEV)),
        "val": (norm(X[va_idx]), tr.targets[va_idx].to(DEV)),
        "test": (norm(te.data.float().div(255)), te.targets.to(DEV)),
    }
    return d, va_idx, mean, std


# ---------------- 모델 ----------------
class MLP(nn.Module):
    def __init__(self, n_hidden=1, act="relu", width=HIDDEN):
        super().__init__()
        dims = [784] + [width] * n_hidden
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.out = nn.Linear(width, 10)
        self.act = torch.relu if act == "relu" else torch.sigmoid

    def forward(self, x):
        x = x.view(x.size(0), -1)
        for fc in self.hidden:
            x = self.act(fc(x))
        return self.out(x)  # 로짓 (softmax는 CrossEntropyLoss 안에서)


class CNN(nn.Module):  # 실험 E 전용
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------- 학습/평가 ----------------
@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    logits = torch.cat([model(X[i:i + 1000]) for i in range(0, len(X), 1000)])
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item(), logits


def train(name, data, model_fn, lr=BASE_LR, perm=None, epochs=EPOCHS):
    torch.manual_seed(SEED)  # 모든 설정이 같은 초기화·같은 미니배치 순서에서 출발
    model = model_fn().to(DEV)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    if perm is not None:  # 실험 E: 모든 영상에 같은 픽셀 순서 적용
        shuf = lambda X: X.view(len(X), -1)[:, perm].view_as(X)
        Xtr, Xva = shuf(Xtr), shuf(Xva)
    g = torch.Generator(device=DEV).manual_seed(SEED)
    log = {"name": name, "lr": lr, "params": n_params(model), "step_loss": [], "step_acc": [],
           "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best = (-1, None, None)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(Xtr), device=DEV, generator=g)
        for i in range(0, len(Xtr), BATCH):
            idx = order[i:i + BATCH]
            logits = model(Xtr[idx])
            loss = F.cross_entropy(logits, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            log["step_loss"].append(loss.item())
            log["step_acc"].append((logits.argmax(1) == ytr[idx]).float().mean().item())
        trl, tra, _ = evaluate(model, Xtr, ytr)  # epoch 끝 가중치로 훈련 집합 전체 재평가
        val, vaa, _ = evaluate(model, Xva, yva)
        for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc"], [trl, tra, val, vaa]):
            log[k].append(v)
        if vaa > best[0]:
            best = (vaa, ep + 1, {k: v.clone() for k, v in model.state_dict().items()})
    log["time_s"] = round(time.time() - t0, 1)
    log["best_val_acc"], log["best_val_acc_epoch"] = best[0], best[1]
    log["min_val_loss"] = min(log["val_loss"])
    log["min_val_loss_epoch"] = log["val_loss"].index(log["min_val_loss"]) + 1
    print(f"{name:14s} params={log['params']:>7,} final val_acc={log['val_acc'][-1]:.4f} "
          f"best={best[0]:.4f}@{best[1]} minVL@{log['min_val_loss_epoch']} ({log['time_s']}s)", flush=True)
    return log, model, best[2]


# ---------------- 그림 ----------------
def plot_compare(logs, title, path, keys=("val_loss", "val_acc"), ylims=(None, None)):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, yl in zip(axes, keys, ylims):
        for i, lg in enumerate(logs):
            ep = range(1, len(lg[key]) + 1)
            ax.plot(ep, lg[key], STYLES[i], color=COLORS[i], lw=2, label=lg["label"])
        ax.set(xlabel="epoch", ylabel=key, title=f"{title}: {key}")
        if yl:
            ax.set_ylim(*yl)
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def smooth(v, k=50):
    t = torch.tensor(v)
    return torch.nn.functional.avg_pool1d(t[None, None], k, 1).squeeze().tolist(), k


def plot_steps(log, path):
    steps_per_ep = len(log["step_loss"]) // len(log["val_loss"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, vkey in zip(axes, ["step_loss", "step_acc"], ["val_loss", "val_acc"]):
        raw = log[key]
        sm, k = smooth(raw)
        ax.plot(range(1, len(raw) + 1), raw, color=COLORS[0], alpha=.25, lw=.6, label="train minibatch (raw)")
        ax.plot(range(k, len(raw) + 1), sm, color=COLORS[0], lw=2, label=f"train minibatch ({k}-step mean)")
        ax.plot([steps_per_ep * (e + 1) for e in range(len(log[vkey]))], log[vkey], "o--", color=COLORS[1],
                ms=4, lw=1.5, label="validation (end of epoch)")
        ax.set(xlabel=f"step (1 epoch = {steps_per_ep} steps)", ylabel=key.replace("step_", ""),
               title=f"{log['label']}: {key.replace('step_', '')} per step")
        if key == "step_acc":
            ax.set_ylim(0.85, 1.001)
        else:
            ax.set_ylim(0, 0.6)
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_samples(X, y, probs, idxs, va_idx, mean, std, path, title, with_probs):
    n = len(idxs)
    rows = 2 if with_probs else 1
    fig, axes = plt.subplots(rows, n, figsize=(1.9 * n, 2.4 * rows), squeeze=False)
    for j, i in enumerate(idxs):
        p = probs[i]
        pred = p.argmax().item()
        ax = axes[0, j]
        ax.imshow((X[i, 0] * std + mean).cpu(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"val#{i} (train#{va_idx[i].item()})\nGT={y[i].item()} pred={pred}\np={p[pred]:.3f}",
                     fontsize=8, color="black" if pred == y[i].item() else "#c00000")
        ax.axis("off")
        if with_probs:
            ax = axes[1, j]
            ax.bar(range(10), p.cpu(), color=["#c00000" if c == pred else "#00b894" if c == y[i].item()
                                              else "#9c9c9c" for c in range(10)])
            ax.set_xticks(range(10))
            ax.tick_params(labelsize=7)
            ax.set_ylim(0, 1)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------- 실행 ----------------
def main():
    os.makedirs(OUT, exist_ok=True)
    t_all = time.time()
    data, va_idx, mean, std = load()
    print(f"device={DEV} torch={torch.__version__} mean={mean:.4f} std={std:.4f}")

    runs = {}  # key -> (log, model, best_state)
    def run(key, label, fn, **kw):
        log, model, st = train(key, data, fn, **kw)
        log["label"] = label
        runs[key] = (log, model, st)
        return log

    base = run("relu1_lr0.1", "1 hidden, ReLU, lr 0.1", lambda: MLP(1, "relu"))
    relu3 = run("relu3_lr0.1", "3 hidden, ReLU, lr 0.1", lambda: MLP(3, "relu"))
    sig1 = run("sig1_lr0.1", "1 hidden, Sigmoid, lr 0.1", lambda: MLP(1, "sigmoid"))
    sig3 = run("sig3_lr0.1", "3 hidden, Sigmoid, lr 0.1", lambda: MLP(3, "sigmoid"))
    lr01 = run("relu1_lr0.01", "1 hidden, ReLU, lr 0.01", lambda: MLP(1, "relu"), lr=0.01)
    lr001 = run("relu1_lr0.001", "1 hidden, ReLU, lr 0.001", lambda: MLP(1, "relu"), lr=0.001)

    # 실험 E (선택): 고정된 무작위 픽셀 순서
    perm = torch.randperm(784, generator=torch.Generator().manual_seed(SEED)).to(DEV)
    e_mlp = run("E_mlp_perm", "MLP, permuted pixels", lambda: MLP(1, "relu"), perm=perm)
    e_cnn = run("E_cnn_orig", "CNN, original", CNN)
    e_cnnp = run("E_cnn_perm", "CNN, permuted pixels", CNN, perm=perm)

    # ---- 비교 그림 ----
    lossy, accy = (0, 0.5), (0.9, 1.0)
    plot_compare([base, relu3], "A depth", f"{OUT}/A_depth.png", ylims=(lossy, accy))
    fig_b = [(f"{OUT}/B_activation_1hidden.png", [base, sig1]), (f"{OUT}/B_activation_3hidden.png", [relu3, sig3])]
    for path, ls in fig_b:
        plot_compare(ls, "B activation", path, keys=("train_loss", "val_acc"), ylims=((0, 2.4), (0.0, 1.0)))
    # B: 첫 epoch 안의 step별 손실 (학습 속도 비교)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, lg in enumerate([base, sig1, relu3, sig3]):
        sm, k = smooth(lg["step_loss"][:422 * 3], 20)
        ax.plot(range(k, k + len(sm)), sm, STYLES[i], color=COLORS[i], lw=2, label=lg["label"])
    ax.set(xlabel="step (first 3 epochs, 20-step mean)", ylabel="train minibatch loss",
           title="B activation: early training loss per step")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/B_activation_early_steps.png", dpi=120)
    plt.close(fig)
    plot_compare([base, lr01, lr001], "C learning rate", f"{OUT}/C_lr_epoch.png",
                 keys=("train_loss", "val_acc"), ylims=((0, 2.4), (0.0, 1.0)))
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, lg in enumerate([base, lr01, lr001]):
        ax.plot(range(1, 423), lg["step_loss"][:422], STYLES[i], color=COLORS[i], lw=1.2, label=lg["label"])
    ax.set(xlabel="step (first epoch, raw minibatch loss)", ylabel="train minibatch loss",
           title="C learning rate: first-epoch loss per step")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/C_lr_first_epoch_steps.png", dpi=120)
    plt.close(fig)
    # D: 기본 설정의 훈련 vs 검증
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, k in zip(axes, ["loss", "acc"]):
        ax.plot(range(1, EPOCHS + 1), base[f"train_{k}"], "-", color=COLORS[0], lw=2, label="train (54,000)")
        ax.plot(range(1, EPOCHS + 1), base[f"val_{k}"], "--", color=COLORS[1], lw=2, label="validation (6,000)")
        e = base["min_val_loss_epoch"] if k == "loss" else base["best_val_acc_epoch"]
        ax.axvline(e, color="#9c9c9c", ls=":", lw=1.5, label=f"{'min val loss' if k == 'loss' else 'max val acc'} @ epoch {e}")
        ax.set(xlabel="epoch", ylabel=k, title=f"D train vs val {k} ({base['label']})")
        ax.set_ylim(*((0, 0.3) if k == "loss" else (0.95, 1.001)))
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/D_train_vs_val.png", dpi=120)
    plt.close(fig)
    plot_compare([{**base, "label": "MLP, original"}, e_mlp, e_cnn, e_cnnp], "E permuted pixels", f"{OUT}/E_permuted.png", ylims=(lossy, accy))
    fig, axes = plt.subplots(1, 2, figsize=(4, 2.2))
    x0 = data["val"][0][:1]
    for ax, img, t in zip(axes, [x0, x0.view(1, -1)[:, perm].view_as(x0)], ["original", "permuted"]):
        ax.imshow(img[0, 0].cpu(), cmap="gray")
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{OUT}/E_permuted_example.png", dpi=120)
    plt.close(fig)

    # ---- 최종 모델 선택: 원본 MNIST MLP 중 최고 검증 정확도 (검증 집합만 사용) ----
    mlp_keys = ["relu1_lr0.1", "relu3_lr0.1", "sig1_lr0.1", "sig3_lr0.1", "relu1_lr0.01", "relu1_lr0.001"]
    sel = max(mlp_keys, key=lambda k: (runs[k][0]["best_val_acc"], -runs[k][0]["min_val_loss"]))
    slog, smodel, sstate = runs[sel]
    smodel.load_state_dict(sstate)  # 검증 정확도 최고 epoch의 가중치 (조기 종료, p.63)
    plot_steps(slog, f"{OUT}/basic_step_curves.png")
    Xva, yva = data["val"]
    _, va_acc, logits = evaluate(smodel, Xva, yva)
    probs = logits.softmax(1)
    pred = probs.argmax(1)
    plot_samples(Xva, yva, probs, list(range(10)), va_idx, mean, std, f"{OUT}/basic_val_predictions.png",
                 f"Validation predictions (first 10 val samples) - {slog['label']}, epoch {slog['best_val_acc_epoch']}",
                 with_probs=False)
    wrong = (pred != yva).nonzero().squeeze(1).tolist()
    plot_samples(Xva, yva, probs, wrong[:10], va_idx, mean, std, f"{OUT}/basic_val_misclassified.png",
                 f"Misclassified (first 10 in val order, {len(wrong)} total). bar: red=pred, green=GT",
                 with_probs=True)
    conf = torch.zeros(10, 10, dtype=torch.long)
    for t, p in zip(yva.tolist(), pred.tolist()):
        conf[t, p] += 1
    with open(f"{OUT}/val_misclassified.csv", "w") as f:
        f.write("val_idx,train_idx,gt,pred," + ",".join(f"p{c}" for c in range(10)) + "\n")
        for i in wrong:
            f.write(f"{i},{va_idx[i].item()},{yva[i].item()},{pred[i].item()}," +
                    ",".join(f"{v:.4f}" for v in probs[i].tolist()) + "\n")

    # ---- 테스트 집합: 여기서 한 번만 ----
    te_loss, te_acc, _ = evaluate(smodel, *data["test"])
    print(f"TEST (once) model={sel} epoch={slog['best_val_acc_epoch']}: acc={te_acc:.4f} loss={te_loss:.4f}")

    # ---- 표 ----
    def row(k):
        lg = runs[k][0]
        return (f"| {k} | {lg['label']} | {lg['params']:,} | {lg['train_loss'][-1]:.4f} | {lg['train_acc'][-1]:.4f} | "
                f"{lg['val_loss'][-1]:.4f} | {lg['val_acc'][-1]:.4f} | {lg['best_val_acc']:.4f} (ep {lg['best_val_acc_epoch']}) | "
                f"{lg['min_val_loss']:.4f} (ep {lg['min_val_loss_epoch']}) | {lg['time_s']} |")
    lines = ["| key | 설정 | 매개변수 수 | 최종 train loss | 최종 train acc | 최종 val loss | 최종 val acc | 최고 val acc (epoch) | 최소 val loss (epoch) | 학습 시간(s) |",
             "|---|---|---|---|---|---|---|---|---|---|"] + [row(k) for k in runs]
    milestones = [1, 2, 3, 5, 10, 20, 30, 50]
    lines += ["", "epoch별 검증 정확도 (val acc)", "",
              "| key | " + " | ".join(f"ep{e}" for e in milestones) + " |", "|---|" + "---|" * len(milestones)]
    lines += [f"| {k} | " + " | ".join(f"{runs[k][0]['val_acc'][e - 1]:.4f}" for e in milestones) + " |" for k in runs]
    lines += ["", "epoch별 훈련 손실 (train loss, 훈련 집합 전체 재평가)", "",
              "| key | " + " | ".join(f"ep{e}" for e in milestones) + " |", "|---|" + "---|" * len(milestones)]
    lines += [f"| {k} | " + " | ".join(f"{runs[k][0]['train_loss'][e - 1]:.4f}" for e in milestones) + " |" for k in runs]
    lines += ["", f"선택 모델: {sel}, epoch {slog['best_val_acc_epoch']} (검증 acc {va_acc:.4f}, 오분류 {len(wrong)}/6000)",
              f"테스트 (1회): acc {te_acc:.4f}, loss {te_loss:.4f}", "",
              "검증 집합 혼동 행렬 (행=정답, 열=예측)", "",
              "| GT\\pred | " + " | ".join(map(str, range(10))) + " |", "|---|" + "---|" * 10]
    lines += [f"| {t} | " + " | ".join(str(v) for v in conf[t].tolist()) + " |" for t in range(10)]
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    summary = {"selected": sel, "selected_epoch": slog["best_val_acc_epoch"], "selected_val_acc": va_acc,
               "test_acc": te_acc, "test_loss": te_loss, "norm_mean": mean, "norm_std": std,
               "torch": torch.__version__, "device": torch.cuda.get_device_name() if DEV == "cuda" else "cpu",
               "total_time_s": round(time.time() - t_all, 1), "runs": {k: v[0] for k, v in runs.items()}}
    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump(summary, f)
    print(f"total {summary['total_time_s']}s")


if __name__ == "__main__":
    main()
