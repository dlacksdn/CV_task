"""CIFAR-10: ResNet-18 vs ViT-Tiny, 데이터 비율 x 학습 방식(처음부터/사전학습) x 패치 크기.

한 번 실행 = 설정 하나. 결과는 results/runs/<이름>.json, ViT 가중치는 results/ckpt/<이름>.pt.
이미 결과 json이 있으면 건너뛴다(중간에 끊겨도 끝난 설정은 다시 돌리지 않음).

  python train.py --model vit --init scratch --frac 0.1 --patch 4
  python train.py ... --time_steps 100     # 시간 측정만(결과 저장 안 함)
"""
import argparse, json, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))  # 사전학습 가중치 캐시를 이 폴더 안에
os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import torchvision

SEED = 0
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet 통계: 두 모델, 두 방식 모두 동일
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
TAGS = {"resnet18": "resnet18.a1_in1k", "vit": "deit_tiny_patch16_224.fb_in1k"}  # 둘 다 ImageNet-1k만으로 사전학습


def load_cifar(dev):
    """CIFAR-10 전체를 uint8 텐서로 GPU에 올린다(150MB). 증강도 GPU에서."""
    out = []
    for train in (True, False):
        ds = torchvision.datasets.CIFAR10(ROOT / "data", train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # N,3,32,32 uint8
        out += [x.to(dev), torch.tensor(ds.targets, device=dev)]
    return out


def subset_indices(labels, frac):
    """클래스별 같은 비율로 뽑는다(층화). seed 고정, 10% ⊂ 50% ⊂ 100% (클래스마다 같은 순열의 앞부분)."""
    labels = np.asarray(labels)
    rng = np.random.RandomState(SEED)
    idx = []
    for c in range(10):
        ic = np.where(labels == c)[0]
        perm = rng.permutation(ic)
        idx.append(perm[: int(round(len(ic) * frac))])
    return np.sort(np.concatenate(idx))


def augment(x):
    """RandomCrop(32, padding=4) + 좌우 뒤집기. 두 모델 공통. x: uint8 N,3,32,32 (GPU)."""
    n = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))  # 0으로 채움
    i = torch.randint(0, 9, (n,), device=x.device)
    j = torch.randint(0, 9, (n,), device=x.device)
    ar = torch.arange(32, device=x.device)
    rows = (i[:, None] + ar)[:, None, :, None]  # n,1,32,1
    cols = (j[:, None] + ar)[:, None, None, :]  # n,1,1,32
    out = xp[torch.arange(n, device=x.device)[:, None, None, None], torch.arange(3, device=x.device)[None, :, None, None], rows, cols]
    flip = torch.rand(n, device=x.device) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def norm(x):
    return (x.float() / 255 - MEAN.to(x.device)) / STD.to(x.device)


def build(model, init, patch):
    pre = init == "pretrained"
    if model == "resnet18":
        m = timm.create_model(TAGS[model], pretrained=pre, num_classes=10)
        # 32x32 입력용: 줄기의 다운샘플(stride 2 conv + maxpool, 총 4배)을 없앰. 가중치 모양은 그대로라 사전학습 가중치도 그대로 로드됨.
        m.conv1.stride = (1, 1)
        m.maxpool = nn.Identity()
    else:
        # 32x32 입력, 패치 p. 사전학습(224, 패치 16) 가중치는 timm이 패치 임베딩 커널을 16->p로 리샘플, 위치 임베딩을 14x14->(32/p)^2로 보간
        m = timm.create_model(TAGS[model], pretrained=pre, num_classes=10, img_size=32, patch_size=patch)
    return m


def evaluate(m, x, y, bs=1000):
    m.eval()
    correct, loss = 0, 0.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(0, len(x), bs):
            out = m(norm(x[k:k + bs])).float()
            loss += F.cross_entropy(out, y[k:k + bs], reduction="sum").item()
            correct += (out.argmax(1) == y[k:k + bs]).sum().item()
    return loss / len(x), correct / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["resnet18", "vit"], required=True)
    ap.add_argument("--init", choices=["scratch", "pretrained"], required=True)
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--time_steps", type=int, default=0, help=">0이면 그 스텝 수만 재고 끝냄")
    a = ap.parse_args()

    name = f"{a.model}_{a.init}_f{round(a.frac * 100)}" + (f"_p{a.patch}" if a.model == "vit" else "")
    out_json = ROOT / "results" / "runs" / f"{name}.json"
    if out_json.exists() and not a.time_steps:
        print("skip (already done):", name)
        return
    dev = "cuda"
    torch.manual_seed(SEED); np.random.seed(SEED)
    xtr, ytr, xte, yte = load_cifar(dev)
    idx = torch.from_numpy(subset_indices(ytr.cpu().numpy(), a.frac)).to(dev)
    xtr, ytr = xtr[idx], ytr[idx]

    m = build(a.model, a.init, a.patch).to(dev).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in m.parameters())
    lr = 1e-3 if a.init == "scratch" else 2e-4
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
    steps_per_epoch = (len(xtr) + a.bs - 1) // a.bs
    total = steps_per_epoch * a.epochs
    warm = steps_per_epoch * min(2, a.epochs)  # 2 epoch 선형 warmup 후 cosine으로 0까지
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))

    def train_step(xb, yb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(norm(augment(xb)))
            loss = F.cross_entropy(out.float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        return loss, out

    if a.time_steps:  # 시간 측정: 10 스텝 버리고 time_steps 스텝 학습 + 평가 1회
        m.train()
        for s in range(10 + a.time_steps):
            if s == 10:
                torch.cuda.synchronize(); t0 = time.time()
            b = torch.randint(0, len(xtr), (a.bs,), device=dev)
            train_step(xtr[b], ytr[b])
        torch.cuda.synchronize(); t_step = (time.time() - t0) / a.time_steps
        t0 = time.time(); evaluate(m, xte, yte); t_eval = time.time() - t0
        print(json.dumps({"name": name, "sec_per_step": t_step, "img_per_s": a.bs / t_step, "eval_sec": t_eval,
                          "params": n_params, "max_mem_GB": torch.cuda.max_memory_allocated() / 1e9}))
        return

    hist = {k: [] for k in ["train_loss", "train_acc", "test_loss", "test_acc", "epoch_sec"]}
    t_start = time.time()
    for ep in range(a.epochs):
        m.train(); t0 = time.time()
        perm = torch.randperm(len(xtr), device=dev)
        tl, tc = torch.zeros((), device=dev), torch.zeros((), device=dev)
        for k in range(0, len(xtr), a.bs):
            b = perm[k:k + a.bs]
            loss, out = train_step(xtr[b], ytr[b])
            tl += loss.detach() * len(b); tc += (out.argmax(1) == ytr[b]).sum()
        te_loss, te_acc = evaluate(m, xte, yte)
        hist["train_loss"].append(tl.item() / len(xtr)); hist["train_acc"].append(tc.item() / len(xtr))
        hist["test_loss"].append(te_loss); hist["test_acc"].append(te_acc); hist["epoch_sec"].append(time.time() - t0)
        print(f"{name} ep{ep + 1}/{a.epochs} train_loss {hist['train_loss'][-1]:.3f} acc {hist['train_acc'][-1]:.3f} "
              f"| test {te_loss:.3f} {te_acc:.4f} | {hist['epoch_sec'][-1]:.1f}s", flush=True)

    res = dict(name=name, model=a.model, init=a.init, frac=a.frac, patch=a.patch if a.model == "vit" else None,
               timm_tag=TAGS[a.model], pretrained=a.init == "pretrained", n_train=len(xtr), epochs=a.epochs,
               bs=a.bs, lr=lr, weight_decay=0.05, params=n_params, train_sec=time.time() - t_start,
               final_test_acc=hist["test_acc"][-1], history=hist)
    if a.model == "vit":
        (ROOT / "results" / "ckpt").mkdir(parents=True, exist_ok=True)
        torch.save(m.state_dict(), ROOT / "results" / "ckpt" / f"{name}.pt")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))  # 마지막에 써야 "완료"로 간주됨
    print("done", name, "final test acc", res["final_test_acc"])


if __name__ == "__main__":
    main()
