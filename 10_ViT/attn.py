"""학습된 ViT의 마지막 층 [CLS] 어텐션 맵(헤드 평균) vs Attention Rollout(강의 노트 p.40).

  python attn.py              # 기본: 패치 4, 데이터 10%/100%, scratch/pretrained
결과: results/figures/attn_f{비율}_p{패치}.png, attn_distance_p{패치}.png, results/attn_stats.json
여기서 '어텐션 맵'은 마지막 층에서 [CLS] 토큰이 각 패치에 준 어텐션(헤드 평균)이다.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import plots  # noqa: F401  (한글 글꼴·스타일 설정 재사용; 그래프도 다시 그려짐)
import matplotlib.pyplot as plt
from train import ROOT, build, load_cifar, norm

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def load_vit(init, frac, p, dev):
    m = build("vit", "scratch", p)  # 구조만 만들고 학습된 가중치를 올림
    m.load_state_dict(torch.load(ROOT / "results" / "ckpt" / f"vit_{init}_f{frac}_p{p}.pt", map_location="cpu"))
    m = m.to(dev).eval()
    attns = []
    for blk in m.blocks:
        blk.attn.fused_attn = False  # softmax 확률을 꺼내려고 fused(SDPA) 경로를 끔
        blk.attn.attn_drop.register_forward_hook(lambda mod, inp, out: attns.append(out.float()))
    return m, attns


@torch.no_grad()
def get_maps(m, attns, x):
    """반환: 예측, 층별 어텐션 [L,B,H,N,N], 마지막 층 [CLS] 맵 [B,N-1], rollout [CLS] 맵 [B,N-1]"""
    attns.clear()
    pred = m(norm(x)).argmax(1)
    A = torch.stack(attns)  # L,B,H,N,N
    last = A[-1].mean(1)[:, 0, 1:]  # 마지막 층, 헤드 평균, [CLS] 행의 패치 열
    N = A.shape[-1]
    R = torch.eye(N, device=x.device).expand(x.shape[0], N, N)
    for Al in A.mean(2):  # 층 순서대로: R = Â_L ... Â_1,  Â = (A + I) / 2
        R = ((Al + torch.eye(N, device=x.device)) / 2) @ R
    return pred, A, last, R[:, 0, 1:]


def mean_attn_distance(A, p):
    """층·헤드별 평균 주목 거리(픽셀). 패치 토큰끼리만, 행을 다시 정규화. A: L,B,H,N,N"""
    g = 32 // p
    yy, xx = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    c = torch.tensor(np.stack([yy.ravel(), xx.ravel()], 1) * p + p / 2, dtype=torch.float32, device=A.device)
    D = torch.cdist(c, c)  # (N-1)x(N-1)
    P = A[..., 1:, 1:]
    P = P / P.sum(-1, keepdim=True)
    return (P * D).sum(-1).mean(-1).mean(1).cpu().numpy()  # L,H


def corr(a, b):
    a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))


def entropy_norm(m):  # 0 = 한 패치에 몰림, 1 = 균일
    q = m / m.sum(1, keepdim=True)
    return -(q * q.clamp_min(1e-12).log()).sum(1) / np.log(m.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--fracs", default="10,100")
    a = ap.parse_args()
    dev, p, g = "cuda", a.patch, 32 // a.patch
    _, _, xte, yte = load_cifar(dev)
    show = torch.tensor([int((yte == c).nonzero()[0]) for c in range(10)], device=dev)  # 클래스별 첫 테스트 영상(결과 보고 고르지 않음)
    stats = {}
    stats_path = ROOT / "results" / "attn_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
    fig_d, ax_d = plt.subplots(1, len(a.fracs.split(",")), figsize=(5.5 * len(a.fracs.split(",")), 4), sharey=True, squeeze=False)
    for fi, frac in enumerate(int(f) for f in a.fracs.split(",")):
        cols = []
        for init, color in [("scratch", "#257de0"), ("pretrained", "#f47230")]:
            m, attns = load_vit(init, frac, p, dev)
            pred, _, last, roll = get_maps(m, attns, xte[show])
            cols.append((init, pred, last, roll))
            # 정량 요약: 테스트 앞 1000장
            dist, cs, el, er = [], [], [], []
            for k in range(0, 1000, 250):
                _, A, l, r = get_maps(m, attns, xte[k:k + 250])
                dist.append(mean_attn_distance(A, p)); cs.append(corr(l, r)); el.append(entropy_norm(l)); er.append(entropy_norm(r))
            dist = np.mean(dist, 0)
            stats[f"vit_{init}_f{frac}_p{p}"] = dict(
                n_images=1000, corr_last_vs_rollout=float(torch.cat(cs).mean()),
                entropy_last=float(torch.cat(el).mean()), entropy_rollout=float(torch.cat(er).mean()),
                mean_attn_distance_px_per_layer=dist.mean(1).round(2).tolist())
            L = dist.shape[0]
            for h in range(dist.shape[1]):
                ax_d[0, fi].scatter(np.arange(1, L + 1) + (0.15 if init == "pretrained" else -0.15), dist[:, h], color=color, s=22,
                                    marker="o" if init == "scratch" else "s", label=init if h == 0 else None)
        ax_d[0, fi].set(title=f"데이터 {frac}% · 패치 {p}: 헤드별 평균 주목 거리", xlabel="층", xticks=range(1, 13))
        ax_d[0, fi].legend(fontsize=8)

        # 그림: 입력 | (scratch) 마지막 층, rollout | (pretrained) 마지막 층, rollout
        fig, axes = plt.subplots(len(show), 5, figsize=(10, 2.1 * len(show)))
        img = xte[show].permute(0, 2, 3, 1).cpu().numpy()
        heads = ["입력", "scratch\n마지막 층 [CLS]", "scratch\nRollout", "pretrained\n마지막 층 [CLS]", "pretrained\nRollout"]
        for i in range(len(show)):
            axes[i, 0].imshow(img[i]); axes[i, 0].set_ylabel(CLASSES[int(yte[show[i]])], fontsize=9)
            for j, (init, pred, last, roll) in enumerate(cols):
                for k, mp in enumerate([last, roll]):
                    hm = F.interpolate(mp[i].view(1, 1, g, g), size=32, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                    ax = axes[i, 1 + 2 * j + k]
                    ax.imshow(img[i]); ax.imshow(hm / hm.max(), cmap="jet", alpha=0.5, vmin=0, vmax=1)
                    if k == 0:
                        ok = int(pred[i]) == int(yte[show[i]])
                        ax.set_xlabel(f"예측: {CLASSES[int(pred[i])]} {'O' if ok else 'X'}", fontsize=8)
        for i, ax in enumerate(axes.flat):
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if i < 5: ax.set_title(heads[i], fontsize=9)
        fig.suptitle(f"ViT-Tiny/{p}, 데이터 {frac}% — 마지막 층 [CLS] 어텐션(헤드 평균) vs Attention Rollout (각 맵 최대값으로 정규화)", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(ROOT / "results" / "figures" / f"attn_f{frac}_p{p}.png", dpi=120); plt.close(fig)
    ax_d[0, 0].set_ylabel("평균 주목 거리 (픽셀, 32×32 영상)")
    fig_d.tight_layout(); fig_d.savefig(ROOT / "results" / "figures" / f"attn_distance_p{p}.png", dpi=150); plt.close(fig_d)
    stats_path.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
