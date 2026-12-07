"""results/runs/*.json -> 그래프와 수치 표(results/figures/, results/summary.md). python plots.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_KO = Path("/mnt/c/Windows/Fonts/malgun.ttf")  # WSL에 한글 글꼴이 없어 Windows의 맑은 고딕을 읽어 씀
if _KO.exists():
    font_manager.fontManager.addfont(str(_KO))

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "results" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
R = {r["name"]: r for r in (json.loads(p.read_text()) for p in sorted((ROOT / "results" / "runs").glob("*.json")))}
FRACS = [10, 50, 100]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INIT_STYLE = {"scratch": dict(ls="-", marker="o"), "pretrained": dict(ls="--", marker="s")}
INIT_KO = {"scratch": "scratch (처음부터)", "pretrained": "pretrained (IN-1k 미세 조정)"}
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})


def key(model, init, f, p=4):
    return f"{model}_{init}_f{f}" + (f"_p{p}" if model == "vit" else "")


def series(model, init, p=4):
    pts = [(f, R[key(model, init, f, p)]["final_test_acc"] * 100) for f in FRACS if key(model, init, f, p) in R]
    return [a for a, _ in pts], [b for _, b in pts]


# 1. 데이터 양 - 정확도 (두 모델 x 두 방식)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for model, c, lab in [("resnet18", BLUE, "ResNet-18"), ("vit", ORANGE, "ViT-Tiny/4")]:
    for init in INIT_STYLE:
        x, y = series(model, init)
        ax.plot(x, y, color=c, lw=2, ms=8, label=f"{lab} · {INIT_KO[init]}", **INIT_STYLE[init])
ax.set(xscale="log", xticks=FRACS, xticklabels=["10%\n(5k)", "50%\n(25k)", "100%\n(50k)"], xlabel="CIFAR-10 학습 데이터 비율 (장 수)",
       ylabel="최종 테스트 정확도 (%)", title="데이터 양 – 정확도 (20 epoch, 마지막 epoch 값)")
ax.legend(fontsize=8.5); fig.tight_layout(); fig.savefig(FIG / "data_vs_acc.png", dpi=150); plt.close(fig)

# 2. 패치 크기 2/4/8
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, init in zip(axes, INIT_STYLE):
    for p, c in [(2, BLUE), (4, ORANGE), (8, AQUA)]:
        x, y = series("vit", init, p)
        ax.plot(x, y, color=c, lw=2, ms=8, marker={2: "o", 4: "s", 8: "^"}[p], label=f"패치 {p}×{p} ({(32 // p) ** 2} 토큰)")
    x, y = series("resnet18", init)
    ax.plot(x, y, color="#999999", lw=1.5, ls=":", marker="D", ms=6, label="ResNet-18 (참고)")
    ax.set(xscale="log", xticks=FRACS, xticklabels=["10%", "50%", "100%"], xlabel="학습 데이터 비율", title=f"ViT-Tiny · {INIT_KO[init]}")
    ax.legend(fontsize=8.5)
axes[0].set_ylabel("최종 테스트 정확도 (%)")
fig.tight_layout(); fig.savefig(FIG / "patch_size.png", dpi=150); plt.close(fig)

# 3. 학습 곡선: 행 = 데이터 비율, 열 = 손실 / 정확도 (실선 train, 점선 test)
def curves(fname, runs):
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    for i, f in enumerate(FRACS):
        for name, c, ls, lab in runs(f):
            if name not in R: continue
            h = R[name]["history"]; ep = range(1, len(h["test_acc"]) + 1)
            axes[i, 0].plot(ep, h["train_loss"], color=c, ls=ls, lw=1.8, label=f"{lab} train")
            axes[i, 0].plot(ep, h["test_loss"], color=c, ls=ls, lw=1.8, alpha=0.45, label=f"{lab} test")
            axes[i, 1].plot(ep, [a * 100 for a in h["train_acc"]], color=c, ls=ls, lw=1.8, alpha=0.45)
            axes[i, 1].plot(ep, [a * 100 for a in h["test_acc"]], color=c, ls=ls, lw=1.8, label=lab)
        axes[i, 0].set(title=f"{f}% 손실 (진한 선 train, 옅은 선 test)", xlabel="epoch", ylabel="cross-entropy")
        axes[i, 1].set(title=f"{f}% 정확도 (진한 선 test, 옅은 선 train)", xlabel="epoch", ylabel="%")
    axes[0, 1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / fname, dpi=130); plt.close(fig)


curves("curves_main.png", lambda f: [(key(m, i, f), c, INIT_STYLE[i]["ls"], f"{lab} {i}") for m, c, lab in
                                     [("resnet18", BLUE, "ResNet-18"), ("vit", ORANGE, "ViT/4")] for i in INIT_STYLE])
curves("curves_patch.png", lambda f: [(key("vit", i, f, p), c, INIT_STYLE[i]["ls"], f"ViT/{p} {i}") for p, c in
                                      [(2, BLUE), (4, ORANGE), (8, AQUA)] for i in INIT_STYLE])

# 4. 수치 표
rows = ["| 설정 | 모델 | 학습 방식 | 데이터 | 패치 | 학습 장 수 | 매개변수 | 최종 test acc (%) | 최종 train acc (%) | 최종 train loss | 최종 test loss | 학습 시간 (분) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for n, r in sorted(R.items(), key=lambda kv: (kv[1]["model"], kv[1]["patch"] or 0, kv[1]["init"], kv[1]["frac"])):
    h = r["history"]
    rows.append(f"| {n} | {r['model']} | {r['init']} | {round(r['frac'] * 100)}% | {r['patch'] or '-'} | {r['n_train']} | {r['params']:,} | "
                f"{r['final_test_acc'] * 100:.2f} | {h['train_acc'][-1] * 100:.2f} | {h['train_loss'][-1]:.3f} | {h['test_loss'][-1]:.3f} | {r['train_sec'] / 60:.1f} |")
tot = sum(r["train_sec"] for r in R.values()) / 60
(ROOT / "results" / "summary.md").write_text("\n".join(rows) + f"\n\n완료 설정 {len(R)}개, 학습 시간 합 {tot:.1f}분 (매 epoch 테스트 평가 포함)\n")
print("\n".join(rows)); print(f"{len(R)} runs, {tot:.1f} min")
