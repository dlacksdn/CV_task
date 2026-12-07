"""train.py의 증강·부분집합·사전학습 로딩 점검. python selfcheck.py"""
import numpy as np, torch, timm
from train import augment, subset_indices, build

# 증강: 결과가 0-패딩 영상의 32x32 조각(또는 좌우 반전)이어야 함
x = torch.randint(0, 256, (64, 3, 32, 32), dtype=torch.uint8)
y = augment(x)
xp = torch.nn.functional.pad(x, (4, 4, 4, 4))
for n in range(64):
    crops = [xp[n, :, i:i + 32, j:j + 32] for i in range(9) for j in range(9)]
    assert any(torch.equal(y[n], c) or torch.equal(y[n], c.flip(2)) for c in crops), n

# 부분집합: 층화, 중첩
lab = np.repeat(np.arange(10), 5000)
s10, s50 = subset_indices(lab, 0.1), subset_indices(lab, 0.5)
assert len(s10) == 5000 and len(s50) == 25000 and set(s10) <= set(s50)
assert (np.bincount(lab[s10]) == 500).all()

# 사전학습 로딩: 처음부터 모델과 구조(파라미터 이름·모양)가 같고 값은 사전학습에서 옴
for model, p in [("resnet18", 4), ("vit", 4), ("vit", 2), ("vit", 8)]:
    a, b = build(model, "scratch", p), build(model, "pretrained", p)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys() and all(sa[k].shape == sb[k].shape for k in sa)
    ref = timm.create_model(f"{'resnet18.a1_in1k' if model == 'resnet18' else 'deit_tiny_patch16_224.fb_in1k'}", pretrained=True)
    k = "layer4.0.conv1.weight" if model == "resnet18" else "blocks.5.attn.qkv.weight"
    assert torch.equal(sb[k], ref.state_dict()[k]), k
    print(model, p, "params", sum(v.numel() for v in b.parameters()), {k: tuple(v.shape) for k, v in sb.items() if "patch_embed" in k or "pos_embed" in k or k == "conv1.weight"})
print("selfcheck OK")
