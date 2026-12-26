"""模型正確性檢查：python -m tests.test_model"""
import torch
from sketch.data import CENTER, CLASSES, END, GRID, OFFSET, load_split
from sketch.model import SketchTransformer

d, n, y = load_split(CLASSES, "valid")
seq, lens, y = torch.from_numpy(d[::1500]).long(), torch.from_numpy(n[::1500]), torch.from_numpy(y[::1500])
torch.manual_seed(0)
m = SketchTransformer().eval()

# 1. 編碼：累加位移要等於座標，而且都在畫布內
for s, k in zip(seq, lens):
    xy = s[:k, 1:3].cumsum(0) + CENTER
    assert (xy == s[:k, 3:5]).all() and s[k - 1, 0] == END and s[:k, 3:5].min() >= 0 and s[:k, 3:5].max() < GRID
# 2. 因果性：改掉第 20 步以後的內容，前面的輸出不能變
a = seq[:, :40].clone(); b = a.clone(); b[:, 20:] = seq.flip(0)[:, 20:40]
ha, hb = m.hidden(a, y)[0], m.hidden(b, y)[0]
assert torch.allclose(ha[:, :21], hb[:, :21], atol=1e-5) and not torch.allclose(ha[:, 21:], hb[:, 21:], atol=1e-3)
# 3. demo 用的手算 attention 與訓練用的 SDPA 結果一致
assert torch.allclose(m.hidden(a, y)[0], m.hidden(a, y, True)[0], atol=1e-5)
# 4. 補齊長度的 padding 不影響 likelihood；機率加總為 1
i = int(lens.argmin()); k = int(lens[i])
assert torch.allclose(m.nll(seq[i:i+1], lens[i:i+1], y[i:i+1]), m.nll(seq[i:i+1, :k], lens[i:i+1], y[i:i+1]), atol=1e-2)
h = m.hidden(a, y)[0][:, 5]
p = m.logits_dx(h, a[:, 5, 0], a[:, 4, 3]).softmax(-1)
assert torch.allclose(p.sum(-1), torch.ones(len(p)), atol=1e-5)
# 5. 取樣結果合法
s = m.sample(torch.arange(5), generator=torch.Generator().manual_seed(0))
assert s[..., 3:].min() >= 0 and s[..., 3:].max() < GRID and (s[:, -1, 0] == END).all()
print("all checks passed; params", f"{sum(p.numel() for p in m.parameters()):,}")
