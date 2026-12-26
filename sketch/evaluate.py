"""評估：python -m sketch.evaluate lik | judge | gen   （結果寫到 results/）
  lik   : test set 的 NLL、Bayes 分類正確率
  judge : 訓練一個獨立的小 CNN 當裁判
  gen   : 生成草圖，量裁判認可率與多樣性（需要先跑 judge）
"""
import json
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from sketch.data import CLASSES, ROOT, load_split, polylines
from sketch.model import load_model

MODELS, RESULTS = ROOT / "models", ROOT / "results"


def save(tag, obj):
    (RESULTS / f"eval_{tag}.json").write_text(json.dumps(obj, indent=1), encoding="utf8")
    print(json.dumps(obj, indent=1)[:3500])


@torch.no_grad()
def lik():
    D, N, Y = (torch.from_numpy(a).cuda() for a in load_split(CLASSES, "test"))
    order = N.argsort()
    D, N, Y = D[order], N[order], Y[order]
    m, ck = load_model(MODELS / "main.pt", "cuda")
    fr = [0.1, 0.25, 0.5, 0.75, 1.0]
    nll, hits, conf = 0.0, [], torch.zeros(5, 5, dtype=torch.long)
    for i in torch.arange(len(N), device="cuda").split(300):
        L = int(N[i].max())
        seq, n, B = D[i, :L].long(), N[i], len(i)
        with torch.autocast("cuda", torch.bfloat16):
            s = m.step_nll(seq.repeat(5, 1, 1), n.repeat(5), torch.arange(5, device="cuda").repeat_interleave(B))
        cum = s.double().cumsum(1).view(5, B, L)                   # 只看前 t 步時的 -log P(x|y)
        nll += cum[Y[i], torch.arange(B, device="cuda"), -1].sum().item()
        h = []
        for f in fr:
            t = (n * f).ceil().long().clamp(min=1) - 1
            pred = cum.gather(2, t.view(1, B, 1).expand(5, B, 1))[..., 0].argmin(0)
            h.append(pred == Y[i])
        hits.append(torch.stack(h))
        conf += torch.bincount(Y[i].cpu() * 5 + pred.cpu(), minlength=25).view(5, 5)
    save("lik", dict(n_test=len(N), nats_per_step=nll / N.sum().item(), confusion=conf.tolist(),
                     acc=dict(zip(map(str, fr), torch.cat(hits, 1).double().mean(1).tolist())),
                     sec=ck["sec"], step=ck["step"], n_params=ck["n_params"]))


def raster(seq, size=64):
    im = Image.new("L", (size * 2, size * 2))
    dr = ImageDraw.Draw(im)
    for s in polylines(seq):
        if len(s) > 1:
            dr.line(s, fill=255, width=3)
    return np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.uint8)


class Judge(nn.Sequential):
    def __init__(self):
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        super().__init__(*c(1, 32), *c(32, 64), *c(64, 128), *c(128, 128), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(128 * 16, 5))


def judge():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d, _, y = load_split(CLASSES, "train")
    idx = rng.choice(len(y), 60000, replace=False)
    X = torch.from_numpy(np.stack([raster(d[i]) for i in idx]))[:, None].cuda()
    T = torch.from_numpy(y[idx]).cuda()
    dt, _, yt = load_split(CLASSES, "test")
    Xt = torch.from_numpy(np.stack([raster(s) for s in dt]))[:, None].cuda()
    m = Judge().cuda()
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.01)
    ep, bs = 6, 256
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ep * (len(X) // bs))
    for _ in range(ep):
        for i in torch.randperm(len(X), device="cuda").split(bs)[:len(X) // bs]:
            loss = F.cross_entropy(m(X[i].float() / 255), T[i])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m.eval()
    with torch.no_grad():
        p = torch.cat([m(x.float() / 255).argmax(1) for x in Xt.split(1000)]).cpu().numpy()
    torch.save(m.state_dict(), MODELS / "judge.pt")
    save("judge", dict(test_acc=float((p == yt).mean())))


@torch.no_grad()
def gen(per_class=300, temp=0.6):
    J = Judge().cuda().eval()
    J.load_state_dict(torch.load(MODELS / "judge.pt", weights_only=True))
    Y = torch.arange(5, device="cuda").repeat_interleave(per_class)
    d, n, y = load_split(CLASSES, "test")
    real = np.concatenate([np.flatnonzero(y == c)[:per_class] for c in range(5)])

    def score(seqs):
        im = torch.from_numpy(np.stack([raster(s) for s in seqs]))[:, None].cuda().float() / 255
        ok = (J(im).argmax(1) == Y).view(5, per_class).double().mean(1)
        f = nn.Sequential(*list(J)[:-2])(im)                                             # 分類層之前的特徵
        div = [torch.pdist(f[Y == c]).mean().item() for c in range(5)]   # 同類別兩兩之間的平均差異
        return dict(judge_acc=ok.mean().item(), judge_by_class=ok.tolist(), diversity=div)
    res = {"real": score(d[real])}
    m, _ = load_model(MODELS / "main.pt", "cuda")
    for w in (1.0, 1.5, 2.0, 3.0, 4.0):
        with torch.autocast("cuda", torch.bfloat16):
            s = m.sample(Y, temp, w, torch.Generator("cuda").manual_seed(123)).cpu().numpy()
        res[f"{w:g}"] = score(s)
        np.save(RESULTS / "samples" / f"gen_w{w:g}.npy", s.astype(np.int16))
    for v in res.values():                                         # 以真實草圖為 100%
        v["diversity_rel"] = float(np.mean([a / b for a, b in zip(v["diversity"], res["real"]["diversity"])]))
    save("gen", dict(per_class=per_class, temperature=temp, results=res))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
