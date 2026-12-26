"""訓練。範例：python -m sketch.train --name main --steps 10000"""
import argparse
import json
import math
import time

import torch

from sketch.data import CLASSES, ROOT, load_split
from sketch.model import SketchTransformer


def to_gpu(split):
    d, n, y = load_split(CLASSES, split)
    return torch.from_numpy(d).cuda(), torch.from_numpy(n).cuda(), torch.from_numpy(y).cuda()


@torch.no_grad()
def evaluate(model, data, batch=1000, limit=None):
    """回傳 (每一步的平均 nats, 總 nats, 總步數)。"""
    model.eval()
    D, N, Y = data
    idx = torch.arange(len(N), device="cuda")
    if limit and limit < len(idx):
        g = torch.Generator("cuda").manual_seed(0)
        idx = torch.randperm(len(N), device="cuda", generator=g)[:limit]
    tot, steps = 0.0, 0
    for i in idx.split(batch):
        L = int(N[i].max())
        with torch.autocast("cuda", torch.bfloat16):
            tot += model.nll(D[i, :L].long(), N[i], Y[i]).double().sum().item()
        steps += int(N[i].sum())
    model.train()
    return tot / steps, tot, steps


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--steps", type=int, default=6000)
    a.add_argument("--batch", type=int, default=256)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--eval-every", type=int, default=500)
    a = a.parse_args()

    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    ckpt = ROOT / "models" / f"{a.name}.pt"
    logf = ROOT / "results" / f"train_log_{a.name}.jsonl"
    ckpt.parent.mkdir(exist_ok=True)
    logf.parent.mkdir(exist_ok=True)
    (D, N, Y), val = to_gpu("train"), to_gpu("valid")

    model = SketchTransformer(len(CLASSES)).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    decay = [p for k, p in model.named_parameters() if p.dim() >= 2]
    rest = [p for k, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05},
                             {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    warm = min(300, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps)))))

    # 資料順序與類別 dropout 用獨立的亂數，方便重現
    g = torch.Generator("cuda").manual_seed(1000 + a.seed)
    log = open(logf, "w")
    print(f"{a.name}: params={n_params:,} train={len(N):,} val={len(val[1]):,} "
          f"steps/epoch={len(N) // a.batch}", flush=True)
    t0, run, cnt, pool = time.time(), 0.0, 0, []
    for step in range(1, a.steps + 1):
        if not pool:                                      # 一次抽 8 個 batch，依長度排序後切開，減少 padding
            j = torch.randint(len(N), (8 * a.batch,), device="cuda", generator=g)
            parts = j[N[j].argsort()].split(a.batch)
            pool = [parts[o] for o in torch.randperm(8, device="cuda", generator=g).tolist()]
        i = pool.pop()
        L = int(N[i].max())
        y = Y[i].masked_fill(torch.rand(a.batch, device="cuda", generator=g) < 0.1, model.null_class)
        with torch.autocast("cuda", torch.bfloat16):
            loss = model.nll(D[i, :L].long(), N[i], y).sum() / N[i].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run, cnt = run + loss.detach(), cnt + 1
        if step % a.eval_every == 0 or step == a.steps:
            v = evaluate(model, val, limit=4000)[0]
            rec = dict(step=step, train=float(run / cnt), val=v, sec=round(time.time() - t0, 1))
            run, cnt = 0.0, 0
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            torch.save(dict(cfg=model.cfg, state=model.state_dict(), classes=CLASSES, step=step,
                            n_params=n_params, sec=time.time() - t0, args=vars(a)), ckpt)
    print("peak GPU MB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
