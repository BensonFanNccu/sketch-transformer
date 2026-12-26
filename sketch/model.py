"""手繪草圖用的 decoder-only Transformer。

在 GPT 式的 Transformer 上加的東西：
  1. 筆畫專用的輸入與輸出：輸入是動作、位移、座標的 embedding 相加；輸出依序預測 動作 -> dx -> dy。
  2. 類別 token 與 classifier-free guidance：訓練時有 10% 的機率把類別換成「無類別」，
     同一個模型因此同時學到 P(x|y) 與 P(x)，畫圖時再用兩者的差距加強類別特徵。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sketch.data import CENTER, DRAW, END, GRID, MAX_LEN, MOVE, N_DELTA, OFFSET


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, causal, need_weights=False):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if need_weights:                                   # demo 要顯示 attention，所以手動計算
            w = (q @ k.transpose(-1, -2) / math.sqrt(D // self.h) + causal).softmax(-1)
            return self.out((w @ v).transpose(1, 2).reshape(B, L, D)), w
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, L, D)), None


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, causal, need_weights=False):
        a, w = self.attn(self.n1(x), causal, need_weights)
        x = x + a
        return x + self.mlp(self.n2(x)), w


class SketchTransformer(nn.Module):
    def __init__(self, n_classes=5, d=192, layers=6, heads=6):
        super().__init__()
        self.cfg = dict(n_classes=n_classes, d=d, layers=layers, heads=heads)
        self.null_class = n_classes                       # 「無類別」的編號
        self.cls = nn.Embedding(n_classes + 1, d)
        self.pos = nn.Embedding(MAX_LEN + 1, d)
        self.kind = nn.Embedding(3, d)
        self.ex, self.ey = nn.Embedding(GRID, d), nn.Embedding(GRID, d)
        self.edx, self.edy = nn.Embedding(N_DELTA, d), nn.Embedding(N_DELTA, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        # 輸出依序預測：動作 -> dx -> dy
        self.head_kind = nn.Linear(d, 3)
        self.ck = nn.Embedding(3, d)
        self.head_dx = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_DELTA))
        self.cdx = nn.Embedding(N_DELTA, d)
        self.head_dy = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, N_DELTA))
        self.apply(self._init)
        m = torch.full((MAX_LEN + 1, MAX_LEN + 1), float("-inf")).triu(1)
        self.register_buffer("causal", m, persistent=False)
        self.register_buffer("deltas", torch.arange(N_DELTA) - OFFSET, persistent=False)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def hidden(self, seq, y, need_weights=False):
        """seq: (B, L, 5) 已經走過的步；回傳 (B, L+1, d)，第 t 個位置用來預測第 t 步。"""
        k, dx, dy, px, py = seq.unbind(-1)
        tok = (self.kind(k) + self.edx(dx + OFFSET) + self.edy(dy + OFFSET)
               + self.ex(px) + self.ey(py))
        x = torch.cat([self.cls(y)[:, None], tok], 1)
        L = x.shape[1]
        x = x + self.pos(torch.arange(L, device=x.device))
        ws = []
        for b in self.blocks:
            x, w = b(x, self.causal[:L, :L], need_weights)
            ws.append(w)
        return self.norm(x), ws

    def _mask(self, logits, cur):
        """把會讓筆尖跑出畫布的位移機率設為 0。cur: 目前座標。"""
        t = cur[..., None] + self.deltas
        return logits.float().masked_fill((t < 0) | (t >= GRID), float("-inf"))

    def logits_dx(self, h, kind, cur_x):
        return self._mask(self.head_dx(h + self.ck(kind)), cur_x)

    def logits_dy(self, h, kind, dx, cur_y):
        return self._mask(self.head_dy(h + self.ck(kind) + self.cdx(dx + OFFSET)), cur_y)

    def nll(self, seq, lens, y):
        """每張草圖的 -log P(x|y)（單位 nats），回傳 (B,)。"""
        return self.step_nll(seq, lens, y).sum(1)

    def step_nll(self, seq, lens, y):
        """每一步的 -log P(x_t | x_<t, y)，回傳 (B, L)。"""
        h, _ = self.hidden(seq[:, :-1], y)
        k, dx, dy, px, py = seq.unbind(-1)
        cx, cy = px - dx, py - dy                          # 這一步出發前的座標
        t = torch.arange(seq.shape[1], device=seq.device)[None]
        valid = t < lens[:, None]
        moving = valid & (k != END)
        ce = lambda lg, tgt: F.cross_entropy(lg.float().flatten(0, 1), tgt.flatten(),
                                             reduction="none").view(tgt.shape)
        loss = ce(self.head_kind(h), k) * valid
        loss = loss + torch.where(moving, ce(self.logits_dx(h, k, cx), dx + OFFSET), 0.0)
        loss = loss + torch.where(moving, ce(self.logits_dy(h, k, dx, cy), dy + OFFSET), 0.0)
        return loss

    @torch.no_grad()
    def classify(self, seq):
        """Bayes：P(y|x) 正比於 P(x|y)P(y)，類別先驗相同。seq: (L, 5)。
        回傳 (L, C)：第 t 列是只看前 t+1 步時的 P(y|x)。"""
        C, L = self.cfg["n_classes"], len(seq)
        ys = torch.arange(C, device=seq.device)
        s = self.step_nll(seq.expand(C, -1, -1), torch.full((C,), L, device=seq.device), ys)
        return (-s.cumsum(1)).softmax(0).T

    @torch.no_grad()
    def sample(self, y, temperature=0.7, guidance=2.0, generator=None, need_weights=False):
        """y: (B,) 類別。回傳 (B, L, 5)；need_weights 時再回傳每一步的 attention（限 B=1）。"""
        B, dev = len(y), y.device
        use_cfg = guidance != 1.0
        seq = torch.zeros(B, 0, 5, dtype=torch.long, device=dev)
        cur = torch.full((B, 2), CENTER, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        attn = []

        def pick(lg):
            if use_cfg:                                    # 往「更像這個類別」的方向推
                c, u = lg.float().chunk(2)
                bad = torch.isinf(c)
                lg = (u + guidance * (c - u)).masked_fill(bad, float("-inf"))
            p = (lg.float() / temperature).softmax(-1)
            return torch.multinomial(p, 1, generator=generator)[:, 0]

        two = (lambda a: torch.cat([a, a])) if use_cfg else (lambda a: a)
        yy = torch.cat([y, torch.full_like(y, self.null_class)]) if use_cfg else y
        for t in range(MAX_LEN):
            h, ws = self.hidden(two(seq), yy, need_weights)
            h = h[:, -1]
            if need_weights:                               # 最後一層、所有 head 的平均
                attn.append(ws[-1][0, :, -1].mean(0).tolist())
            lk = self.head_kind(h).float()
            if t == 0:                                     # 第一步必定是提筆移動到起點
                lk[:, [DRAW, END]] = float("-inf")
                k = torch.full((B,), MOVE, device=dev)
            elif t == MAX_LEN - 1:
                k = torch.full((B,), END, device=dev)
            else:
                k = pick(lk)
            k = torch.where(done, END, k)
            dx = pick(self.logits_dx(h, two(k), two(cur[:, 0]))) - OFFSET
            dy = pick(self.logits_dy(h, two(k), two(dx), two(cur[:, 1]))) - OFFSET
            stop = k == END
            dx, dy = dx.masked_fill(stop, 0), dy.masked_fill(stop, 0)
            cur = cur + torch.stack([dx, dy], 1)
            seq = torch.cat([seq, torch.cat([k[:, None], dx[:, None], dy[:, None], cur], 1)[:, None]], 1)
            done |= stop
            if done.all():
                break
        return (seq, attn) if need_weights else seq


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    m = SketchTransformer(**ck["cfg"]).to(device).eval()
    m.load_state_dict(ck["state"])
    return m, ck
