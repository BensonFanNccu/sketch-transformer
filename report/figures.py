"""產生 PPT 用的圖：python -m report.figures   （需要先跑完 sketch.evaluate）"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch

from sketch.data import CLASSES, END, ROOT, load_split, polylines
from sketch.evaluate import Judge, raster
from sketch.model import load_model

IMG = ROOT / "report" / "img"
NAVY, INK, AMBER = "#0d2a4a", "#f2f7ff", "#ffb547"
ZH = dict(airplane="飛機", helicopter="直升機", submarine="潛水艇", motorbike="機車", cannon="大砲")
COVER = [1, 2, 9, 1, 9]                    # 封面：每個類別從 w=2 的結果挑一張
plt.rcParams["font.family"] = ["Microsoft JhengHei"]


def draw(ax, seq, lw=2.2):
    for s in polylines(seq):
        ax.plot(*zip(*s), color=INK, lw=lw, solid_capstyle="round", solid_joinstyle="round")
    ax.set_xlim(0, 128); ax.set_ylim(128, 0); ax.set_aspect("equal"); ax.axis("off")


def save(f, name, dpi=190):
    f.savefig(IMG / f"{name}.png", dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(f)


def grid(seqs, rows, cols, name, size=1.7, lw=2.2):
    f, ax = plt.subplots(rows, cols, figsize=(cols * size, rows * size), squeeze=False)
    for a, s in zip(ax.flat, seqs):
        draw(a, s, lw)
    f.tight_layout(pad=0.35)
    save(f, name)


def background():
    f = plt.figure(figsize=(13.333, 7.5)); ax = f.add_axes([0, 0, 1, 1]); f.patch.set_facecolor(NAVY)
    ax.set_xlim(0, 80); ax.set_ylim(0, 45); ax.axis("off")
    for v in range(81): ax.axvline(v, color="#12345a" if v % 5 else "#173e69", lw=0.7)
    for v in range(46): ax.axhline(v, color="#12345a" if v % 5 else "#173e69", lw=0.7)
    f.savefig(IMG / "bg.png", dpi=144); plt.close(f)


def encoding(seq):
    """草圖變成序列：沿途標出步數。"""
    p = seq[seq[:, 0] != END]
    f, ax = plt.subplots(figsize=(5, 3.6))
    draw(ax, seq, 2.6)
    ax.scatter(p[:, 3], p[:, 4], s=26, color=AMBER, zorder=3)
    for i in range(0, len(p), 6):
        ax.annotate(str(i + 1), p[i, 3:5], xytext=(6, -8), textcoords="offset points", color=AMBER, fontsize=14,
                    weight="bold", zorder=5, path_effects=[pe.withStroke(linewidth=4, foreground=NAVY)])
    ax.set_ylim(p[:, 4].max() + 6, p[:, 4].min() - 8)
    save(f, "encode", 220)


def main():
    IMG.mkdir(exist_ok=True)
    background()
    samples = json.loads((ROOT / "demo" / "samples.json").read_text(encoding="utf8"))
    encoding(np.array(samples[4]["seq"]))
    gen = {w: np.load(ROOT / "results" / "samples" / f"gen_w{w}.npy") for w in (1, 2, 4)}
    n = len(gen[1]) // 5
    rng = np.random.default_rng(0)

    # 封面與三種任務
    grid([gen[2][c * n + k] for c, k in enumerate(COVER)], 1, 5, "cover", 3.2, 3)
    grid([gen[2][COVER[0]]], 1, 1, "cond", 3, 3)
    grid([np.array(samples[3]["seq"])], 1, 1, "disc", 3, 3)
    model, _ = load_model(ROOT / "models" / "main.pt")
    grid(model.sample(torch.full((4,), model.null_class), 0.6, 1.0, torch.Generator().manual_seed(3)).numpy(),
         2, 2, "uncond", 1.5, 1.8)

    # 資料集：test set 裡隨機抽的真人草圖，一列一類
    d, _, y = load_split(CLASSES, "test")
    grid([d[i] for c in range(5) for i in rng.choice(np.flatnonzero(y == c), 6, replace=False)], 5, 6, "dataset", 1.5, 1.9)

    # 沒有 guidance（w=1）時畫錯的例子：從裁判認錯的圖裡抽四張，去掉第二張（人眼仍看得出是直升機）
    judge = Judge().eval()
    judge.load_state_dict(torch.load(ROOT / "models" / "judge.pt", map_location="cpu", weights_only=True))
    with torch.no_grad():
        im = torch.from_numpy(np.stack([raster(s) for s in gen[1]]))[:, None].float() / 255
        pred = judge(im).argmax(1).numpy()
    truth = np.repeat(np.arange(5), n)
    wrong = rng.choice(np.flatnonzero(pred != truth), 4, replace=False)[[0, 2, 3]]
    grid([gen[1][i] for i in wrong], 1, 3, "wrong", 2.6, 2.8)
    info = dict(wrong=[[ZH[CLASSES[truth[i]]], ZH[CLASSES[pred[i]]]] for i in wrong], n_wrong=int((pred != truth).sum()))

    # w 的意義：同樣指定「直升機」，只改 w；各取前三張，沒有挑圖
    c = CLASSES.index("helicopter")
    zero = model.sample(torch.full((3,), c), 0.6, 0.0, torch.Generator().manual_seed(0)).numpy()
    for w, s in ((0, zero), (1, gen[1][c * n:]), (2, gen[2][c * n:]), (4, gen[4][c * n:])):
        grid(s[:3], 3, 1, f"w{w}", 2, 2.4)
    # 結論頁的小圖示，也是 Quick, Draw! 裡的真人草圖
    for name, strokes in json.loads((ROOT / "report" / "icons.json").read_text()).items():
        f, ax = plt.subplots(figsize=(2, 2))
        for a, b in strokes:
            ax.plot(a, b, color=AMBER, lw=3, solid_capstyle="round", solid_joinstyle="round")
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
        save(f, name)
    (ROOT / "results" / "figure_info.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf8")
    print(info)


if __name__ == "__main__":
    main()
