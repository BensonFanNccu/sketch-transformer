"""Quick, Draw! 草圖的讀取與編碼。

一張草圖編碼成 N x 5 的整數陣列，每一列是「一步」：
    [kind, dx, dy, x, y]
    kind : 0 = DRAW（下筆畫線到這裡）, 1 = MOVE（提筆移動到這裡）, 2 = END（畫完了）
    dx,dy: 這一步的位移；x,y: 走完這一步之後的筆尖位置（GRID x GRID 的格子座標）
筆從畫布正中央出發，所以第一步必定是 MOVE。
"""
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"

CLASSES = ["airplane", "helicopter", "submarine", "motorbike", "cannon"]
GRID = 128                 # 畫布是 128 x 128 格
CENTER = GRID // 2
OFFSET = GRID - 1          # dx,dy 介於 [-127, 127]，加上 OFFSET 後變成 0..254
N_DELTA = 2 * GRID - 1
DRAW, MOVE, END = 0, 1, 2
MAX_LEN = 96               # 一張草圖最多 96 步（含 END）


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """只允許還原 numpy 陣列，拒絕其他任何物件。"""
    ALLOWED = {"_reconstruct", "ndarray", "dtype", "scalar"}

    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" and name in self.ALLOWED:
            return super().find_class(module, name)
        if (module, name) == ("_codecs", "encode"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_raw(path, split):
    """讀取 sketch-rnn 格式：每張圖是 (dx, dy, 這一點之後是否提筆)。"""
    with zipfile.ZipFile(path) as z:
        buf = io.BytesIO(z.read(f"{split}.npy"))
    version = np.lib.format.read_magic(buf)
    read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
            else np.lib.format.read_array_header_2_0)
    _, _, dtype = read(buf)
    assert dtype == object
    return _NumpyOnlyUnpickler(buf, encoding="latin1").load()


def encode(stroke3):
    """stroke-3 -> N x 5 整數陣列。長邊縮放到 116 格並置中，與畫布邊緣留一點距離。"""
    s = np.asarray(stroke3, dtype=np.float64)
    xy = np.cumsum(s[:, :2], axis=0)
    lift = s[:, 2] > 0.5
    lo, hi = xy.min(0), xy.max(0)
    scale = 116.0 / max((hi - lo).max(), 1e-6)
    xy = np.rint((xy - (lo + hi) / 2) * scale + CENTER).astype(np.int64)
    xy = np.clip(xy, 0, GRID - 1)
    kind = np.full(len(xy), DRAW)
    kind[0] = MOVE
    kind[1:][lift[:-1]] = MOVE
    # 去掉量化之後完全沒有移動的 DRAW 步
    prev = np.vstack([[CENTER, CENTER], xy[:-1]])
    d = xy - prev
    keep = (kind == MOVE) | (np.abs(d).sum(1) > 0)
    kind, xy = kind[keep], xy[keep]
    prev = np.vstack([[CENTER, CENTER], xy[:-1]])
    d = xy - prev
    out = np.column_stack([kind, d, xy])
    end = np.array([[END, 0, 0, xy[-1, 0], xy[-1, 1]]])
    return np.vstack([out, end])


def build_split(classes, split, limit=None):
    """回傳補齊長度的 int16 張量 (M, MAX_LEN, 5)、長度與類別編號。"""
    seqs, labels = [], []
    for y, c in enumerate(classes):
        raw = load_raw(RAW / f"{c}.npz", split)
        for s in raw[:limit]:
            e = encode(s)
            if 4 <= len(e) <= MAX_LEN:
                seqs.append(e)
                labels.append(y)
    lens = np.array([len(e) for e in seqs], dtype=np.int64)
    data = np.zeros((len(seqs), MAX_LEN, 5), dtype=np.int16)
    for i, e in enumerate(seqs):
        data[i, :len(e)] = e
    return data, lens, np.array(labels, dtype=np.int64)


def load_split(classes, split):
    """讀取編碼好的資料；第一次執行時會建立快取。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{split}_{'-'.join(classes)}.npz"
    if not f.exists():
        d, n, y = build_split(classes, split)
        np.savez(f, d=d, n=n, y=y)
    z = np.load(f)
    return z["d"], z["n"], z["y"]


def polylines(seq):
    """N x 5 -> 一筆一筆的折線 [[(x,y),...], ...]，畫圖用。"""
    strokes = []
    for k, _, _, x, y in seq:
        if k == END:
            break
        if k == MOVE or not strokes:
            strokes.append([])
        strokes[-1].append((int(x), int(y)))
    return strokes
