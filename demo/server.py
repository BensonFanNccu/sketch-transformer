"""Live demo：python -m demo.server，然後用瀏覽器開 http://127.0.0.1:8231 （不需要網路）"""
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

from sketch.data import END, MAX_LEN, ROOT, encode
from sketch.model import load_model

PORT = 8231
DEV = "cuda" if torch.cuda.is_available() else "cpu"
model, ck = load_model(ROOT / "models" / "main.pt", DEV)
LOCK = threading.Lock()
SAMPLES = json.loads((ROOT / "demo" / "samples.json").read_text(encoding="utf8"))


def rdp(p, eps):
    """Ramer-Douglas-Peucker 折線簡化，與 Quick, Draw! 的前處理相同。"""
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    ab, n = b - a, np.linalg.norm(b - a)
    d = np.linalg.norm(p - a, axis=1) if n == 0 else np.abs(ab[0] * (p - a)[:, 1] - ab[1] * (p - a)[:, 0]) / n
    i = int(d.argmax())
    if d[i] <= eps:
        return np.array([a, b])
    return np.vstack([rdp(p[:i + 1], eps)[:-1], rdp(p[i:], eps)])


def strokes_to_seq(strokes):
    """手繪筆畫 -> 模型輸入：長邊縮放到 255、每 1 單位重新取樣、RDP(epsilon=2)、再量化。"""
    st = [np.array(s, dtype=float) for s in strokes if len(s) >= 2]
    if not st:
        return None
    pts = np.vstack(st)
    scale = 255 / max((pts.max(0) - pts.min(0)).max(), 1e-6)
    out, last = [], np.zeros(2)
    for s in st:
        s = (s - pts.min(0)) * scale
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
        t = np.linspace(0, cum[-1], max(int(cum[-1]) + 1, 2))
        s = rdp(np.column_stack([np.interp(t, cum, s[:, 0]), np.interp(t, cum, s[:, 1])]), 2.0)
        for i, q in enumerate(s):
            out.append([*(q - last), float(i == len(s) - 1)])
            last = q
    return encode(np.array(out))


def api(path, q):
    if path == "/api/info":
        return dict(classes=ck["classes"], params=ck["n_params"], device=DEV, samples=SAMPLES)
    if path == "/api/generate":
        c = q.get("cls")
        y = torch.tensor([model.null_class if c is None else int(c)], device=DEV)
        seed = int(q.get("seed") or torch.randint(1, 10**6, (1,)))
        g = torch.Generator(DEV).manual_seed(seed)
        seq, attn = model.sample(y, max(0.1, min(1.5, float(q["temperature"]))),
                                 1.0 if c is None else max(1.0, min(5.0, float(q["guidance"]))), g, True)
        return dict(seq=seq[0][:, [0, 3, 4]].tolist(), attn=[[round(v, 4) for v in a] for a in attn], seed=seed)
    if path == "/api/classify":
        e = np.array(q["seq"]) if "seq" in q else strokes_to_seq(q["strokes"])
        if e is None or len(e) < 3:
            return dict(error="畫的內容太少，請多畫幾筆。")
        cut = len(e) > MAX_LEN
        e = e[:MAX_LEN]                                   # 太長時只看前 96 步
        post = model.classify(torch.tensor(e, device=DEV).long())
        return dict(seq=e[:, [0, 3, 4]].tolist(), post=post.tolist(), cut=cut)
    return None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def handle_api(self, q):
        try:
            with LOCK:
                r = api(self.path, q)
        except Exception as e:                            # demo 現場不能因為單次錯誤而中斷
            print("error:", repr(e), file=sys.stderr)
            return self.reply(500, json.dumps({"error": str(e)}).encode(), "application/json")
        if r is None:
            return self.reply(404, b"{}", "application/json")
        self.reply(200, json.dumps(r).encode(), "application/json")

    def do_GET(self):
        if self.path == "/":
            return self.reply(200, (ROOT / "demo" / "index.html").read_bytes(), "text/html; charset=utf-8")
        self.handle_api({})

    def do_POST(self):
        self.handle_api(json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}"))


if __name__ == "__main__":
    model.sample(torch.tensor([0], device=DEV))           # 先暖機
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"Demo 已啟動：http://127.0.0.1:{PORT} （{DEV}）；按 Ctrl+C 結束", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    srv.serve_forever()
