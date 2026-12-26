"""下載五個類別的 Quick, Draw! 草圖到 data/raw：python -m sketch.download"""
import urllib.request

from sketch.data import CLASSES, RAW

URL = "https://storage.googleapis.com/quickdraw_dataset/sketchrnn/{}.npz"

if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for c in CLASSES:
        f = RAW / f"{c}.npz"
        if not f.exists():
            print("downloading", c, flush=True)
            tmp = f.with_suffix(".part")
            urllib.request.urlretrieve(URL.format(c), tmp)
            tmp.rename(f)
    print("done:", RAW)
