"""產生 report/期末報告_自動產生.pptx：python -m report.make [--figures]
加上 --figures 會先重畫所有圖片。第一次使用前，先在 report/ 執行 npm install。
正式版 期末報告.pptx 已經手動編輯過，所以這裡刻意輸出成另一個檔名。"""
import subprocess
import sys

from report.finalize import finalize
from sketch.data import ROOT

OUT = ROOT / "report" / "期末報告_自動產生.pptx"

if __name__ == "__main__":
    if "--figures" in sys.argv:
        subprocess.run([sys.executable, "-m", "report.figures"], cwd=ROOT, check=True)
    subprocess.run(["node", str(ROOT / "report" / "build.js"), str(OUT)], check=True)
    finalize(OUT)
    print("wrote", OUT)
