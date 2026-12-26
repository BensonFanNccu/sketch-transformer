# Sketch Transformer：手繪草圖生成與辨識

這是「進階創新科技技術」課程的期末專題。專案用一個小型的 decoder-only Transformer（306 萬個參數）學習 Google Quick, Draw! 資料集裡的真人手繪草圖。同一個模型可以依指定的類別一筆一筆畫出草圖，也可以反過來猜出一張草圖畫的是什麼。類別有飛機、直升機、潛水艇、機車和大砲五種。

![Demo 畫面](report/img/demo.png)

左邊是模型依類別畫圖的過程，橘色圓點是模型決定下一步時 attention 最集中的位置。右邊可以自己畫圖，或點選 test set 裡的草圖讓模型猜。

## 快速開始

這個 repo 已經附上訓練好的模型（`models/`）和原始資料（`data/raw/`），所以不需要重新訓練就能直接執行 Demo。

```powershell
git clone https://github.com/BensonFanNccu/sketch-transformer.git
cd sketch-transformer

py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt

.venv\Scripts\python.exe -m demo.server     # 或在 Windows 上直接雙擊 start_demo.bat
```

瀏覽器會自動開啟 http://127.0.0.1:8231 。Demo 不需要網路，沒有 GPU 的電腦會自動改用 CPU 執行。上面的 PyTorch 安裝指令是 CUDA 12.6 版；只有 CPU 的電腦改用 `pip install torch` 即可。

所有指令都要在專案根目錄用 `python -m` 執行，因為程式之間以 package 的方式互相 import。

## 資料集

`data/raw/` 放的是 Google [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) 中 sketch-rnn 格式的五個類別，檔案內容沒有經過修改。資料的授權是 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

| 檔案 | 大小 |
|---|---|
| `airplane.npz` | 11.6 MB |
| `helicopter.npz` | 15.6 MB |
| `submarine.npz` | 12.3 MB |
| `motorbike.npz` | 15.2 MB |
| `cannon.npz` | 13.8 MB |

每個檔案都已經切好 train、valid、test 三份，每個類別各有 70,000、2,500、2,500 張草圖。如果資料不見了，可以執行 `python -m sketch.download` 從 Google 重新下載。

第一次訓練或評估時，`sketch/data.py` 會把原始資料編碼成模型使用的格式，存成 `data/cache/` 裡的快取（訓練集約 308 MB）。這份快取超過 GitHub 的單檔上限，所以沒有放進 repo，但會自動重建。

### 草圖的編碼方式

一張草圖編碼成 N×5 的整數陣列，每一列代表一步，欄位是 `[kind, dx, dy, x, y]`：

- `kind` 是這一步的動作，0 代表下筆畫線，1 代表提筆移動，2 代表畫完了。
- `dx`、`dy` 是這一步的位移，`x`、`y` 是走完這一步之後筆尖的位置。
- 畫布是 128×128 的格子，筆從正中央出發，一張草圖最多 96 步。

## 方法

1. **把草圖當成序列**：模型像 GPT 一樣，根據前面畫過的步驟預測下一步的動作與位移。序列的第一個 token 是類別。
2. **三段式輸出**：每一步依序預測動作、Δx、Δy，後面的輸出會以前面的結果為條件。
3. **Classifier-free guidance**：只在開頭給類別時，有些圖會畫成別的東西。訓練時有 10% 的機率把類別換成「無類別」，取樣時每一步都比較有類別和無類別的預測，再把兩者的差距放大 w 倍：

   ```
   ℓ = ℓ無類別 + w · (ℓ有類別 − ℓ無類別)
   ```

   w = 0 代表完全不看類別，w = 1 是原本的模型，w 越大越強調類別。Demo 預設使用 w = 2。這個方法出自 Ho & Salimans (2022)，Sanchez et al. (2024) 把它用在語言模型上，本專題是把它套用到草圖生成。
4. **用生成模型猜圖**：對每個類別 y 計算 P(x | y)，再用 Bayes 定理得到 P(y | x)，不需要另外訓練分類器。因為 log-likelihood 是逐步累加的，一次計算就能得到畫到每一步時的辨識結果。

## 結果

以下數字來自 `results/` 裡的評估檔，都是在 test set 上測得的。

| 項目 | 結果 |
|---|---|
| 畫錯類別的比例 | w = 1 時是 7.7%，w = 2 時降到 1.0%（每個 w 各生成 1,500 張）。 |
| 猜圖正確率 | 看完整張草圖是 96.1%，只看前半段是 89.3%（共 11,314 張草圖）。 |
| 訓練時間 | 在 RTX 4060 筆電版 GPU 上訓練 10,000 步，大約 19 分鐘。 |

「畫錯類別」是由另外訓練的裁判 CNN 判斷的，這個 CNN 在真人草圖上的正確率是 96.3%。

## 檔案結構

```
├─ sketch/                 核心程式
│  ├─ download.py          下載 Quick, Draw! 資料
│  ├─ data.py              讀取資料，把草圖編碼成序列
│  ├─ model.py             Transformer、guidance 取樣、Bayes 辨識
│  ├─ train.py             訓練
│  └─ evaluate.py          在 test set 上評估
│
├─ demo/                   Live Demo
│  ├─ server.py            本機伺服器
│  ├─ index.html           網頁介面
│  ├─ samples.json         準備好的 10 張草圖（來自 test set）
│  └─ demo_backup.webm     Demo 的錄影
│
├─ report/                 產生簡報的程式（pptxgenjs）
│  ├─ notes.txt            講稿，以 === 分頁
│  ├─ build.js             投影片內容與版面
│  ├─ figures.py           產生投影片用的圖
│  ├─ finalize.py          設定主題色與中文字型
│  ├─ make.py              一次完成以上步驟
│  ├─ icons.json           結論頁的小圖示
│  └─ img/                 產生的圖片
│
├─ data/raw/               Quick, Draw! 原始資料（五個類別）
├─ models/                 main.pt 是主模型，judge.pt 是評估用的裁判 CNN
├─ results/                訓練紀錄與評估數字
├─ tests/test_model.py     模型正確性檢查
├─ start_demo.bat          Windows 一鍵啟動 Demo
├─ requirements.txt        Python 套件
└─ LICENSE                 MIT License
```

## 從頭重現

```powershell
.venv\Scripts\python.exe -m tests.test_model                         # 檢查模型是否正確
.venv\Scripts\python.exe -m sketch.train --name main --steps 10000   # 訓練，輸出 models/main.pt
.venv\Scripts\python.exe -m sketch.evaluate judge                    # 訓練裁判 CNN
.venv\Scripts\python.exe -m sketch.evaluate lik                      # 猜圖正確率
.venv\Scripts\python.exe -m sketch.evaluate gen                      # 生成品質，需要先跑過 judge
```

重新產生簡報需要 Node.js。第一次使用前，先在 `report/` 執行 `npm install`，之後執行下面的指令，簡報會輸出到 `report/期末報告_自動產生.pptx`。加上 `--figures` 會重畫所有圖片，這一步需要先跑過 `sketch.evaluate gen`。

```powershell
.venv\Scripts\python.exe -m report.make --figures
```

## 授權

本專案的程式碼以 [MIT License](LICENSE) 授權。`data/raw/` 裡的 Quick, Draw! 資料不適用 MIT License，它屬於 Google，授權是 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，使用時需要標示出處。

## 參考文獻

- Ha & Eck (2017). [A Neural Representation of Sketch Drawings](https://arxiv.org/abs/1704.03477).
- Tiwari, Biswas & Lladós (2024). [SketchGPT: Autoregressive Modeling for Sketch Generation and Recognition](https://arxiv.org/abs/2405.03099).
- Ho & Salimans (2022). [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
- Sanchez et al. (2024). [Stay on Topic with Classifier-Free Guidance](https://arxiv.org/abs/2306.17806).
