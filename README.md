# 期末專題 Starter Kit：GNN 應用於晶片邏輯合成 — OpenABC-D QoR 預測

圖形理論（Graph Theory）期末專題作業包。給定電路的**初始 AIG**（And-Inverter Graph）
與一條 **20 步合成流程**（recipe，op code 0–6），預測合成後的**最終 AIG 節點數**
（per-design 正規化）。你要在本骨架上完成 GCN / GraphSAGE / GAT 三種 GNN 與
「無圖 MLP」對照組，進行基線比較，並挑戰超越 OpenABC-D 論文的官方基線
（任務變體 V1/V2/V3 的靶子值見說明書）。

題目、任務變體、評分規定見 `docs/graph-final-project-readme.pdf`；
資料來源與授權見 `CREDITS.md`。

## 目錄結構

    .
    ├── README.md                     # 本檔
    ├── CREDITS.md                    # 資料來源、授權、骨架範圍
    ├── requirements.txt
    ├── docs/
    │   └── graph-final-project-readme.pdf   # 專題說明書（含評分與時程）
    ├── openabc_gnn/                  # 作業骨架
    │   ├── download_data.py          # 已給：從 Zenodo 選擇性下載所需子集（~60 MB）
    │   ├── prepare_data.py           # 已給：抽取初始 AIG → design_graphs.pt（含完整性檢查）
    │   ├── models.py                 # TODO：你要實作所有模型
    │   ├── train.py                  # TODO：train_epoch() 與 evaluate()；其餘已給
    │   ├── run_all.sh                # 已給：4 模型 × 2 切分 × 3 種子 = 24 條掃描
    │   ├── summarize.py              # 已給：彙總 results/*.json → results/summary.md
    │   └── results/                  # 你跑出來的結果（JSON + summary.md）
    └── openabc_data/                 # 最小資料集（~45 MB，可直接訓練）

## 你要實作什麼

搜尋程式碼裡的 `TODO(學生)` 即可找到所有標的：

1. `models.py`：`_make_conv`、`GraphEncoder`、`RecipeEncoder`、`HeadMLP`、
   `GraphQoRModel`、`RecipeOnlyMLP`（`NodeEncoder` 已完成，當作範例）。
2. `train.py`：`train_epoch()`（一個 epoch 的訓練迴圈）與 `evaluate()`
   （整個 split 的推論）。

每個 stub 的 docstring 都寫明輸入、輸出與架構要求（層數、pooling、維度、
兩段式 API），照契約實作即可直接使用 `run_all.sh`。

**公平性規則（不得修改）**：資料切分（set1/set2 官方 CSV）、per-design 正規化
（該設計全 1500 條流程的 mean/std）、目標變數（numNodes）、驗證集切法、
指標定義（Test MSE / MAE / R²、null baseline）、種子（1、2、3）。
以上屬共同評估協議；模型架構、特徵、超參數與訓練排程才是你的改進空間。

## 建議實作順序

```bash
cd openabc_gnn
# 0. 環境
pip install -r ../requirements.txt

# 1. 先做 RecipeOnlyMLP + train_epoch 的 mlp 分支，用煙霧測試跑通端到端：
OPENABC_SMOKE_LIMIT=2000 python3 train.py --split set1 --model mlp --seed 1 --device cpu

# 2. GraphEncoder + GCN → 跑通單條（CPU 約 3 分鐘）：
python3 train.py --split set1 --model gcn --seed 1 --device cpu

# 3. 其餘模型與 evaluate()，最後完整掃描（CPU 三路並行約 1.5–4 小時）：
DEVICE=cpu PARALLEL=3 ./run_all.sh   # 彙總表 → results/summary.md
```

## 環境需求

- Python ≥ 3.10；`pip install -r requirements.txt`
- 計算裝置：**CPU**。macOS MPS 會觸發 PyTorch Metal `AcceleratorError`
  （已知問題），正式數字請用 `--device cpu`。

## 資料

`openabc_data/` 內含可直接訓練的最小子集：

- `design_graphs.pt` — 27 個電路的初始 AIG（已抽取並快取）
- `root/OPENABC2_DATASET/synthesisStatistics.pickle` — QoR 標籤
  （每設計 × 1500 條流程的 [numNodes, depth, misc, area, delay]）
- `root/OPENABC2_DATASET/{train,test}_data_set{1,2}.csv` — 官方 V1/V2 切分
- `synthID2Vec.pickle` — 1500 條流程的 op code 查表

從零重建（需網路）：`python3 download_data.py` 會從 Zenodo
（DOI `10.5281/zenodo.6399454`）以 HTTP Range 只下載約 60 MB 的所需子集；
`design_graphs.pt` 缺失時 `train.py` 會自動從 `processed/*_syn0_step0.pt.zip` 重建。

## 重現性

- 所有亂數以 `--seed` 固定（正式掃描用 1、2、3），資料順序完全由種子決定。
- 訓練協議：`--epochs 80 --patience 20 --eval-every 2`（`run_all.sh` 預設）。
- `OPENABC_SMOKE_LIMIT` 僅供除錯（限縮訓練樣本），正式 run 不要設。
- 提示：80 epochs 下 val 曲線通常尚未收斂，延長訓練是合法的「訓練排程調整」，
  改動內容記得寫進書面報告（含 AI 工具使用揭露）。

## 繳交

把整個資料夾（含你實作的程式碼與 `results/`）依課程規定於 2026/12/23（三）
19:00 前繳交；書面報告與展示規定見 `docs/graph-final-project-readme.pdf`。
