# 期末專題 Starter Kit：GNN 預測晶片邏輯合成流程品質

圖形理論期末專題，版本 **v1.1.10**，共同評估協議 **`course-v1.1`**。
給定一個電路的完整初始 AIG（And-Inverter Graph）與一條 20 步合成流程（recipe，操作代碼 0–6），
預測合成後最終 AIG 頂點數的**每電路正規化分數**，比較 GCN、GraphSAGE、GAT 與只看流程的 MLP。

先閱讀 [專題說明書](docs/graph-final-project-readme.pdf)；資料來源見 [CREDITS.md](CREDITS.md)。
學生需要完成的模型、`train_epoch()`、`evaluate()` 仍保留 `TODO(學生)`，目前直接訓練會拋出 `NotImplementedError`。

## 任務與正規化的適用範圍

邏輯合成把電路的功能描述轉為邏輯閘與訊號路徑；本專題已提供初始 AIG，合成流程是依序執行 20 個結構調整操作，嘗試減少頂點數，且相同輸入必須保持相同輸出。
電路由邏輯閘與傳送訊號的路徑構成，AIG 是它的圖表示。連線表示訊號傳送的路徑，在圖中畫成有向邊（箭頭線），由訊號來源指向接收端。每個 AND 閘是圖中的一個內部頂點；輸入端與輸出端則是邊界上的端點頂點，也屬於同一張 AIG，分別接收外部訊號與送出運算結果。反相屬性屬於各條連線，同一個輸入可以在不同分支提供原值 b 與反相值 NOT b；反相將 0、1 互換，不改變訊號流向。
同一個電路的 1500 條候選流程都從相同的初始圖各自執行，各有自己的最終頂點數；模型每筆資料是一張完整電路圖搭配一條流程。

每個電路有 1500 條流程的結果。令 y 為某條流程合成後的頂點數、μ 與 σ 分別為**該電路全部 1500 筆答案**的平均值與標準差，目標分數為 `(y - μ) / σ`；σ 為 0 時以 1 為除數。
標準差採母體定義（`ddof=0`），延續歷史基準的目標轉換。

這項轉換使用驗證／測試答案的分布資訊，是本任務明定的歷史基準假設；這些統計不作模型輸入，也不得再用測試答案選模型。
全新電路在實際預測時通常沒有 μ 與 σ，因此本任務**不等於可部署的原始頂點數預測**；將分數轉回頂點數也需要 μ 與 σ。
恆預測分數 0 的 null baseline 是「已知完整答案分布」的平均值參考，不是可直接部署的新電路基線。

## 固定切分與資料使用規則

官方 train/test CSV 保持原樣。從官方訓練資料再切驗證集，使用固定的 NumPy `RandomState(2026)`，不隨模型種子改變。
對排序後的群組清單作 permutation，取前面指定數量為驗證群組；程式會保存實際群組與來源檔案 SHA-256。

| 情境 | 實際訓練資料 | 驗證資料 | 最後測試資料 |
| --- | --- | --- | --- |
| set1：已見電路的新流程 | 27 個電路 × 900 條流程＝24,300 筆 | 從流程 ID 0–999 保留 100 個 ID，27 × 100＝2,700 筆 | 官方流程 ID 1000–1499，27 × 500＝13,500 筆 |
| set2：未見電路 | 官方 18 個訓練電路中使用 14 個，14 × 1500＝21,000 筆 | 從官方訓練電路保留 4 個（20% 向上取整），4 × 1500＝6,000 筆 | 官方另外 9 個電路，9 × 1500＝13,500 筆 |

- set1 的訓練、驗證、測試流程 ID 互斥；set2 的三組電路互斥。
- 訓練標籤僅用於訓練損失與梯度；驗證標籤用於選超參數與提早停止；測試標籤只供最終評估。
- set2 訓練不能看驗證／測試電路的結構與特徵，屬 inductive 設定。set1 允許三組共用初始電路圖，保留的是流程答案。
- 管線傳給 `train_epoch()` 的 `store` 只有訓練電路。不得自行重新載入保留電路，或讓其影響 BatchNorm 統計。
- 驗證／測試使用 `model.eval()` 與 `no_grad`，只編碼當次資料集合涉及的電路。
- 不可修改官方 CSV、驗證群組、目標轉換、指標或正式種子 1、2、3。

實際切分摘要與來源雜湊見 [protocol_manifest.json](docs/protocol_manifest.json)。
v1.0.0 的逐列驗證、訓練圖使用範圍與更新頻率不同，舊成績不能混入新版比較。

## 模型與學生實作範圍

搜尋 `TODO(學生)`：

1. `openabc_gnn/models.py`：`_make_conv`、`GraphEncoder`、`RecipeEncoder`、`HeadMLP`、`GraphQoRModel`、`RecipeOnlyMLP`。`NodeEncoder` 是已完成的範例。
2. `openabc_gnn/train.py`：`train_epoch()`、`evaluate()`。

| 共同基線元件 | 固定設計 |
| --- | --- |
| 圖輸入 | `node_type`、`ninv`、`edge_index` |
| 圖編碼器 | 3 層 GCN／SAGE／GAT，維度 64；每層接 BatchNorm，前兩層接 ReLU |
| GAT | 4 個 attention heads，`concat=False` |
| 圖彙整 | 串接 mean 與 max pooling，輸出 128 維 |
| 流程編碼器 | 每步 32 維 embedding，依原順序攤平 20 步，再投影至 128 維並接 ReLU |
| 預測器 | 串接圖與流程表示 → 128 維 MLP → 分數；Dropout 0.1 |
| 無圖 MLP | 同一流程編碼器＋回歸 head，只看流程 |

這是**課程共同基線**，不是官方 NetV1／NetV2／NetV3 的精確重現。
先完成固定架構，延伸模型可調整架構與特徵，但須保留呼叫介面、評估規則，另存實驗並完整記錄變更。

### 訓練契約：四種模型都每個 epoch 更新一次

- GNN 透過已提供的 `encode_split_designs(model, store, data, data.train_design, device, n_chunks, with_grad=True)` 編碼訓練圖一次。
- 回傳值的列索引仍是 `data.designs` 的全域電路索引；未參與的列只是零值位置，不代表已編碼那些圖。這個映射保留梯度。
- 以 `BATCH_SIZE=2048` 計算流程 minibatch 的 MSE，乘上「該 batch 樣本數／全部訓練樣本數」後加總。
- **GNN 與無圖 MLP 都只在 epoch 結束做一次 backward 與 Adam step**。不可在每個 minibatch 更新 MLP；管線會檢查 optimizer step 次數。
- 不可 detach 圖表示，否則圖編碼器不會學習。使用 `torch.randperm` 決定順序。
- `evaluate()` 使用同一 helper，但傳入當次的 `design_idx`、`with_grad=False`；先切到 eval 模式。

同一電路的 1500 條流程共用初始圖，避免每個樣本重算 GNN 有助降低重複運算。
`--graph-chunks` 預設 2；它切分 forward，但所有訓練計算圖仍保留到 backward，**不保證降低整個 epoch 的峰值記憶體**。
改變 chunks 也會改變 BatchNorm 的分組，必須記錄並在共同基線保持一致。

## 環境與執行

Python ≥ 3.10；正式共同基線預設 CPU。macOS MPS 有相容性與非決定性風險，正式比較使用相同 CPU 環境。
依賴下限見 `requirements.txt`；本版以 macOS arm64、Python 3.11 驗證過的精確套件版本見 `requirements-validated.txt`；其他平台請由依賴下限解析相容版本。

```bash
# 在專案根目錄
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 先檢查已提供的資料與協議，不需要完成學生 TODO
python openabc_gnn/check_data.py

# 以下必須先完成學生 TODO；除錯限制會被記錄，不能作正式成績
cd openabc_gnn
OPENABC_SMOKE_LIMIT=2000 python train.py --split set1 --model mlp \
  --seed 1 --epochs 2 --device cpu --outdir results/smoke-mlp

# 單一正式執行，使用新目錄
python train.py --split set1 --model gcn --seed 1 --device cpu \
  --epochs 80 --patience 20 --eval-every 2 --outdir results/single-baseline

# 4 模型 × 2 切分 × 3 種子；先以 PARALLEL=1 確認記憶體足夠
DEVICE=cpu PARALLEL=1 ./run_all.sh
```

批次腳本會建立 `results/run-時間-程序編號/` 並印出路徑；任一工作失敗會回傳非零，不產生正式摘要。
可用 `PYTHON` 指定 Python 執行檔，`RESULTS_DIR` 指定**尚不存在**的目錄。
`DEVICE`、`EPOCHS`、`PATIENCE`、`EVAL_EVERY`、`PARALLEL` 可設定；各模型應維持相同共同基線排程。
不再保證舊版的執行時間，實際時間與記憶體取決於電腦與實作。

```bash
# 將下方路徑換成實際完整批次目錄
python summarize.py --results-dir results/run-實際目錄
```

正式彙總要求全部 24 份 JSON、每組恰有種子 1／2／3，且無 smoke、不同協議、切分、程式來源、套件環境或共同訓練設定混用。
單次與延伸實驗可查看自己的 JSON，不要把不同設定湊成一份共同基線表。

## 輸出與評估

每次執行保存：

- `setX_MODEL_seedN.json`：MSE／MAE／R 平方、驗證選出的 epoch、每電路指標、參數、套件版本、Git 版本與是否有未提交修改、程式與資料雜湊、完整切分 manifest、smoke 狀態。
- `.best.pt`：依驗證分數選出的權重與重現資訊。
- `.predictions.csv`：每筆測試的電路、流程 ID、正規化答案與預測。
- `summary.md`：完整批次的平均值、樣本標準差及最差種子的 MSE；日誌在 `logs/`。

共同主指標是測試集合上的正規化 MSE，並回報 MAE、R 平方與每電路誤差。
跨模型用同一切分與相同搜尋預算；先依驗證結果決定模型，再評估測試集，不能反覆看測試分數調整。

官方 README 的歷史最佳 MSE 為 Case-I：0.579 ± 0.02，Case-II：1.236 ± 0.15。
這些是歷史執行結果；本專題的驗證方式、架構、排程及資料涵蓋可能不同，**不據此認定公平超越論文**。
評分重點為實作正確、比較公平、分析有據與可重現，不要求勝過歷史分數。

## 選做延伸

- **電路統計＋流程 MLP**：使用預測當時可取得的初始頂點數、邊數、頂點類型比例、度數統計等，再與 GNN 比較，進一步分辨電路統計與連線結構的價值。任何特徵轉換只用訓練資料擬合。
- **可部署的目標**：例如最終／初始頂點數比例，或只由訓練答案決定的尺度。另存新協議、獨立報告；不能與歷史正規化 MSE 直接比較。
- **V3：未見電路—流程配對**：電路與流程個別可已見於訓練，但測試的是沒出現過的組合。自行保存配對切分及驗證規則；目前 CLI 與批次腳本只支援 set1／set2。這不等於「電路與流程都全新」。

## 資料內容與重建

`openabc_data/` 約 47 MB，包含 27 張初始圖（981,199 個頂點，最大 139,719 個）、
`design_graphs.pt`、`synthID2Vec.pickle`、QoR 統計與官方切分 CSV。
有 40,500 個電路—流程配對，但只有 27 張不同的初始圖，不能視為 40,500 個獨立電路。

`node_type` 為 PI／AND／PO 類別；`ninv` 是入邊中反相訊號的個數（0／1／2）。
本版快取與模型**沒有載入每條邊的反相旗標**，僅保留上述兩項頂點屬性與原有 `edge_index`。
因此模型使用的是簡化的電路表示。類別屬性是輸入，`NodeEncoder` 透過學得的權重產生表示。

從零重建：在 `openabc_gnn/` 執行 `python download_data.py`，再 `python prepare_data.py`。
下載器以 HTTP Range 從 Zenodo 選取所需子集；已附快取時不必下載。
未執行特徵正規化，沒有額外的上游程式碼或論文 PDF 目錄。

## 維護者驗證與說明書建置

```bash
# 在專案根目錄，學生未實作 TODO 時也能執行
pip install -r requirements-dev.txt
python -m pytest -q
python openabc_gnn/check_data.py --output docs/protocol_manifest.json
python docs/build_spec.py
```

說明書來源在 `docs/graph-final-project-readme.tex`，字型與最低字級在 `docs/summary.json`；
建置需要 XeLaTeX 與指定字型。AIG 圖例使用 imagegen 生成的 `docs/figures/aig-example-imagegen.png`，提示詞與檢查紀錄保存在同目錄；重建文件時嵌入這張影像。PDF 以 course creator `scripts/export_pdf.py` 的 `audit_pdf()` 驗證實際字型，圖片內文字另以最終顯示尺寸目視檢查。
`COURSE_CREATOR_SKILL` 可指定 skill 路徑。字型檢查報告為 `docs/graph-final-project-readme.pdf.audit.json`。
測試只驗證提供的協議與管線，不能取代學生對模型與訓練實作的測試。

## 繳交

3–4 人一組，專題佔學期 40%。**由組長於 2026/12/23（三）19:00 前，統一於新雲端數位學習平台上傳書面報告、程式碼與小組名單 TXT 檔**。
名單檔建議命名為 `group_members.txt`，列出組別編號、組長姓名及全體成員學號與姓名。
展示為 **12/24（四）與 12/31（四）**。

專題配分為 **程式實作 20 分、書面報告 20 分、展示與問答 60 分**，總分 100 分。
完整格式與 AI 使用規定見專題說明書。
