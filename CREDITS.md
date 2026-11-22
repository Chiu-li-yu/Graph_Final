# 來源與授權

## 資料集

- **OpenABC-D** — Chowdhury, Tan, Karri, Garg. "OpenABC-D: A Large-Scale Dataset
  For Machine Learning Guided Integrated Circuit Synthesis." arXiv:2110.11292, 2021.
  - 論文：<https://arxiv.org/abs/2110.11292>
  - 資料：Zenodo, DOI `10.5281/zenodo.6399454`（授權依該紀錄標示）
  - 官方程式碼：<https://github.com/NYU-MLDA/OpenABC>
- 本打包僅重新散布任務所需子集（27 個電路的初始 AIG、標籤統計、官方切分 CSV），
  內容未經修改；`openabc_data/root/OPENABC2_DATASET/` 下的檔案與官方釋出一致。

## 程式碼

- `openabc_gnn/` 作業骨架由課程提供：資料選擇性下載（`download_data.py`）、
  圖快取與完整性檢查（`prepare_data.py`）、資料切分與 per-design 正規化、
  評估指標與彙總（`summarize.py`）、掃描腳本（`run_all.sh`）。
- `models.py` 的模型與 `train.py` 的 `train_epoch()` / `evaluate()` 為學生實作標的；
  實作時可使用 PyTorch Geometric 等公開框架，引用第三方資源須標示來源。
- 資料格式與官方 train/test CSV 依 OpenABC-D 釋出；驗證群組由課程定義。
  官方上游原始碼（github.com/NYU-MLDA/OpenABC）
  未包含於本打包，僅供參考。

## 後續工作參考

- ABC-RL：<https://arxiv.org/abs/2401.12205>

## 課程修訂協議與表示限制（v1.1.0）

- 官方 CSV 與標籤統計保留原檔；驗證群組是課程另定的固定切分，見
  `docs/protocol_manifest.json`，不是官方提供的驗證檔。
- `design_graphs.pt` 是從原始 PyG 物件抽取的簡化快取，只含 `node_type`、
  `ninv`、`edge_index`；沒有逐邊反相旗標，不能描述成保留了完整邊屬性。
- 共同模型與訓練排程屬課程設計，並非官方 NetV1／NetV2／NetV3 的精確重現。
- 每電路全 1500 筆答案的正規化依歷史程式保留，使用保留答案的統計資訊；
  分數不等同實際部署時可取得尺度的原始節點數預測。
- V3「未見電路—流程配對」之意義依論文 §4.1；電路與流程個別可能在訓練出現。
  本版僅提供 set1／set2 的執行管線。
- BatchNorm 的訓練與評估統計行為依
  [PyTorch 文件](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html)。
