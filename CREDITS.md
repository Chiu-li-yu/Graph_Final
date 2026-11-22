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
- 資料格式與切分協議依 OpenABC-D 論文；官方上游原始碼（github.com/NYU-MLDA/OpenABC）
  未包含於本打包，僅供參考。

## 後續工作參考

- ABC-RL：<https://arxiv.org/abs/2401.12205>
