# 來源與授權

## 資料集

OpenABC-D — Chowdhury, Tan, Karri, Garg. “OpenABC-D: A Large-Scale Dataset For Machine Learning Guided Integrated Circuit Synthesis.” 2021.

- 論文：https://arxiv.org/abs/2110.11292
- 資料：Zenodo DOI `10.5281/zenodo.6399454`，授權依該紀錄標示。
- 官方程式碼：https://github.com/NYU-MLDA/OpenABC

本專題提供 27 個電路的初始 AIG、1500 組操作序列、標籤統計與切分資料。`openabc_data/root/OPENABC2_DATASET/` 保留官方檔案；`design_graphs.pt` 整理頂點屬性、連線與逐邊反相資訊。`splits/` 為課程固定切分的 CSV，驗證群組由課程定義。

圖邊保留官方的「接收端指向來源端」方向。每電路正規化使用該電路全部 1500 筆實際答案的平均值與母體標準差，延續資料集的目標換算。

## 資料工具與教材

`dataset_tools/` 由課程提供，包含資料讀取、固定切分、選擇性下載、圖資料整理、完整性檢查及 MSE 範例。模型與研究程式由學生自行設計；使用第三方程式、模型或資料時須標示來源與授權。

圖資料來源與逐邊反相資訊的核對紀錄見 `docs/verification/edge-data.json`。

後續研究參考：ABC-RL，https://arxiv.org/abs/2401.12205 。

## 官方資料擴充

允許學生由 OpenABC 原始儲存庫及其官方發布連結選用其他電路、初始／中間／最終圖、統計或紀錄。擴充資料另存，須記錄來源、版本、授權、樣本範圍、前處理與切分。隨附子集保留；資料工具只檢查此子集。
