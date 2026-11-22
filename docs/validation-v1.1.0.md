# v1.1.0 驗證紀錄

日期：2026-11-22。驗證對象為本版提供的資料、協議、工具與文件，未完成或替換學生實作題。

## 程式與資料

- `python -m pytest -q`：**23 passed**。涵蓋實際資料切分、固定驗證群組、正規化、smoke 標示、BatchNorm 的圖資訊隔離、全域索引與梯度、學生 TODO 保留、完整三種子彙總與錯誤拒絕、Bash 循序／平行成功與失敗路徑、最佳 checkpoint 恢復及輸出檔。
- `python openabc_gnn/check_data.py --output docs/protocol_manifest.json`：通過。27 張圖，共 981,199 個頂點；最大圖 139,719 個頂點；流程表為 1500 × 20，所有操作代碼介於 0–6。檢查類別範圍、邊端點、資料型別及切分，來源雜湊保存在 manifest。
- set1 訓練／驗證／測試：24,300／2,700／13,500 筆，流程 ID 互斥。
- set2 訓練／驗證／測試：21,000／6,000／13,500 筆，分別為 14／4／9 個互斥電路。
- 與 `v1.0.0` 比對 AST，`models.py` 的 12 個及 `train.py` 的 2 個原始 `NotImplementedError` 主體完整保留；提供的 `NodeEncoder` 計算未更改。
- 與 `v1.0.0` 比對，`openabc_data/` 所有資料檔案未修改。
- `python -m compileall -q openabc_gnn docs/build_spec.py tests`、`/bin/bash -n openabc_gnn/run_all.sh`、`git diff --check`：通過。

測試使用小型 probe 驗證提供的管線，沒有填入學生的模型或訓練／推論解答。**沒有執行或宣稱完成 24 次正式模型訓練，也沒有產生新的正式預測成績。**

## 文件與 PDF

- 說明書由版本控制內的 XeLaTeX 來源與建置工具產生。這是 A4 說明文件，沿用既有 XeLaTeX 形式；未建立或修改簡報。
- 以 course creator `scripts/export_pdf.py` 的 `audit_pdf()` 檢查實際 PDF，**7 頁、最小文字約 14.39 pt、issues 為空**。完整報告及來源／設定／PDF 雜湊見 `graph-final-project-readme.pdf.audit.json`。
- 實際字型為 Microsoft JhengHei Regular／Bold、Arial Regular／Bold 與 Menlo Regular，符合事先指定的字型；未把替代字型加入允許清單。
- 已逐頁目視 7 頁；檢查表格、頁尾、換行、指令空白、裁切與重疊。修正指令區塊後重新建置並再次目視該頁。
- README 與說明書同步切分、學生範圍、共同基線、更新頻率、歷史正規化限制、V3 定義、資料表示與輸出。保留分組、繳交及展示日期、評分比重、報告規格與 AI 使用規定。

## 驗證環境與限制

macOS arm64，Python 3.11；精確套件版本見 `requirements-validated.txt`。測試過程有 PyTorch JIT 與 PyMuPDF／SWIG 的棄用警告，沒有測試失敗。模型效能、正式訓練時間與記憶體需求，仍須在學生完成 TODO 後依實際實驗評估。
