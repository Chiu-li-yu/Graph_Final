# v1.1.3 驗證紀錄

2026-11-22。本版在說明書第一頁 AIG 定義下加入可重現圖例。

- 圖中 a、b 為輸入，AND 為雙輸入閘，y 為輸出；b 的虛線連線以 NOT 標出反相。圖說定義 0／1 互換及 AND 的輸出條件。
- 圖形由 `figures/aig-example.gr.json` 經 graphrender 自動排版產生向量 PDF；圖形檢查 pass，score 100，邊交叉與標籤重疊皆為 0。
- `python docs/build_spec.py` 會重新產生圖例再建置說明書；PDF audit 保存圖形來源與輸出的 SHA-256。
- PDF 共 7 頁，最小文字約 14.39 pt；嵌入圖例的所有標籤約 15.03 pt，可在最終 PDF 擷取。字型符合設定，audit issues 為空。
- 已目視第一頁及第二頁，確認圖文語意一致、圖例與正文無重疊或裁切、前後銜接正常。
- 文件測試通過（1 passed），包含新增圖形來源／輸出與檢查報告的雜湊一致性；`git diff --check` 通過。
- 學生 TODO、資料、模型與訓練流程均未修改。
