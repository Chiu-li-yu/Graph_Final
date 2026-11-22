"""Strict formal summary: current protocol, all 24 runs, seeds 1/2/3, no smoke.

Historical paper figures are context only, not a reproduction or a leaderboard.
Use a new result directory for each sweep; legacy/incomplete experiments cannot
silently contribute to a formal comparison.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from protocol import MODELS, SPLITS, SEEDS, NORMALIZATION, OPTIMIZATION, PROTOCOL_VERSION


def load_runs(results_dir: Path) -> dict:
    grouped = defaultdict(list)
    manifests = {}
    common = None
    for path in sorted(results_dir.glob("*.json")):
        try:
            record = json.loads(path.read_text())
            key = (record["split"], record["model"])
            if key[0] not in SPLITS or key[1] not in MODELS:
                raise ValueError("unknown split/model")
            if type(record["seed"]) is not int or record["seed"] not in SEEDS:
                raise ValueError("expected seed 1, 2 or 3")
            if record["protocol_version"] != PROTOCOL_VERSION:
                raise ValueError("legacy or different protocol")
            if record["normalization"] != NORMALIZATION or record["optimization"] != OPTIMIZATION:
                raise ValueError("different target normalization or optimizer update policy")
            if record["smoke"] is not False or "smoke_limit" in record["manifest"]:
                raise ValueError("smoke results cannot be summarized as formal experiments")
            for name in ("test_mse", "test_mae", "test_r2", "null_baseline_mse", "elapsed_sec", "val_mse"):
                if not math.isfinite(record[name]):
                    raise ValueError(f"non-finite {name}")
            manifest_hash = hashlib.sha256(json.dumps(record["manifest"], sort_keys=True).encode()).hexdigest()
            if manifest_hash != record["manifest_sha256"]:
                raise ValueError("manifest hash mismatch")
            if record["manifest"]["protocol_version"] != PROTOCOL_VERSION or record["manifest"]["split"] != key[0]:
                raise ValueError("manifest protocol/split mismatch")
            if key[0] in manifests and manifests[key[0]] != manifest_hash:
                raise ValueError("different validation groups/data within the same split")
            manifests[key[0]] = manifest_hash
            # Model type/seed/outdir differ by design; shared schedule and code must agree.
            config = {k: v for k, v in record["config"].items() if k not in ("split", "model", "seed", "outdir")}
            signature = (config, record["source_sha256"], record["graph_cache_sha256"], record["versions"], record["device"])
            if common is not None and signature != common:
                raise ValueError("mixed code, environment, device or baseline training settings")
            common = signature
            for artifact in ("checkpoint", "predictions"):
                relative = Path(record[artifact])
                if relative.is_absolute() or relative.name != str(relative) or not (results_dir / relative).is_file():
                    raise ValueError(f"missing or invalid {artifact} artifact")
            grouped[key].append(record)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    for split in SPLITS:
        for model in MODELS:
            seeds = sorted(r["seed"] for r in grouped[(split, model)])
            if seeds != list(SEEDS):
                raise ValueError(f"{split}/{model}: need exactly seeds {list(SEEDS)}, found {seeds}")
    return grouped


def mean_std(values):
    return statistics.fmean(values), statistics.stdev(values)


def build_document(grouped: dict) -> str:
    lines = [
        "# OpenABC-D 專題共同基線結果", "",
        f"協議：`{PROTOCOL_VERSION}`。數值皆在每電路全 1500 筆答案正規化後的空間。",
        "全答案平均值與標準差包含保留答案資訊；本表不是新電路原始頂點數的部署評估。", "",
        "| 模型 | 切分 | 種子數 | Test MSE（平均 ± 標準差） | 最差種子 MSE | Test MAE | Test R² | 平均秒數 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for split in SPLITS:
        for model in MODELS:
            runs = grouped[(split, model)]
            mean, std = mean_std([r["test_mse"] for r in runs])
            worst = max(runs, key=lambda r: r["test_mse"])
            lines.append(f"| {model} | {split} | 3 | {mean:.4f} ± {std:.4f} | "
                         f"{worst['test_mse']:.4f}（seed {worst['seed']}） | "
                         f"{statistics.fmean(r['test_mae'] for r in runs):.4f} | "
                         f"{statistics.fmean(r['test_r2'] for r in runs):.4f} | "
                         f"{statistics.fmean(r['elapsed_sec'] for r in runs):.1f} |")
    lines += ["", "## 零分數參考", "", "恆預測正規化分數 0，相當於使用該電路全部答案的平均值。"]
    for split in SPLITS:
        values = [r["null_baseline_mse"] for model in MODELS for r in grouped[(split, model)]]
        if max(values) - min(values) > 1e-8:
            raise ValueError(f"{split}: inconsistent zero-score reference; check test data")
        lines.append(f"- {split}：MSE = {values[0]:.4f}")
    lines += ["", "## 歷史文獻參考", "",
              "官方 README 的 Case-I 最佳值為 NetV3 0.579 ± 0.02；Case-II 為 NetV2 1.236 ± 0.15。",
              "來源：[OpenABC 官方結果](https://github.com/NYU-MLDA/OpenABC#readme)。",
              "這些是既有執行結果。本專題的驗證切分、模型、訓練排程與資料涵蓋可能不同，不作公平排名或超越論文的認定。", "",
              "## 重現資訊", "",
              "各 JSON 保存參數、套件版本、來源雜湊、Git 版本、切分 manifest 與圖快取雜湊；",
              "對應 `.best.pt` 為驗證分數選出的最佳權重，`.predictions.csv` 保留測試預測。",
              "每電路誤差在 JSON 的 `per_design`；標準差使用三個種子的樣本標準差。",
              "模型與超參數先依驗證集決定；測試集僅用於最後評估。", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args(argv)
    directory = Path(args.results_dir)
    try:
        document = build_document(load_runs(directory))
    except ValueError as exc:
        print(f"[summarize] refused: {exc}", file=sys.stderr)
        return 1
    (directory / "summary.md").write_text(document)
    print(document)
    print(f"[summarize] wrote {directory / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
