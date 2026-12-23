"""Export part 2's results for the four recipe encoders to site/data/encoders.json (run from the repo root).

Usage: python exp3_encoder/export_site.py [--root results/exp3_encoder/planB_patience25]

All four encoders come from {root}/{enc}.csv (run_B.py, same settings as experiment 3:
patience 25, epoch cap 200, seeds 0-2), including MLP, experiment 3's original model rerun here,
so the four tabs are directly comparable. Each cell is the mean and sample sd over the 3 seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "data" / "encoders.json"

# run-CSV config name -> label on the site, in the site's row order
CONFIGS = {
    "BASE (inv, fwd, maxmean)": "base",
    "- inverter info": "remove inverter info",
    "direction=undirected": "direction=undirected",
    "direction=bidir": "direction=bidir",
    "pool=max": "pool=max",
    "pool=mean": "pool=mean",
    "pool=sum": "pool=sum",
    "REF recipe only (no graph)": "僅操作序列",
    "REF recipe + handcrafted feats": "操作序列加手工圖特徵",
}
ENCODERS = [("tf", "Transformer"), ("mlp", "MLP"), ("cnn", "CNN"), ("bag", "Bag")]
SETS = [("set1", "Set1（未見操作序列）"), ("set2", "Set2（未見電路）")]
METRICS = ["test_mse", "spearman", "gap10", "gap50"]
N_SEEDS = 3


def load_runs(enc: str, root: Path) -> pd.DataFrame:
    """Per-run rows (set, config, seed, metrics) for one encoder."""
    return pd.read_csv(root / f"{enc}.csv")


def summarize(runs: pd.DataFrame, enc: str) -> dict[str, list[dict[str, list[float]]]]:
    """{set: [ {metric: [mean, sd]} per config in site order ]}; fails if a cell is not fully run."""
    out = {}
    for s, _ in SETS:
        rows = []
        for cfg in CONFIGS:
            x = runs[(runs["set"] == s) & (runs["config"] == cfg)]
            if x.seed.nunique() != N_SEEDS:
                raise SystemExit(f"{enc} {s} {cfg}: {x.seed.nunique()} seeds, expected {N_SEEDS}")
            rows.append({m: [round(float(x[m].mean()), 6), round(float(x[m].std()), 6)] for m in METRICS})
        out[s] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/exp3_encoder/planB_patience25", help="run_B.py output directory")
    root = ROOT / ap.parse_args().root
    data = {
        "configs": list(CONFIGS.values()),
        "sets": [{"key": k, "name": n} for k, n in SETS],
        "encoders": [{"key": k, "name": n} for k, n in ENCODERS],
        "metrics": METRICS,
        "results": {k: summarize(load_runs(k, root), k) for k, _ in ENCODERS},
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
