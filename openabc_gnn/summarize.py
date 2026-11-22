"""Aggregate OpenABC-D benchmark results into a Markdown summary.

Reads every ``<results-dir>/*.json`` written by :mod:`train` (one file per
split x model x seed), aggregates over seeds, and writes
``<results-dir>/summary.md``.

All numbers are in the *per-design normalized target* space: the target is the
final AIG node count after a synthesis recipe, normalized with the mean/std of
that same design's 1500 recipe outcomes.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

MODEL_ORDER = ["gcn", "sage", "gat", "mlp"]
SPLIT_ORDER = ["set1", "set2"]

# --------------------------------------------------------------------------- #
# Reference numbers copied from the official OpenABC-D README
# (https://github.com/NYU-MLDA/OpenABC).  They are NOT produced by this code;
# they are printed as a static comparison block only.
#   Case-I  == our split "set1" (new recipes on seen designs)
#   Case-II == our split "set2" (unseen designs)
# NetV1 / NetV2 / NetV3 are the paper's three GNN variants; the numbers are
# test MSE on the same normalized target ('nodes'), reported as mean +- std
# over their seeds.
# --------------------------------------------------------------------------- #
REFERENCE_CASE1 = {
    "NetV1": (0.648, 0.05),
    "NetV2": (0.815, 0.02),
    "NetV3": (0.579, 0.02),
}
REFERENCE_CASE2 = {
    "NetV1": (10.59, 2.78),
    "NetV2": (1.236, 0.15),
    "NetV3": (1.470, 0.14),
}


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize OpenABC-D run results.")
    parser.add_argument("--results-dir", default="results", help="directory holding *.json runs")
    return parser.parse_args(argv)


def load_runs(results_dir: Path) -> Tuple[Dict[Tuple[str, str], List[dict]], List[str]]:
    """Group run records by ``(split, model)``; also return skipped-file notes."""
    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    notes: List[str] = []
    for path in sorted(glob.glob(str(results_dir / "*.json"))):
        name = Path(path).name
        try:
            with open(path, "r", encoding="utf-8") as handle:
                record = json.load(handle)
            split = str(record["split"])
            model = str(record["model"])
            required = ("seed", "test_mse", "test_mae", "test_r2", "null_baseline_mse")
            missing = [key for key in required if key not in record]
            if missing:
                raise KeyError(f"missing keys {missing}")
        except Exception as exc:  # noqa: BLE001 - a broken file must not kill the summary
            notes.append(f"`{name}` skipped ({type(exc).__name__}: {exc})")
            continue
        grouped[(split, model)].append(record)
    return grouped, notes


def mean_std(values: List[float]) -> Tuple[float, float]:
    """Population mean and sample standard deviation (0.0 for a single seed)."""
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.fmean(values)), float(statistics.stdev(values))


def fmt(value: float, digits: int = 3) -> str:
    return "n/a" if value != value else f"{value:.{digits}f}"  # NaN check


def fmt_pm(mean: float, std: float, digits: int = 3) -> str:
    if mean != mean:
        return "n/a"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def build_table(grouped: Dict[Tuple[str, str], List[dict]]) -> Tuple[List[str], List[str]]:
    """Return the results table lines and the list of missing (split, model) pairs."""
    lines = [
        "| Model | Split | Seeds | Test MSE (mean ± std) | Test MAE | Test R² | Mean time (s) | Device |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    missing: List[str] = []
    for split in SPLIT_ORDER:
        for model in MODEL_ORDER:
            runs = grouped.get((split, model), [])
            if not runs:
                missing.append(f"{split}/{model}")
                lines.append(f"| {model} | {split} | 0 | n/a | n/a | n/a | n/a | n/a |")
                continue
            mse_mean, mse_std = mean_std([float(r["test_mse"]) for r in runs])
            mae_mean, _ = mean_std([float(r["test_mae"]) for r in runs])
            r2_mean, _ = mean_std([float(r["test_r2"]) for r in runs])
            time_mean, _ = mean_std([float(r.get("elapsed_sec", float("nan"))) for r in runs])
            devices = sorted({str(r.get("device", "?")) for r in runs})
            lines.append(
                f"| {model} | {split} | {len(runs)} | {fmt_pm(mse_mean, mse_std)} "
                f"| {fmt(mae_mean)} | {fmt(r2_mean)} | {fmt(time_mean, 1)} "
                f"| {', '.join(devices)} |"
            )
    return lines, missing


def build_null_lines(grouped: Dict[Tuple[str, str], List[dict]]) -> List[str]:
    """Null-baseline (always predict the design mean) MSE per split."""
    lines: List[str] = []
    for split in SPLIT_ORDER:
        values = [
            float(r["null_baseline_mse"])
            for (sp, _model), runs in grouped.items()
            if sp == split
            for r in runs
        ]
        if not values:
            lines.append(f"- **{split}**: null baseline n/a (no runs)")
            continue
        mean, std = mean_std(values)
        lines.append(f"- **{split}**: null baseline MSE = {fmt_pm(mean, std)}")
    return lines


def build_reference_lines() -> List[str]:
    """Static block with the official OpenABC-D numbers (see module docstring)."""
    lines = [
        "| Reference network | Split | Test MSE (paper) |",
        "| --- | --- | --- |",
    ]
    for split, table in (("set1", REFERENCE_CASE1), ("set2", REFERENCE_CASE2)):
        for network, (mean, std) in table.items():
            lines.append(f"| {network} | {split} | {mean:.3f} ± {std:.2f} |")
    return lines


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        print(f"[summarize] results directory not found: {results_dir}", file=sys.stderr)
        return 1

    grouped, notes = load_runs(results_dir)
    table_lines, missing = build_table(grouped)
    null_lines = build_null_lines(grouped)
    reference_lines = build_reference_lines()

    document: List[str] = [
        "# OpenABC-D QoR prediction — results summary",
        "",
        "Graph-level regression of the final AIG node count after a 20-step "
        "synthesis recipe, with per-design target normalization "
        "(mean/std over all 1500 recipes of the design).",
        "",
        "## Our runs",
        "",
        *table_lines,
        "",
        "## Null baseline (predict the per-design mean, i.e. 0.0 after normalization)",
        "",
        *null_lines,
        "",
        "## Reference numbers (static, from the official OpenABC-D README)",
        "",
        "<!-- Hardcoded from https://github.com/NYU-MLDA/OpenABC; not produced by this repo. -->",
        "<!-- Case-I corresponds to our `set1`, Case-II to our `set2`. -->",
        "",
        *reference_lines,
        "",
        "## Footnote",
        "",
        "- All numbers are MSE / MAE / R² on the normalized target `nodes` "
        "(final AIG node count) using the same per-design normalization protocol "
        "as the official code (`computeMeanAndVarianceOfTargets` + "
        "`addNormalizedTargets`).",
        "- The `mlp` row is a no-graph control: it predicts from the synthesis "
        "recipe alone.",
        "- The reference rows are the paper's NetV1/NetV2/NetV3 GNN variants; our "
        "rows are GCN/SAGE/GAT/MLP runs with a different architecture and "
        "training schedule, so they are not a like-for-like reproduction.",
    ]

    if missing:
        document += [
            "",
            "## Missing or incomplete runs",
            "",
            *[f"- `{item}`: no result JSON found" for item in missing],
        ]
    if notes:
        document += [
            "",
            "## Skipped files",
            "",
            *[f"- {note}" for note in notes],
        ]

    out_path = results_dir / "summary.md"
    out_path.write_text("\n".join(document) + "\n", encoding="utf-8")
    print("\n".join(document))
    print(f"\n[summarize] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
