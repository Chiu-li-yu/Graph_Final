"""Plan B summary (run from the repo root).

Usage:
  python exp3_encoder/analyze_B.py                     # plan B as first run (patience 10, 7 GCN configs)
  python exp3_encoder/analyze_B.py --root results/exp3_encoder/planB_patience25 --patience 25

Reads {root}/{enc}.csv and {root}/pred/*.npy and writes tables to {root}/summary/:

  run_level.csv      mean/sd over seeds of the logged metrics per (set, encoder, config), plus
                     the number of early-stop collapse runs (see below)
  anova.csv          two-way ANOVA spearman ~ representation * encoder per set, over the 7 GCN
                     configs only, with eta^2 and omega^2 (omega^2 corrects eta^2's small-sample bias)
  within_encoder.csv one-way ANOVA spearman ~ representation inside each encoder (eta^2, omega^2, F, p)
  circuit_level.csv  per (set, encoder, config, seed, design): Spearman, gap@10 (z), regret@10 (%), hit@10
  wilcoxon.csv       seed-averaged per-circuit Spearman, two-sided Wilcoxon signed-rank, Holm
                     correction inside each (set, encoder, family):
                       family "representation": each GCN variant vs BASE
                       family "circuit_info":   hand vs none, GCN BASE vs none, GCN BASE vs hand
                                                (only when the reference baselines were run)
  jimmy_compare.csv  mlp (jimmy's own QoRNet) vs jimmy's committed results (gcn_ablation_results.csv,
                     ref_results.csv): mean/sd per (set, config) and Welch's t-test
  random_gap.csv     random-selection baseline of gap@5/10/20/50 per set (run_one only logs gap10's)

Early-stop collapse: a set1 GCN run that stopped within patience + 10 epochs, i.e. its best
validation epoch was one of the first 10. Reference baselines are not flagged: an early best epoch
is normal for them (jimmy's recipe-only seeds that stopped early have the higher Spearman).
Works on a partially finished run directory; tables cover whatever is there.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_ind, wilcoxon
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from openabc_experiments import budget_gap  # noqa: E402

REF_SLUG = {"REF recipe only (no graph)": "ref_none", "REF recipe + handcrafted feats": "ref_hand"}
GCN_SLUG = {"BASE (inv, fwd, maxmean)": "base", "- inverter info": "noinv", "direction=undirected": "undir",
            "direction=bidir": "bidir", "pool=max": "max", "pool=mean": "mean", "pool=sum": "sum"}
SLUG = {**REF_SLUG, **GCN_SLUG}          # config name (as in gcn_ablation) -> short slug
ORDER = list(SLUG.values())
GCN = list(GCN_SLUG.values())
ENCS = ["tf", "mlp", "cnn", "bag"]
SETS = ("set1", "set2")
METRICS = ["spearman", "test_mse", "gap10", "gap50", "epochs"]
COMPARISONS = [("representation", cfg, "base") for cfg in GCN if cfg != "base"] + [
    ("circuit_info", "ref_hand", "ref_none"), ("circuit_info", "base", "ref_none"),
    ("circuit_info", "base", "ref_hand")]
JIMMY_FILES = ["gcn_ablation_results.csv", "ref_results.csv"]


def load_runs(root: str, patience: int) -> pd.DataFrame:
    """All logged runs with a short config slug and a collapse flag."""
    d = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(f"{root}/*.csv")))
    d["cfg"] = d.config.map(SLUG)
    assert d.cfg.notna().all(), f"unknown configs: {sorted(set(d.config[d.cfg.isna()]))}"
    d["collapse"] = (d.set == "set1") & d.cfg.isin(GCN) & (d.epochs <= patience + 10)
    return d


def effect_sizes(table: pd.DataFrame) -> pd.DataFrame:
    """Add eta^2 = SS/SS_total and omega^2 = (SS - df*MS_res)/(SS_total + MS_res) to an ANOVA table."""
    table = table.copy()
    ss_total = table["sum_sq"].sum()
    ms_res = table.loc["Residual", "sum_sq"] / table.loc["Residual", "df"]
    table["eta_sq"] = table["sum_sq"] / ss_total
    table["omega_sq"] = (table["sum_sq"] - table["df"] * ms_res) / (ss_total + ms_res)
    table.loc["Residual", "omega_sq"] = np.nan
    return table


def anovas(d: pd.DataFrame, n_seeds: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two-way (representation x encoder) and per-encoder one-way ANOVAs over the GCN configs.

    Only finished cells (n_seeds runs) are used, so a partly finished directory gives a balanced
    design: the two-way ANOVA takes the encoders whose 7 GCN configs are all finished (needs two),
    the one-way ANOVA the finished configs of each encoder (needs two; n_cfg says how many).
    """
    two_way, one_way = [], []
    for s in SETS:
        x = d[(d.set == s) & d.cfg.isin(GCN)]
        x = x[x.groupby(["enc", "cfg"]).seed.transform("size") >= n_seeds]
        full = [e for e in ENCS if x[x.enc == e].cfg.nunique() == len(GCN)]
        if len(full) > 1:
            t = effect_sizes(anova_lm(ols("spearman ~ C(cfg) * C(enc)", data=x[x.enc.isin(full)]).fit(), typ=2))
            two_way.append(t.assign(set=s, encoders=" ".join(full)))
        for e in ENCS:
            xe = x[x.enc == e]
            if xe.cfg.nunique() < 2:
                continue
            t1 = effect_sizes(anova_lm(ols("spearman ~ C(cfg)", data=xe).fit(), typ=2))
            one_way.append(dict(set=s, enc=e, n_cfg=xe.cfg.nunique(), n_runs=len(xe), eta_sq=t1.loc["C(cfg)", "eta_sq"],
                                omega_sq=t1.loc["C(cfg)", "omega_sq"], F=t1.loc["C(cfg)", "F"],
                                p=t1.loc["C(cfg)", "PR(>F)"]))
    return (pd.concat(two_way) if two_way else pd.DataFrame()), pd.DataFrame(one_way)


def circuit_metrics(d: pd.DataFrame, root: str) -> pd.DataFrame:
    """Per-circuit metrics recomputed from the saved test predictions."""
    tests = {s: pd.read_csv(f"openabc_data/splits/{s}/test.csv") for s in SETS}
    rows = []
    for r in d.itertuples():
        pred = np.load(f"{root}/pred/{r.enc}__{r.set}__{r.cfg}__s{r.seed}.npy")
        te = tests[r.set].assign(pred=pred)
        for design, g in te.groupby("design"):
            top10 = g.nsmallest(10, "pred")  # lower z = fewer ANDs = better
            best_and = g.and_count.min()
            rows.append(dict(set=r.set, enc=r.enc, cfg=r.cfg, seed=r.seed, design=design,
                             spearman=spearmanr(g.pred, g.label).statistic,
                             gap10=top10.label.min() - g.label.min(),
                             regret10=100 * (top10.and_count.min() - best_and) / best_and,
                             hit10=float(top10.and_count.min() == best_and)))
    return pd.DataFrame(rows)


def paired_tests(c: pd.DataFrame, n_seeds: int = 3) -> pd.DataFrame:
    """Wilcoxon on seed-averaged per-circuit Spearman for each comparison that has both configs.

    Only finished (set, enc, cfg) cells (n_seeds runs) are used, as in anovas(), so a partly
    finished directory never tests a one-seed mean against a three-seed one. A circuit whose
    Spearman is NaN in every seed (constant predictions) is left out of that comparison, with a
    message; n_circuits records how many circuits each test used.
    """
    c = c[c.groupby(["set", "enc", "cfg"]).seed.transform("nunique") >= n_seeds]
    cm = c.groupby(["set", "enc", "cfg", "design"]).spearman.mean().unstack("cfg")
    out = []
    for (s, e), m in cm.groupby(level=["set", "enc"]):
        for fam in ("representation", "circuit_info"):
            res = []
            for f, cfg, ref in COMPARISONS:
                if f != fam or cfg not in m or ref not in m:
                    continue
                if m[cfg].isna().all() or m[ref].isna().all():   # dropped above: seeds not all finished
                    print(f"[paired_tests] {s} {e} {cfg} vs {ref}: skipped, fewer than {n_seeds} finished seeds")
                    continue
                pair = m[[cfg, ref]].dropna()
                if len(pair) < len(m):
                    lost = sorted(set(m.index.get_level_values("design")) - set(pair.index.get_level_values("design")))
                    print(f"[paired_tests] {s} {e} {cfg} vs {ref}: Spearman undefined for {lost}; tested on {len(pair)} circuits")
                if len(pair) < 2:
                    continue
                diff = pair[cfg] - pair[ref]
                res.append(dict(set=s, enc=e, family=fam, cfg=cfg, ref=ref, n_circuits=len(pair),
                                delta_mean=diff.mean(), wins=int((diff > 0).sum()),
                                p=wilcoxon(pair[cfg], pair[ref]).pvalue))
            if res:
                res = pd.DataFrame(res)
                res["p_holm"] = multipletests(res.p, method="holm")[1]
                out.append(res)
    return pd.concat(out) if out else pd.DataFrame()


def jimmy_compare(d: pd.DataFrame) -> pd.DataFrame:
    """Our mlp runs (jimmy's own model) against jimmy's committed results, per (set, config)."""
    files = [f for f in JIMMY_FILES if os.path.exists(f)]
    if not files or "mlp" not in set(d.enc):
        return pd.DataFrame()
    j = pd.concat(pd.read_csv(f) for f in files)
    j["cfg"] = j.config.map(SLUG)
    ours = d[d.enc == "mlp"]
    rows = []
    for (s, cfg), x in ours.groupby(["set", "cfg"]):
        y = j[(j.set == s) & (j.cfg == cfg)]
        if y.empty:
            continue
        row = dict(set=s, cfg=cfg, n_ours=len(x), n_jimmy=len(y))
        for m in ("spearman", "test_mse", "gap10", "gap50", "epochs"):
            row |= {f"{m}_ours": x[m].mean(), f"{m}_ours_sd": x[m].std(),
                    f"{m}_jimmy": y[m].mean(), f"{m}_jimmy_sd": y[m].std()}
        for m in ("spearman", "test_mse"):
            row[f"{m}_welch_p"] = ttest_ind(x[m], y[m], equal_var=False).pvalue if min(len(x), len(y)) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def random_gap() -> pd.DataFrame:
    """Random-selection gap@b from experiment 3's budget_gap; depends only on the test labels."""
    rows = []
    for s in SETS:
        te = pd.read_csv(f"openabc_data/splits/{s}/test.csv")
        bg = budget_gap(te, np.zeros(len(te)))  # the prediction is irrelevant to the random column
        rows += [dict(set=s, budget=b, gap_random=rand) for b, (_, rand) in bg.items()]
    return pd.DataFrame(rows)


def grid(x: pd.Series) -> pd.DataFrame:
    """(cfg, enc) series -> config x encoder table in the standard order, empty rows/columns dropped."""
    t = x.unstack("enc").reindex(index=ORDER, columns=ENCS)
    return t.dropna(how="all").dropna(axis=1, how="all")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="results/exp3_encoder/planB_full_grid", help="run directory")
    ap.add_argument("--patience", type=int, default=10, help="patience the runs used (collapse threshold)")
    a = ap.parse_args()
    out = f"{a.root}/summary"
    os.makedirs(out, exist_ok=True)

    d = load_runs(a.root, a.patience)
    rg = random_gap()
    rg.round(4).to_csv(f"{out}/random_gap.csv", index=False)

    g = d.groupby(["set", "enc", "cfg"])
    run_level = g[METRICS].mean().add_suffix("_mean").join(g[METRICS].std().add_suffix("_sd"))
    run_level["n_runs"] = g.size()
    run_level["n_collapse"] = g.collapse.sum()
    run_level.round(4).to_csv(f"{out}/run_level.csv")

    two_way, one_way = anovas(d)
    two_way.round(4).to_csv(f"{out}/anova.csv")
    one_way.round(4).to_csv(f"{out}/within_encoder.csv", index=False)

    c = circuit_metrics(d, a.root)
    c.round(5).to_csv(f"{out}/circuit_level.csv", index=False)
    wil = paired_tests(c)
    wil.round(4).to_csv(f"{out}/wilcoxon.csv", index=False)

    jc = jimmy_compare(d)
    jc.round(4).to_csv(f"{out}/jimmy_compare.csv", index=False)

    # console summary
    pd.set_option("display.width", 220)
    incomplete = run_level[run_level.n_runs < 3]
    print(f"{len(d)} runs in {a.root}; cells with fewer than 3 seeds: {len(incomplete)}\n")
    for s in SETS:
        if s not in run_level.index.get_level_values("set"):
            continue
        x = run_level.loc[s]
        sp = x.spearman_mean.map("{:.3f}".format) + np.where(x.n_collapse > 0, " (" + x.n_collapse.astype(int).astype(str) + ")", "")
        print(f"== {s}: mean Spearman over seeds (n collapse runs)\n{grid(sp).fillna('').to_string()}\n")
        print(f"== {s}: mean test_mse\n{grid(x.test_mse_mean.round(3)).to_string()}\n")
    if not two_way.empty:
        print(two_way[["set", "encoders", "sum_sq", "df", "F", "PR(>F)", "eta_sq", "omega_sq"]].round(4).to_string(), "\n")
    if not one_way.empty:
        print(one_way.round(4).to_string(index=False), "\n")
    agg = c.groupby(["set", "enc", "cfg"])[["hit10", "regret10", "gap10"]].mean().round(3)
    print(agg.unstack("enc").to_string(), "\n")
    if not wil.empty:
        print(wil.round(4).to_string(index=False), "\n")
    if not jc.empty:
        cols = ["set", "cfg", "spearman_ours", "spearman_jimmy", "spearman_welch_p",
                "test_mse_ours", "test_mse_jimmy", "test_mse_welch_p", "epochs_ours", "epochs_jimmy"]
        print("mlp vs jimmy's committed results:\n", jc[cols].round(3).to_string(index=False), "\n")
    print("random-selection gap:\n", rg.pivot(index="budget", columns="set", values="gap_random").round(3).to_string())


if __name__ == "__main__":
    main()
