"""Plan A summary (run from the repo root): mean ± sd over seeds per (set, encoder); jimmy's committed BASE run for reference."""
import glob
import pandas as pd

df = pd.concat(pd.read_csv(f) for f in glob.glob("results/exp3_encoder/planA_jimmy_base/*.csv"))
cols = ["test_mse", "spearman", "gap10", "gap50", "epochs", "sec"]
g = df.groupby(["set", "enc"])[cols]
out = g.mean().round(3).astype(str) + "±" + g.std().round(3).astype(str)
out["n"] = g.size()
order = {"tf": 0, "mlp": 1, "cnn": 2, "bag": 3}
out = out.reset_index().sort_values(["set", "enc"], key=lambda s: s.map(order) if s.name == "enc" else s)
print(out.to_string(index=False))
orig = pd.read_csv("gcn_ablation_results.csv")
orig = orig[orig.config.str.startswith("BASE")].groupby("set")[["test_mse", "spearman", "gap10", "gap50", "epochs"]]
print("\njimmy committed BASE (mlp, his machine):")
print((orig.mean().round(3).astype(str) + "±" + orig.std().round(3).astype(str)).to_string())
print("\nper-seed spearman:")
print(df.pivot_table(index=["set", "seed"], columns="enc", values="spearman").round(3).to_string())
