"""Plan B: jimmy's experiment 3 full grid x four recipe encoders.

Configs follow gcn_ablation --which all: the two reference baselines (recipe only; recipe +
handcrafted graph features) and the seven GCN representation configs.

Same settings as plan A (run_enc.py): gcn_ablation.run_one with patience 10 (--patience; jimmy's
documented runs use 25), epoch cap 200, bs 2048, lr 1e-3, seeds 0-2. --configs restricts the configs.
Additionally saves every test prediction (aligned with openabc_data/splits/<set>/test.csv) so
per-circuit tests, hit@k and regret can be computed later.

Usage (from the repo root): python exp3_encoder/run_B.py --encs tf bag --out results/exp3_encoder/planB_full_grid
"""
import argparse, os, sys, time, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]   # this folder + repo root (gcn_ablation, openabc_experiments)
import numpy as np
import pandas as pd
import torch
import gcn_ablation as G
from openabc_experiments import load_all
import run_enc_lib as L

BASE = dict(use_inv=True, mode="fwd", pool="maxmean")
CONFIGS = {"REF recipe only (no graph)": {**BASE, "enc": "none"},          # names as in gcn_ablation
           "REF recipe + handcrafted feats": {**BASE, "enc": "hand"},
           "BASE (inv, fwd, maxmean)": BASE, "- inverter info": {**BASE, "use_inv": False},
           "direction=undirected": {**BASE, "mode": "undirected"}, "direction=bidir": {**BASE, "mode": "bidir"},
           "pool=max": {**BASE, "pool": "max"}, "pool=mean": {**BASE, "pool": "mean"},
           "pool=sum": {**BASE, "pool": "sum"}}
SLUG = {"REF recipe only (no graph)": "ref_none", "REF recipe + handcrafted feats": "ref_hand",
        "BASE (inv, fwd, maxmean)": "base", "- inverter info": "noinv", "direction=undirected": "undir",
        "direction=bidir": "bidir", "pool=max": "max", "pool=mean": "mean", "pool=sum": "sum"}

ap = argparse.ArgumentParser()
ap.add_argument("--encs", nargs="+", required=True, choices=["mlp", "tf", "cnn", "bag"])
ap.add_argument("--sets", nargs="+", default=["set2", "set1"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--patience", type=int, default=10, help="early-stopping patience (jimmy's documented runs use 25)")
ap.add_argument("--configs", nargs="+", default=list(SLUG.values()), choices=list(SLUG.values()),
                help="configs to run, by slug (default: all 9)")
ap.add_argument("--out", required=True)
ap.add_argument("--device", default=L.DEFAULT_DEVICE, help="torch device (default: cuda if available, else cpu)")
a = ap.parse_args()
os.makedirs(f"{a.out}/pred", exist_ok=True)

_captured = {}
_orig_gap = G.budget_gap
def _gap(df, pred, *args, **kw):            # run_one calls budget_gap(test_df, p): capture p
    _captured["pred"] = np.asarray(pred)
    return _orig_gap(df, pred, *args, **kw)
G.budget_gap = _gap

graphs, synth, splits = load_all("openabc_data")
gdf = G.load_hand_features(graphs, "graph_features.csv")   # cached handcrafted features (tracked in the repo)
R = torch.tensor([synth[i] for i in range(len(synth))], dtype=torch.long, device=a.device)
args = types.SimpleNamespace(device=a.device, epochs=a.epochs, patience=a.patience, bs=2048, lr=1e-3)
for enc in a.encs:
    G.QoRNet = L.Orig if enc == "mlp" else L.make_net(enc)
    path = f"{a.out}/{enc}.csv"
    done = pd.read_csv(path) if os.path.exists(path) else None
    rows = [done] if done is not None else []
    for s in a.sets:
        for cname, cfg in CONFIGS.items():
            if SLUG[cname] not in a.configs:
                continue
            for seed in a.seeds:
                if done is not None and ((done["set"] == s) & (done["config"] == cname) & (done["seed"] == seed)).any():
                    continue
                t0 = time.time()
                r = G.run_one(cfg, graphs, gdf, R, splits[s], args, seed)
                np.save(f"{a.out}/pred/{enc}__{s}__{SLUG[cname]}__s{seed}.npy", _captured.pop("pred").astype(np.float32))
                rows.append(pd.DataFrame([dict(enc=enc, set=s, config=cname, seed=seed, sec=time.time() - t0, **r)]))
                pd.concat(rows).to_csv(path, index=False)
                print(f"{enc} {s} {cname:26s} seed{seed}: mse={r['test_mse']:.3f} sp={r['spearman']:.3f} "
                      f"gap10={r['gap10']:.3f} ep={r['epochs']} ({time.time()-t0:.0f}s)", flush=True)
