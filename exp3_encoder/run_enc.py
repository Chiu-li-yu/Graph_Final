"""Plan A (run from the repo root: python exp3_encoder/run_enc.py --enc tf --out results/exp3_encoder/planA_jimmy_base): jimmy's experiment 3 BASE config (inv, fwd, maxmean) with four recipe encoders.

'mlp' runs jimmy's original QoRNet unchanged; other encoders replace only the recipe branch
(and the head's input width). Training loop, early stopping, data, metrics: gcn_ablation.run_one.
"""
import argparse, os, sys, time, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]   # this folder + repo root (gcn_ablation, openabc_experiments)
import pandas as pd
import torch
import gcn_ablation as G
from openabc_experiments import load_all
import run_enc_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--enc", required=True, choices=["mlp", *L.ENC])
ap.add_argument("--sets", nargs="+", default=["set1", "set2"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default=L.DEFAULT_DEVICE, help="torch device (default: cuda if available, else cpu)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
if a.enc != "mlp":
    G.QoRNet = L.make_net(a.enc)          # run_one looks QoRNet up in the module namespace
graphs, synth, splits = load_all("openabc_data")
gdf = G.load_hand_features(graphs, "graph_features.csv")   # required by run_one; unused for the GCN config
R = torch.tensor([synth[i] for i in range(len(synth))], dtype=torch.long, device=a.device)
args = types.SimpleNamespace(device=a.device, epochs=a.epochs, patience=10, bs=2048, lr=1e-3)
cfg = dict(use_inv=True, mode="fwd", pool="maxmean")
path = f"{a.out}/{a.enc}.csv"
done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["set", "seed"])
rows = [done] if len(done) else []
for s in a.sets:
    for seed in a.seeds:
        if ((done["set"] == s) & (done["seed"] == seed)).any():
            continue
        t0 = time.time()
        r = G.run_one(cfg, graphs, gdf, R, splits[s], args, seed)
        rows.append(pd.DataFrame([dict(enc=a.enc, set=s, seed=seed, sec=time.time() - t0, **r)]))
        pd.concat(rows).to_csv(path, index=False)
        print(f"{a.enc} {s} seed{seed}: mse={r['test_mse']:.3f} sp={r['spearman']:.3f} "
              f"gap10={r['gap10']:.3f} ep={r['epochs']} ({time.time()-t0:.0f}s)", flush=True)
