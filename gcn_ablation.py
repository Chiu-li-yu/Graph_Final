"""
GCN 消融實驗：反相邊 / 方向 / pooling。只需要 torch（不需要 torch_geometric）。

設計重點：
  * 圖嵌入只取決於「電路」，與配方無關。所以每個訓練 step 對 batch 內出現的每個電路
    只做一次圖前向，再讓大批（預設 2048 筆）配方共用這些嵌入，速度比逐筆算圖快幾十倍。
  * 用 LayerNorm（不用 BatchNorm）：整張圖是一個樣本，BN 的訓練/推論統計會不一致。
  * 關係式 GCN：h_i' = W_self h_i + sum_r mean_{j in N_r(i)} W_r h_j
    其中「關係」r 由 (緩衝/反相) x (正向/反向) 決定，見 gcn_graph_prep.py。

用法：
  python gcn_ablation.py --root openabc_data --sets set1 set2 --seeds 3 --device cuda
  先小測：python gcn_ablation.py --root openabc_data --sets set2 --seeds 1 --epochs 3
"""
import argparse, copy, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from openabc_experiments import (load_all, per_design_spearman, budget_gap, graph_features,
                                 GROUPS, N_OPS, REC_LEN)
from gcn_graph_prep import build_relations, n_relations


# ------------------------------------------------------------------
# 模型
# ------------------------------------------------------------------
class RelConv(nn.Module):
    def __init__(self, din, dout, n_rel):
        super().__init__()
        self.self_lin = nn.Linear(din, dout)
        self.rel_lin = nn.ModuleList([nn.Linear(din, dout, bias=False) for _ in range(n_rel)])

    def forward(self, h, rels):
        out = self.self_lin(h)
        for lin, (src, dst, w) in zip(self.rel_lin, rels):
            if src.numel() == 0:
                continue
            msg = lin(h)[src] * w.unsqueeze(1)          # (E, dout)
            out = out.index_add(0, dst, msg)            # 以 dst 聚合
        return out


def pool_graph(h, pool):
    if pool == "max":
        return h.max(0).values
    if pool == "mean":
        return h.mean(0)
    if pool == "sum":
        return torch.log1p(h.sum(0))                    # h 經 ReLU >= 0；log1p 避免大圖數值爆掉
    if pool == "maxmean":
        return torch.cat([h.max(0).values, h.mean(0)])
    raise ValueError(pool)


class QoRNet(nn.Module):
    """電路端編碼器 enc：
         "gcn"  : 關係式 GCN 圖嵌入（主要模型）
         "hand" : 手工圖特徵 -> 小型 MLP（基準：配方 + 手工圖特徵）
         "none" : 不給任何電路資訊（基準：僅使用配方）
       配方編碼器與預測頭三者完全相同，所以差異只來自電路端。"""

    def __init__(self, n_rel, pool, enc="gcn", n_feat=0, hid=64, op_emb=8, drop=0.1):
        super().__init__()
        self.pool, self.enc = pool, enc
        if enc == "gcn":
            self.c1, self.c2 = RelConv(6, hid, n_rel), RelConv(hid, hid, n_rel)
            self.n1, self.n2 = nn.LayerNorm(hid), nn.LayerNorm(hid)
            gdim = hid * (2 if pool == "maxmean" else 1)
        elif enc == "hand":
            self.hand = nn.Sequential(nn.Linear(n_feat, hid), nn.ReLU(),
                                      nn.Linear(hid, hid), nn.ReLU())
            gdim = hid
        elif enc == "none":
            gdim = 0
        else:
            raise ValueError(enc)
        self.op = nn.Embedding(N_OPS, op_emb)
        self.rec = nn.Sequential(nn.Linear(REC_LEN * op_emb, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(gdim + 64, 128), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(128, 1))

    def embed(self, *args):
        """gcn: (x, rels)；hand: (特徵向量,)；none: ()。回傳 (gdim,)"""
        if self.enc == "gcn":
            x, rels = args
            h = torch.relu(self.n1(self.c1(x, rels)))
            h = torch.relu(self.n2(self.c2(h, rels)))
            return pool_graph(h, self.pool)
        if self.enc == "hand":
            return self.hand(args[0])
        return torch.zeros(0, device=self.op.weight.device)   # none：長度 0 的嵌入

    def predict(self, g_emb, recipes):
        """g_emb: (B, gdim)；recipes: (B, 20) long -> (B,)"""
        r = self.rec(self.op(recipes).flatten(1))
        return self.head(torch.cat([g_emb, r], 1)).squeeze(1)


# ------------------------------------------------------------------
# 資料搬運
# ------------------------------------------------------------------
def to_dev(x, rels, device):
    return (torch.from_numpy(x).to(device),
            [(torch.from_numpy(s).to(device), torch.from_numpy(d).to(device),
              torch.from_numpy(w).to(device)) for s, d, w in rels])


def rows_to_tensors(df, name2i, device):
    return (torch.tensor([name2i[d] for d in df.design], dtype=torch.long, device=device),
            torch.tensor(df.syn_id.values, dtype=torch.long, device=device),
            torch.tensor(df.label.values, dtype=torch.float32, device=device))


@torch.no_grad()
def predict_df(model, P, names, R, tens, bs=4096):
    model.eval()
    d, s, _ = tens
    emb = {i: model.embed(*P[names[i]]) for i in torch.unique(d).tolist()}  # 每電路一次
    out = []
    for a in range(0, len(d), bs):
        g = torch.stack([emb[i] for i in d[a:a + bs].tolist()])
        out.append(model.predict(g, R[s[a:a + bs]]))
    return torch.cat(out).cpu().numpy()


# ------------------------------------------------------------------
# 訓練 / 評估一個設定
# ------------------------------------------------------------------
HAND_COLS = [c for g in GROUPS for c in GROUPS[g]]   # 17 個手工圖特徵（大小/深度/扇出/反相）


def load_hand_features(graphs, csv_path):
    """每個電路的手工圖特徵表（design x 特徵）。有快取 csv 就讀，否則計算並存檔。"""
    if csv_path and os.path.exists(csv_path):
        gdf = pd.read_csv(csv_path, index_col=0)
        if set(graphs) <= set(gdf.index) and set(HAND_COLS) <= set(gdf.columns):
            return gdf.astype(float)
    gdf = pd.DataFrame({k: graph_features(g) for k, g in graphs.items()}).T.astype(float)
    if csv_path:
        gdf.to_csv(csv_path)
    return gdf


def hand_tensors(gdf, train_designs, used, dev):
    """log1p 壓縮長尾（節點數從數百到數十萬），再用「訓練電路」的平均/標準差標準化，
    測試電路不參與統計量，避免資料洩漏。"""
    A = np.log1p(gdf[HAND_COLS])
    mu = A.loc[train_designs].mean()
    sd = A.loc[train_designs].std(ddof=0).replace(0, 1.0)
    Z = (A - mu) / sd
    return {n: torch.tensor(Z.loc[n].values, dtype=torch.float32, device=dev) for n in used}


def run_one(cfg, graphs, gdf, R, sp, args, seed):
    dev = args.device
    torch.manual_seed(seed); np.random.seed(seed)
    names = sorted(graphs)
    name2i = {n: i for i, n in enumerate(names)}
    used = set().union(*[set(sp[p].design) for p in ("train", "val", "test")])
    enc = cfg.get("enc", "gcn")
    if enc == "gcn":
        P = {n: to_dev(*build_relations(graphs[n], cfg["use_inv"], cfg["mode"]), dev) for n in used}
        model = QoRNet(n_relations(cfg["use_inv"], cfg["mode"]), cfg["pool"])
    elif enc == "hand":
        F = hand_tensors(gdf, sorted(set(sp["train"].design)), used, dev)
        P = {n: (F[n],) for n in used}
        model = QoRNet(0, cfg["pool"], enc="hand", n_feat=len(HAND_COLS))
    else:  # "none"：僅使用配方
        P = {n: () for n in used}
        model = QoRNet(0, cfg["pool"], enc="none")
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    tr, va, te = (rows_to_tensors(sp[p], name2i, dev) for p in ("train", "val", "test"))

    best, best_state, bad = 1e9, None, 0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr[0]), device=dev)
        for a in range(0, len(perm), args.bs):
            idx = perm[a:a + args.bs]
            d_b = tr[0][idx]
            opt.zero_grad()
            # 逐電路前向+反向並累積梯度：與整批一起算等價，但記憶體只需一張圖
            for di in torch.unique(d_b).tolist():
                m = idx[d_b == di]
                g = model.embed(*P[names[di]]).unsqueeze(0).expand(len(m), -1)
                err = model.predict(g, R[tr[1][m]]) - tr[2][m]
                (err.pow(2).sum() / len(idx)).backward()
            opt.step()
        v = float(((torch.from_numpy(predict_df(model, P, names, R, va)).to(dev) - va[2]) ** 2).mean())
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)

    p = predict_df(model, P, names, R, te)
    test_df = sp["test"]
    mse = float(np.mean((p - test_df.label.values) ** 2))
    spm = float(np.nanmean(list(per_design_spearman(test_df, p).values())))
    bg = budget_gap(test_df, p)
    return dict(val_mse=best, test_mse=mse, spearman=spm,
                gap10=bg[10][0], gap10_rand=bg[10][1], gap50=bg[50][0], epochs=ep + 1)


# ------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="openabc_data")
    ap.add_argument("--sets", nargs="+", default=["set1", "set2"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="預設：refs -> ref_results.csv，其他 -> gcn_ablation_results.csv")
    ap.add_argument("--which", choices=["all", "refs", "gcn"], default="all",
                    help="refs=只跑兩個基準（僅配方 / 配方+手工圖特徵，很快）；gcn=只跑 GCN 消融")
    ap.add_argument("--feat_csv", default="graph_features.csv", help="手工圖特徵快取")
    args = ap.parse_args()
    args.out = args.out or ("ref_results.csv" if args.which == "refs" else "gcn_ablation_results.csv")

    graphs, synth, splits = load_all(args.root)
    gdf = load_hand_features(graphs, args.feat_csv)
    R = torch.tensor([synth[i] for i in range(len(synth))], dtype=torch.long, device=args.device)

    base = dict(use_inv=True, mode="fwd", pool="maxmean")
    refs = {                                                           # 同架構的對照組（電路端不同）
        "REF recipe only (no graph)": {**base, "enc": "none"},
        "REF recipe + handcrafted feats": {**base, "enc": "hand"},
    }
    gcn_cfgs = {"BASE (inv, fwd, maxmean)": base}                      # 一次只改一個變因
    gcn_cfgs["- inverter info"] = {**base, "use_inv": False}
    for m in ("undirected", "bidir"):
        gcn_cfgs[f"direction={m}"] = {**base, "mode": m}
    for p in ("max", "mean", "sum"):
        gcn_cfgs[f"pool={p}"] = {**base, "pool": p}
    configs = {"refs": refs, "gcn": gcn_cfgs, "all": {**refs, **gcn_cfgs}}[args.which]

    rows = []
    for s in args.sets:
        for name, cfg in configs.items():
            for seed in range(args.seeds):
                t0 = time.time()
                r = run_one(cfg, graphs, gdf, R, splits[s], args, seed)
                rows.append(dict(set=s, config=name, seed=seed, **r))
                print(f"[{s}] {name:26s} seed{seed} test_mse={r['test_mse']:.3f} "
                      f"sp={r['spearman']:.3f} gap10={r['gap10']:.3f} "
                      f"ep={r['epochs']} ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    summ = df.groupby(["set", "config"], sort=False)[["val_mse", "test_mse", "spearman", "gap10", "gap50"]] \
             .agg(["mean", "std"]).round(3)
    print("\n", summ.to_string())