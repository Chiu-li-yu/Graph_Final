"""
OpenABC-D 期末專題：資料載入 + 基準 + 對照實驗（已用 openabc_data.zip 實測）

資料格式（已驗證）：
  design_graphs.pt        dict[design] -> {node_type, ninv, edge_index, edge_type}（27 張初始 AIG）
  synthID2Vec.pickle      dict[syn_id 0..1499] -> 長度 20 的配方 (每格 0..6，代表 7 種操作)
  splits/set1/{train,val,test}.csv   欄位 design,syn_id,and_count,label
  splits/set2/...                    同上

  set1 = 未見配方（27 電路皆出現；配方 900/100/500 互不重疊）  -> 論文 Variant 1
  set2 = 未見電路（train 14 / val 4 / test 9 個電路）          -> 論文 Variant 2

  label = and_count 對「該電路 1500 筆配方」做 z-score（已驗證，誤差 1e-7）。
  所以「全部預測 0」的 MSE ≈ 1，是最簡單基準。
  node_type: 0=PI, 1=PO, 2=AND；edge_index 存成 (閘, 其輸入)，
  訊號方向是 edge_index[1] -> edge_index[0]（本程式載入時會翻成訊號方向）。

執行：python openabc_experiments.py --root openabc_data
"""
import argparse, os, pickle, zipfile, collections
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

N_OPS = 7
REC_LEN = 20


# ------------------------------------------------------------------
# 1. 載入（不需要 torch；若有 torch 則直接 torch.load）
# ------------------------------------------------------------------
def _load_pt_without_torch(path):
    Z = zipfile.ZipFile(path)
    prefix = Z.namelist()[0].split("/")[0] + "/"
    DT = {"FloatStorage": np.float32, "LongStorage": np.int64, "IntStorage": np.int32,
          "DoubleStorage": np.float64, "BoolStorage": np.bool_, "ByteStorage": np.uint8}

    def rebuild(st, off, size, stride, *a):
        key, dt = st
        buf = np.frombuffer(Z.read(prefix + "data/" + key), dtype=dt)
        arr = np.lib.stride_tricks.as_strided(
            buf[off:], shape=size, strides=[s * buf.itemsize for s in stride])
        return arr.copy()

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name in DT: return name
            if name == "_rebuild_tensor_v2": return rebuild
            if name == "OrderedDict": return collections.OrderedDict
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            return (pid[2], DT[pid[1] if isinstance(pid[1], str) else pid[1].__name__])

    return U(Z.open(prefix + "data.pkl")).load()


def load_graphs(root):
    path = os.path.join(root, "design_graphs.pt")
    try:
        import torch
        raw = torch.load(path, map_location="cpu")
        return {k: {kk: vv.numpy() for kk, vv in v.items()} for k, v in raw.items()}
    except ImportError:
        return _load_pt_without_torch(path)


def load_all(root):
    graphs = load_graphs(root)
    synth = pickle.load(open(os.path.join(root, "synthID2Vec.pickle"), "rb"))
    splits = {}
    for s in ("set1", "set2"):
        splits[s] = {p: pd.read_csv(os.path.join(root, "splits", s, f"{p}.csv"))
                     for p in ("train", "val", "test")}
    return graphs, synth, splits


# ------------------------------------------------------------------
# 2. 圖論特徵（每個電路只算一次）
# ------------------------------------------------------------------
GROUPS = {  # 特徵分組，用於消融實驗
    "size": ["n_nodes", "n_edges", "n_and", "n_pi", "n_po"],
    "depth": ["depth", "mean_width", "max_width", "depth_over_logn"],
    "fanout": ["fo_mean", "fo_max", "fo_gt1_ratio", "fo_p90"],
    "inverter": ["inv_edge_ratio", "ninv0_ratio", "ninv1_ratio", "ninv2_ratio"],
}


def graph_features(g):
    nt, ninv = g["node_type"], g["ninv"]
    ei = np.stack([g["edge_index"][1], g["edge_index"][0]])  # 翻成訊號方向 producer -> consumer
    et = g["edge_type"]
    n = len(nt)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(ei[0].tolist(), ei[1].tolist()))
    fanout = np.bincount(ei[0], minlength=n)
    widths = [len(x) for x in nx.topological_generations(G)]
    depth = nx.dag_longest_path_length(G)
    drv = fanout[nt != 1]  # 非 PO 節點的扇出
    and_mask = nt == 2
    f = {
        "n_nodes": n, "n_edges": ei.shape[1], "n_and": int(and_mask.sum()),
        "n_pi": int((nt == 0).sum()), "n_po": int((nt == 1).sum()),
        "depth": depth, "mean_width": float(np.mean(widths)), "max_width": max(widths),
        "depth_over_logn": depth / np.log2(max(n, 2)),
        "fo_mean": float(drv.mean()), "fo_max": int(drv.max()),
        "fo_gt1_ratio": float((drv > 1).mean()), "fo_p90": float(np.percentile(drv, 90)),
        "inv_edge_ratio": float(et.mean()),
        "ninv0_ratio": float((ninv[and_mask] == 0).mean()),
        "ninv1_ratio": float((ninv[and_mask] == 1).mean()),
        "ninv2_ratio": float((ninv[and_mask] == 2).mean()),
    }
    return f


# ------------------------------------------------------------------
# 3. 配方特徵
# ------------------------------------------------------------------
def recipe_vec(r):
    r = np.asarray(r)
    onehot = np.eye(N_OPS)[r].ravel()  # 位置 x 操作 (140)
    counts = np.bincount(r, minlength=N_OPS)  # 操作次數 (7)
    bigram = np.zeros((N_OPS, N_OPS))
    for a, b in zip(r[:-1], r[1:]): bigram[a, b] += 1  # 相鄰操作 (49)
    return np.concatenate([onehot, counts, bigram.ravel()])


# ------------------------------------------------------------------
# 4. 組特徵矩陣
# ------------------------------------------------------------------
def make_X(df, synth, gdf, mode, groups=None, designs_all=None):
    R = np.stack([recipe_vec(synth[s]) for s in df.syn_id])
    parts = [R]
    if mode == "design_id":  # 只有 set1 能用：電路 id one-hot（所有電路都見過）
        parts.append(pd.get_dummies(df.design).reindex(columns=designs_all, fill_value=0).values.astype(float))
    elif mode == "graph":
        cols = [c for g in (groups or GROUPS) for c in GROUPS[g]]
        parts.append(gdf.loc[df.design, cols].values.astype(float))
    return np.hstack(parts)


# ------------------------------------------------------------------
# 5. 評估
# ------------------------------------------------------------------
def per_design_spearman(df, pred):
    d = df.assign(pred=pred)
    return {k: spearmanr(g.label, g.pred).correlation for k, g in d.groupby("design")}


def budget_gap(df, pred, budgets=(5, 10, 20, 50), n_rep=300, seed=0):
    """每個電路只能「真的執行」budget 個配方，取其中 and_count 最小者，
    與該電路 test 中最佳值比較（以 label 為單位，越小越好）。回傳 {budget: (model, random)}"""
    rng = np.random.default_rng(seed)
    d = df.assign(pred=pred)
    out = {b: ([], []) for b in budgets}
    for _, g in d.groupby("design"):
        y, p = g.label.values, g.pred.values
        best = y.min()
        order = np.argsort(p)
        for b in budgets:
            out[b][0].append(y[order[:b]].min() - best)
            out[b][1].append(np.mean([y[rng.choice(len(y), b, replace=False)].min() - best
                                      for _ in range(n_rep)]))
    return {b: (np.mean(v[0]), np.mean(v[1])) for b, v in out.items()}


def fit_eval(name, Xtr, ytr, Xva, yva, Xte, test_df, seed=0):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                      l2_regularization=1.0, random_state=seed)
    m.fit(Xtr, ytr)
    va_mse = float(np.mean((m.predict(Xva) - yva) ** 2))
    p = m.predict(Xte)
    mse = float(np.mean((p - test_df.label.values) ** 2))
    sp = np.nanmean(list(per_design_spearman(test_df, p).values()))
    bg = budget_gap(test_df, p)
    return dict(name=name, val_mse=va_mse, test_mse=mse, spearman=sp, budget=bg, pred=p)


def report(title, res, baseline_mse, rand_gap):
    print(f"\n=== {title} ===")
    print(f"{'setting':34s} {'valMSE':>7s} {'testMSE':>8s} {'Spearman':>9s}  gap@10(model/rand)  gap@50")
    print(f"{'baseline: predict 0':34s} {'':>7s} {baseline_mse:8.3f} {'-':>9s}")
    for r in res:
        b = r["budget"]
        print(f"{r['name']:34s} {r['val_mse']:7.3f} {r['test_mse']:8.3f} {r['spearman']:9.3f}  "
              f"{b[10][0]:.3f}/{b[10][1]:.3f}       {b[50][0]:.3f}/{b[50][1]:.3f}")


# ------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="openabc_data")
    ap.add_argument("--save_pred", default=None, help="存預測結果 csv，用於失敗分析")
    args = ap.parse_args()

    graphs, synth, splits = load_all(args.root)
    gdf = pd.DataFrame({k: graph_features(g) for k, g in graphs.items()}).T
    gdf.to_csv("graph_features.csv")
    print(gdf[["n_nodes", "depth", "fo_mean", "inv_edge_ratio"]].round(3).to_string())
    designs_all = sorted(graphs)

    for sname, settings in {
        "set1 未見配方 (Variant 1)": [("recipe only", "none"), ("recipe + design id", "design_id"),
                                       ("recipe + graph feats", "graph")],
        "set2 未見電路 (Variant 2)": [("recipe only", "none"), ("recipe + graph feats", "graph")],
    }.items():
        sp = splits["set1" if "set1" in sname else "set2"]
        tr, va, te = sp["train"], sp["val"], sp["test"]
        res = []
        for label, mode in settings:
            f = lambda d: make_X(d, synth, gdf, mode, designs_all=designs_all)
            res.append(fit_eval(label, f(tr), tr.label.values, f(va), va.label.values, f(te), te))
        # 對照實驗 2：圖特徵分組消融（每次只移除一組）
        for g in GROUPS:
            keep = [x for x in GROUPS if x != g]
            f = lambda d: make_X(d, synth, gdf, "graph", groups=keep)
            res.append(fit_eval(f"graph feats minus [{g}]", f(tr), tr.label.values,
                                f(va), va.label.values, f(te), te))
        base = float(np.mean(te.label.values ** 2))
        report(sname, res, base, None)
        if args.save_pred:
            best = next(r for r in res if r["name"] == "recipe + graph feats")
            te.assign(pred=best["pred"]).to_csv(
                f"{args.save_pred}_{sname.split()[0]}.csv", index=False)
