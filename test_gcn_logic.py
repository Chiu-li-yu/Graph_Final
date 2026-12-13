"""不需要 torch 的邏輯檢查：python test_gcn_logic.py --root openabc_data"""
import argparse
import numpy as np
from openabc_experiments import load_graphs
from gcn_graph_prep import build_relations, n_relations, MODES


def mp_index_add(h, W_self, W_rel, rels):
    """與 gcn_ablation.RelConv 相同的算法（index_add 版本）"""
    out = h @ W_self
    for W, (s, d, w) in zip(W_rel, rels):
        msg = (h @ W)[s] * w[:, None]
        np.add.at(out, d, msg)
    return out


def mp_dense(h, W_self, W_rel, rels, n):
    """用顯式的 (正規化) 鄰接矩陣算：A_r[i,j] = 1/deg_r(i) 若 j->i"""
    out = h @ W_self
    for W, (s, d, w) in zip(W_rel, rels):
        A = np.zeros((n, n))
        np.add.at(A, (d, s), w)
        out += A @ (h @ W)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="openabc_data")
    graphs = load_graphs(ap.parse_args().root)
    rng = np.random.default_rng(0)

    for name in ("usb_phy", "i2c", "fpu"):
        g = graphs[name]; n = len(g["node_type"]); E = len(g["edge_type"])
        nt = g["node_type"]
        for use_inv in (True, False):
            for mode in MODES:
                x, rels = build_relations(g, use_inv, mode)
                assert len(rels) == n_relations(use_inv, mode), (name, use_inv, mode)
                tot = sum(len(s) for s, _, _ in rels)
                expect = E * (2 if mode in ("undirected", "bidir") else 1)
                assert tot == expect, (tot, expect)                      # 邊數守恆
                for s, d, w in rels:                                      # 每個目標節點權重和 = 1
                    if len(d):
                        sums = np.bincount(d, weights=w, minlength=n)
                        assert np.allclose(sums[sums > 0], 1.0)
                if not use_inv:
                    assert x[:, 3:].sum() == 0                            # 無反相資訊洩漏
                else:
                    assert (x[:, 3:].sum(1) == 1).all()
                assert (x[:, :3].sum(1) == 1).all()
        # 方向：fwd 下，PI 沒有入邊、PO 沒有出邊（訊號方向 producer -> consumer）
        _, rels = build_relations(g, True, "fwd")
        src = np.concatenate([s for s, _, _ in rels]); dst = np.concatenate([d for _, d, _ in rels])
        assert not np.isin(dst, np.where(nt == 0)[0]).any(), "PI 不應是任何邊的終點"
        assert not np.isin(src, np.where(nt == 1)[0]).any(), "PO 不應是任何邊的起點"
        # undirected：關係邊集合對稱
        _, ru = build_relations(g, True, "undirected")
        for s, d, _ in ru:
            assert set(zip(s.tolist(), d.tolist())) == set(zip(d.tolist(), s.tolist()))
        # 反相關係的邊數 = edge_type==1 的邊數
        _, r2 = build_relations(g, True, "fwd")
        assert len(r2[1][0]) == int(g["edge_type"].sum())
        print(f"{name}: graph prep OK (n={n}, E={E})")

    # index_add 實作 == 稠密矩陣公式（小圖）
    g = graphs["usb_phy"]; n = len(g["node_type"])
    for use_inv, mode in [(True, "fwd"), (True, "bidir"), (False, "undirected")]:
        x, rels = build_relations(g, use_inv, mode)
        h = rng.normal(size=(n, 6)); Ws = rng.normal(size=(6, 5))
        Wr = [rng.normal(size=(6, 5)) for _ in rels]
        a = mp_index_add(h, Ws, Wr, rels); b = mp_dense(h, Ws, Wr, rels, n)
        assert np.allclose(a, b), (use_inv, mode)
    print("message passing (index_add) == dense formula: OK")
    print("ALL PASSED")
