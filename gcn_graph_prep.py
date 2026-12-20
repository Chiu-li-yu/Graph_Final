"""
GCN 消融用的圖前處理（只用 numpy，可獨立測試）。

三個消融旋鈕：
  use_inv : True  -> 緩衝邊 / 反相邊分成兩種關係（各有自己的權重），節點特徵含「反相前驅數」
            False -> 所有邊視為同一種關係，且節點特徵不含反相資訊（避免從 ninv 洩漏）
  mode    : "fwd"        只沿訊號方向傳遞（producer -> consumer），即聚合扇入
            "undirected" 把每條邊加上反向，與正向共用同一組權重（丟掉方向性）
            "bidir"      正向與反向各自有獨立權重（保留方向，同時看得到扇出）
  pool    : 在模型檔處理（max / mean / sum / maxmean）

資料約定（已對資料包驗證）：
  node_type: 0=PI, 1=PO, 2=AND；ninv: 該節點的反相輸入數 0/1/2；
  edge_index 存成 (閘, 其輸入)，訊號方向是 edge_index[1] -> edge_index[0]；
  edge_type: 0=緩衝, 1=反相。
"""
import numpy as np

MODES = ("fwd", "undirected", "bidir")


def node_features(g, use_inv):
    nt, ninv = np.asarray(g["node_type"]), np.asarray(g["ninv"])
    n = len(nt)
    x = np.zeros((n, 6), np.float32)
    x[np.arange(n), nt] = 1.0              # 前 3 欄：節點類型 one-hot
    if use_inv:
        x[np.arange(n), 3 + ninv] = 1.0    # 後 3 欄：反相前驅數 one-hot
    return x


def _norm(dst, n):
    """每種關係內做「平均聚合」：權重 = 1 / (該關係中目標節點的入邊數)"""
    deg = np.bincount(dst, minlength=n).astype(np.float32)
    return (1.0 / np.maximum(deg, 1.0))[dst].astype(np.float32)


def build_relations(g, use_inv=True, mode="fwd"):
    """回傳 (x, rels)；rels 是 [(src, dst, w), ...]，每個元素對應一組獨立的關係權重。"""
    assert mode in MODES, mode
    ei = np.asarray(g["edge_index"])
    et = np.asarray(g["edge_type"])
    n = len(g["node_type"])
    src, dst = ei[1], ei[0]                # 翻成訊號方向 producer -> consumer

    groups = [(src, dst)] if not use_inv else \
             [(src[et == 0], dst[et == 0]), (src[et == 1], dst[et == 1])]

    rels = []
    if mode == "fwd":
        rels = groups
    elif mode == "undirected":
        rels = [(np.concatenate([s, d]), np.concatenate([d, s])) for s, d in groups]
    else:  # bidir
        rels = groups + [(d, s) for s, d in groups]

    out = [(s.astype(np.int64), d.astype(np.int64), _norm(d, n)) for s, d in rels]
    return node_features(g, use_inv), out


def n_relations(use_inv, mode):
    base = 2 if use_inv else 1
    return base * 2 if mode == "bidir" else base
