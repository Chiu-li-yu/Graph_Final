"""
從 27 張初始 AND 反相圖(AIG)擷取結構特徵, 供先導實驗 A 與 B 共用。

資料的 edge_index[0] 是接收閘, edge_index[1] 是訊號來源。
節點類型 0、1、2 分別表示輸入端(PI)、輸出端(PO)與 AND 閘。

執行 uv run python -m experiments.graph_features 可檢查提案例題並列印特徵表。
"""
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
import torch
from scipy import sparse

from dataset_tools.prepare_data import GraphDict, load_design_graphs

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]
ScalarKey = Literal[
    'n_pi', 'n_po', 'n_and', 'n_edges', 'depth', 'inv_ratio', 'critical_frac',
    'fanout_mean', 'fanout_max', 'fanout_p90', 'fanout1_frac', 'balance',
]
GRAPH_KEYS: tuple[ScalarKey, ...] = (
    'n_pi', 'n_po', 'n_and', 'n_edges', 'depth', 'inv_ratio', 'critical_frac',
    'fanout_mean', 'fanout_max', 'fanout_p90', 'fanout1_frac', 'balance',
)


class GraphDescriptor(TypedDict):
    """單一電路的整體特徵, 以及用來比較兩張圖的扇出與層級分布。"""
    n_pi: int
    n_po: int
    n_and: int
    n_edges: int
    depth: int
    inv_ratio: float
    critical_frac: float
    fanout_mean: float
    fanout_max: int
    fanout_p90: float
    fanout1_frac: float
    balance: float
    _fanout: IntArray
    _level: FloatArray


PI, PO, AND = 0, 1, 2


def levels(node_type: IntArray, gate: IntArray, src: IntArray) -> tuple[IntArray, IntArray]:
    """
    沿訊號方向與反方向逐輪更新最長路徑上的 AND 閘數。
    正向層級從輸入數到目前節點(含自身), 反向層級從目前節點數到輸出(不含自身)。
    """
    n = len(node_type)
    is_and = (node_type == AND).astype(np.int64)
    fwd = np.zeros(n, np.int64)
    while True:  # 從訊號來源往下游傳遞；接收端若為 AND, 路徑就多一層。
        new = fwd.copy()
        np.maximum.at(new, gate, fwd[src] + is_and[gate])
        if np.array_equal(new, fwd):
            break
        fwd = new
    rev = np.zeros(n, np.int64)
    while True:  # 從接收端往上游傳遞, 計入下游接收端的 AND。
        new = rev.copy()
        np.maximum.at(new, src, rev[gate] + is_and[gate])
        if np.array_equal(new, rev):
            break
        rev = new
    return fwd, rev


def describe(g: dict[str, torch.Tensor]) -> GraphDescriptor:
    nt = g['node_type'].numpy()
    gate, src = g['edge_index'].numpy()
    inv = g['edge_type'].numpy()
    fwd, rev = levels(nt, gate, src)
    depth = int(fwd[nt == PO].max())
    fanout = np.bincount(src, minlength=len(nt))
    logic = nt != PO
    ands = nt == AND
    return {
        'n_pi': int((nt == PI).sum()), 'n_po': int((nt == PO).sum()), 'n_and': int(ands.sum()),
        'n_edges': int(len(gate)), 'depth': depth, 'inv_ratio': float(inv.mean()),
        'critical_frac': float(((fwd + rev) == depth)[ands].mean()),
        'fanout_mean': float(fanout[logic].mean()), 'fanout_max': int(fanout[logic].max()),
        'fanout_p90': float(np.percentile(fanout[logic], 90)),
        'fanout1_frac': float((fanout[ands] == 1).mean()),  # 只有一個下游連接的 AND 閘所占比例。
        'balance': depth / np.log2(max(ands.sum(), 2)),       # 深度相對於對數規模越大, 表示電路越偏深。
        # 保留每個節點的觀測值, 供實驗 B 比較兩張圖的分布。
        '_fanout': fanout[logic], '_level': fwd[ands] / max(depth, 1),
    }


def wl_histograms(graphs: GraphDict, h: int = 3) -> tuple[list[str], dict[int, sparse.csr_matrix]]:
    """
    計算有向 WL 子樹直方圖, 各電路共用標籤編號。
    初始標籤由節點類型及反相輸入數決定。每輪將各輸入的標籤與反相位元配對, 
    排序後再更新節點標籤。第 i 輪的矩陣以電路為列, 串接第 0 至 i 輪的標籤頻率。
    """
    names = list(graphs)
    sizes = [len(graphs[d]['node_type']) for d in names]
    # 串接各電路時平移節點編號, 避免來自不同電路的節點共用同一個索引。
    off = np.concatenate([[0], np.cumsum(sizes)])
    gid = np.repeat(np.arange(len(names)), sizes)
    label = np.concatenate([graphs[d]['node_type'].numpy() * 3 + graphs[d]['ninv'].numpy() for d in names])
    gate = np.concatenate([graphs[d]['edge_index'][0].numpy() + off[i] for i, d in enumerate(names)])
    src = np.concatenate([graphs[d]['edge_index'][1].numpy() + off[i] for i, d in enumerate(names)])
    inv = np.concatenate([graphs[d]['edge_type'].numpy() for d in names])
    order = np.argsort(gate, kind='stable')
    gate, src, inv = gate[order], src[order], inv[order]
    first = np.r_[True, gate[1:] != gate[:-1]]  # 標記各節點的第一條輸入邊；AIG 節點最多有兩條。
    out: dict[int, sparse.csr_matrix] = {}
    blocks: list[sparse.csr_matrix] = []
    for it in range(h + 1):
        _, lab = np.unique(label, return_inverse=True)
        cnt = sparse.csr_matrix((np.ones(len(lab)), (gid, lab)), shape=(len(names), lab.max() + 1))
        blocks.append(cnt.multiply(1 / np.asarray(sizes)[:, None]).tocsr())
        out[it] = sparse.csr_matrix(sparse.hstack(blocks, format='csr'))
        # 標籤乘二後, 最低位元可記錄這條輸入邊是否反相；缺少的輸入用 -1 表示。
        code = lab[src] * 2 + inv
        a, b = np.full(len(lab), -1), np.full(len(lab), -1)
        a[gate[first]] = code[first]
        b[gate[~first]] = code[~first]
        label = np.stack([lab, np.minimum(a, b), np.maximum(a, b)], 1)
        label = np.unique(label, axis=0, return_inverse=True)[1].ravel()
    return names, out


def topo_order(node_type: IntArray, fwd: IntArray) -> IntArray:
    """訊號方向的拓樸順序：AND 的層級嚴格大於其輸入；輸出端與其來源同層級, 排在來源之後。"""
    return np.lexsort((node_type == PO, fwd))


def mffc(node_type: IntArray, gate: IntArray, src: IntArray, fwd: IntArray) -> tuple[IntArray, IntArray]:
    """
    以後支配樹(post-dominator tree)計算 MFFC。

    加一個虛擬匯點連到所有輸出端; u 在 v 的 MFFC 中, 若且唯若 u 往輸出的每條路徑都經過 v,
    也就是 v 後支配 u。DAG 上依反向拓樸順序, idom(u) = 所有扇出節點在樹上的最低共同祖先。
    回傳每個節點的 MFFC 大小(只計 AND, 含自身)與其所屬最大 MFFC 的根。
    """
    n = len(node_type)
    sink = n
    order = topo_order(node_type, fwd)
    by_src = np.argsort(src, kind='stable')
    fo_ptr = np.searchsorted(src[by_src], np.arange(n + 1))
    fo = gate[by_src]
    idom = np.full(n + 1, sink, np.int64)
    ddepth = np.zeros(n + 1, np.int64)
    idom_l, ddepth_l = idom.tolist(), ddepth.tolist()  # Python list 逐元素存取較快
    fo_l, ptr_l, nt_l = fo.tolist(), fo_ptr.tolist(), node_type.tolist()
    for v in reversed(order.tolist()):
        lo, hi = ptr_l[v], ptr_l[v + 1]
        if nt_l[v] == PO or lo == hi:
            x = sink
        else:
            x = fo_l[lo]
            for y in fo_l[lo + 1:hi]:
                while x != y:  # 在支配樹上往上走, 直到兩者相遇
                    if ddepth_l[x] >= ddepth_l[y]:
                        x = idom_l[x]
                    else:
                        y = idom_l[y]
        idom_l[v] = x
        ddepth_l[v] = ddepth_l[x] + 1
    idom = np.array(idom_l)
    is_and = (node_type == AND).astype(np.int64)
    size = np.append(is_and, 0)
    root = np.arange(n)
    for v in order.tolist():  # 子節點(上游)先於父節點, 子樹大小可一路累加
        if idom_l[v] != sink:
            size[idom_l[v]] += size[v]
    for v in reversed(order.tolist()):  # 父節點先處理；沿 AND 祖先找到最大 MFFC 的根
        p = idom_l[v]
        if p != sink and nt_l[p] == AND:
            root[v] = root[p]
    return size[:n], root


def cut_counts(node_type: IntArray, gate: IntArray, src: IntArray, fwd: IntArray,
               k: int = 4, cap: int = 8) -> IntArray:
    """
    列舉 k-可行割(k-feasible cut)；被較小割涵蓋的冗餘割會刪除(與 ABC 相同)。
    每個節點只保留 cap 個最小的割(priority cuts)向下傳遞, 同大小時依節點編號排序。
    回傳每個 AND 的非冗餘非平凡割數。因為有上限, 這是近似值(不保證是上界或下界),
    只適合比較電路之間的分布, 不是精確計數。
    """
    n = len(node_type)
    by_gate = np.argsort(gate, kind='stable')
    fi_ptr = np.searchsorted(gate[by_gate], np.arange(n + 1))
    fi = src[by_gate].tolist()
    ptr_l, nt_l = fi_ptr.tolist(), node_type.tolist()
    cuts: list[list[frozenset[int]] | None] = [None] * n
    count = np.zeros(n, np.int64)
    for v in topo_order(node_type, fwd).tolist():
        triv = frozenset((v,))
        if nt_l[v] != AND:
            cuts[v] = [triv]
            continue
        a = fi[ptr_l[v]]
        b = fi[ptr_l[v] + 1] if ptr_l[v + 1] - ptr_l[v] > 1 else a  # 官方資料偶有單輸入 AND(如 s38584)
        found = sorted({ca | cb for ca in cuts[a] for cb in cuts[b] if len(ca | cb) <= k},
                       key=lambda c: (len(c), sorted(c)))
        kept: list[frozenset[int]] = []
        for c in found:  # 由小到大, 已有子集的就是冗餘割
            if not any(s <= c for s in kept):
                kept.append(c)
        count[v] = len(kept)
        cuts[v] = [triv] + kept[:cap]
    return count


def g5_descriptors(graphs: GraphDict, cache: str = 'results/cache/g5.npz') -> dict[str, dict[str, FloatArray]]:
    """每個電路的 AND 節點 MFFC 大小、最大 MFFC 大小與 4-cut 數；結果快取以免重算。"""
    from pathlib import Path
    path = Path(cache)
    if path.exists():
        z = np.load(path)
        return {d: {k: z[f'{d}|{k}'] for k in ('mffc', 'max_mffc', 'cuts')} for d in graphs}
    out = {}
    for d, g in graphs.items():
        nt = g['node_type'].numpy()
        gate, src = g['edge_index'].numpy()
        fwd, _ = levels(nt, gate, src)
        size, root = mffc(nt, gate, src, fwd)
        ands = nt == AND
        roots = np.unique(root[ands])
        assert size[roots].sum() == ands.sum(), d  # 最大 MFFC 恰好劃分所有 AND
        out[d] = {'mffc': size[ands], 'max_mffc': size[roots],
                  'cuts': cut_counts(nt, gate, src, fwd)[ands]}
        print(f'[g5] {d:15s} mean MFFC {size[ands].mean():6.2f}  max-MFFCs {len(roots):6d}  '
              f'mean cuts {out[d]["cuts"].mean():5.2f}', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f'{d}|{k}': v for d, f in out.items() for k, v in f.items()})
    return out


def load_descriptors() -> tuple[GraphDict, dict[str, GraphDescriptor]]:
    graphs = load_design_graphs()
    return graphs, {d: describe(g) for d, g in graphs.items()}


def _selfcheck() -> None:
    # n1 = AND(a, b), n2 = AND(n1, c), 輸出接 n2。
    # a、b、c、n1、n2、輸出依序編為 0 到 5。最長路徑經過兩個 AND, 且不經過 c。
    nt = np.array([PI, PI, PI, AND, AND, PO])
    gate = np.array([3, 3, 4, 4, 5])
    src = np.array([0, 1, 3, 2, 4])
    fwd, rev = levels(nt, gate, src)
    assert fwd.tolist() == [0, 0, 0, 1, 2, 2], fwd
    assert rev.tolist() == [2, 2, 1, 1, 0, 0], rev
    assert ((fwd + rev) == 2).tolist() == [True, True, False, True, True, True]

    # MFFC 例題(含再匯聚)：n1 = AND(a,b), n2 = AND(n1,a), n3 = AND(n1,n2), 輸出接 n3。
    # a0 b1 n1=2 n2=3 n3=4 po=5。n3 後支配 n1、n2, 所以 MFFC(n3) = {n1, n2, n3}。
    nt = np.array([PI, PI, AND, AND, AND, PO])
    gate = np.array([2, 2, 3, 3, 4, 4, 5])
    src = np.array([0, 1, 2, 0, 2, 3, 4])
    fwd, _ = levels(nt, gate, src)
    size, root = mffc(nt, gate, src, fwd)
    assert size[[2, 3, 4]].tolist() == [1, 1, 3] and root[[2, 3, 4]].tolist() == [4, 4, 4], (size, root)
    # n1 再多接一個輸出端後, 它不再被 n3 後支配：MFFC(n3) = {n2, n3}, n1 自成一個最大 MFFC。
    nt2 = np.append(nt, PO)
    gate2, src2 = np.append(gate, 6), np.append(src, 2)
    fwd2, _ = levels(nt2, gate2, src2)
    size2, root2 = mffc(nt2, gate2, src2, fwd2)
    assert size2[[2, 3, 4]].tolist() == [1, 1, 2] and root2[[2, 3, 4]].tolist() == [2, 4, 4], (size2, root2)
    # 4-cut(手算)：n1 只有 {a,b}；n2 = AND(n1,a) 有 {n1,a}、{a,b}。
    cnt = cut_counts(nt, gate, src, fwd, cap=100)
    assert cnt[2] == 1 and cnt[3] == 2, cnt  # n1:{a,b}; n2:{n1,a},{a,b}
    # n3 合併出 {n1,n2}、{n1,a}、{a,b}、{n1,a,b}、{a,b,n2}；後兩個被 {a,b} 涵蓋, 是冗餘割。
    assert cnt[4] == 3, cnt


if __name__ == '__main__':
    _selfcheck()
    _, desc = load_descriptors()
    print('design'.ljust(15) + ''.join(k[:11].rjust(12) for k in GRAPH_KEYS))
    for d in sorted(desc):
        print(d.ljust(15) + ''.join(f'{desc[d][k]:12.3g}' for k in GRAPH_KEYS))
