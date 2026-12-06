"""
先導實驗 B: 圖結構相似的電路, 是否偏好相同的合成流程？

對每個電路的 1500 條流程依合成品質排序。比較兩個電路時, 相同流程編號代表相同操作序列。
用全域統計、扇出分布、層級分布、有向 WL 子樹特徵與單純規模比較初始電路圖, 
透過 9999 次置換檢驗結構相似度與流程偏好的關係, 再控制電路規模差異。
逐一留出電路, 由其他電路推薦流程, 記錄最佳推薦與實際最佳值的相對差距及相對名次。

執行 uv run python -m experiments.pilot_b, 結果寫入 results/pilot_b/。
"""
import json
from itertools import combinations
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pandas as pd
from scipy.special import comb
from scipy.stats import rankdata, spearmanr, wasserstein_distance, wilcoxon

from dataset_tools.data import load_synthesis_statistics
from dataset_tools.prepare_data import GraphDict
from experiments.graph_features import FloatArray, GraphDescriptor, IntArray, load_descriptors, wl_histograms

# 評分依序為相對於最佳值的差距, 以及最佳推薦流程的相對名次, 兩者皆越小越好。
RecipeScore = tuple[float, float]
SimilarityMatrices = dict[str, FloatArray]


class TargetResults(TypedDict):
    """單一預測目標的檢定結果、推薦摘要與逐電路明細。"""
    mantel: dict[str, dict[str, float]]
    recommend: list[dict[str, str | int | float]]
    per_design: list[dict[str, str | int | dict[str, float]]]


OUT = Path('results/pilot_b')
TARGETS = {'and': 0, 'delay': 4}  # 原始合成結果中, AND 閘數與延遲的欄位編號。
PERMS = 9999
rng = np.random.default_rng(2026)


def pref_similarity(Q: FloatArray) -> FloatArray:
    """每列是一個電路對同一批流程的評分；逐對比較兩電路的流程排名。"""
    correlations, _ = spearmanr(Q, axis=1)
    return np.asarray(correlations, dtype=np.float64)


def struct_similarities(
    names: list[str], desc: dict[str, GraphDescriptor], graphs: GraphDict,
) -> SimilarityMatrices:
    """建立電路兩兩之間的相似度矩陣；距離取負號, 使數值越大表示越相似。"""
    n = len(names)
    sims = {}
    g1 = np.array([[np.log(desc[d][k]) for k in ('n_pi', 'n_po', 'n_and', 'depth')] +
                   [desc[d][k] for k in ('inv_ratio', 'fanout1_frac', 'critical_frac')] for d in names])
    g1 = (g1 - g1.mean(0)) / g1.std(0)
    sims['G1_global'] = -np.linalg.norm(g1[:, None] - g1[None], axis=2)
    distributions: dict[Literal['_fanout', '_level'], str] = {'_fanout': 'G2_fanout', '_level': 'G3_level'}
    for key, name in distributions.items():
        m = np.zeros((n, n))
        for i, j in combinations(range(n), 2):
            a, b = desc[names[i]][key], desc[names[j]][key]
            if key == '_fanout':
                a, b = np.log1p(a), np.log1p(b)
            m[i, j] = m[j, i] = -wasserstein_distance(a, b)
        sims[name] = m
    wl_names, wl = wl_histograms(graphs, h=3)
    assert wl_names == names
    for h in (1, 2, 3):
        x = wl[h].toarray()
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        sims[f'G4_WL_h{h}'] = x @ x.T
    size = np.log([desc[d]['n_and'] for d in names])
    sims['size_only'] = -np.abs(size[:, None] - size[None])
    return sims


def upper(m: FloatArray) -> FloatArray:
    """取出對角線以上的元素, 每對不同電路只計算一次。"""
    return m[np.triu_indices(len(m), 1)]


def mantel(A: FloatArray, B: FloatArray, C: FloatArray | None = None) -> tuple[float, float]:
    """
    回傳矩陣 A、B 的排名相關與單尾 p 值。同步打亂 B 的行列以置換電路標籤；
    若提供 C, 就計算控制 C 後的偏相關。
    """
    def stat(Bp: FloatArray) -> float:
        a, b = rankdata(upper(A)), rankdata(upper(Bp))
        if C is None:
            return np.corrcoef(a, b)[0, 1]
        c = rankdata(upper(C))
        rab, rac, rbc = np.corrcoef([a, b, c])[[0, 0, 1], [1, 2, 2]]
        return (rab - rac * rbc) / np.sqrt((1 - rac ** 2) * (1 - rbc ** 2))
    r = stat(B)
    null = np.array([stat(B[np.ix_(p, p)]) for p in (rng.permutation(len(B)) for _ in range(PERMS))])
    return float(r), float((1 + (null >= r).sum()) / (PERMS + 1))


def expected_random_regret(q: FloatArray, m: int) -> RecipeScore:
    """計算不放回隨機選 m 條流程時, 最佳一條的相對差距與排序位置期望值。"""
    s = np.sort(q)
    n = len(s)
    i = np.arange(1, n + 1)
    p = comb(n - i, m - 1) / comb(n, m)  # 第 i 名被選中, 其餘 m−1 條都排在它之後的機率。
    # 名次與 evaluate 相同：同分取最前名次(否則大量並列時亂選基準會被高估)。
    pct = (rankdata(s, method='min') - 1) / (n - 1)
    return float(p @ (s - s[0]) / s[0]), float(p @ pct)


def evaluate(q: FloatArray, picks: IntArray) -> RecipeScore:
    """用真實品質評估推薦清單中的最佳流程；並列時取最前名次。"""
    best = picks[np.argmin(q[picks])]
    rank = rankdata(q, method='min')[best] - 1
    return (q[best] - q.min()) / q.min(), rank / (len(q) - 1)


def recommend(R: FloatArray, sim: FloatArray, t: int, k: int, m: int) -> IntArray:
    """為電路 t 找出 k 個其他近鄰, 推薦它們平均排名最前面的 m 條流程。"""
    others = np.array([j for j in range(len(R)) if j != t])
    nn = others[np.argsort(-sim[t, others], kind='stable')[:k]]
    return np.argsort(R[nn].mean(0), kind='stable')[:m]


def run_target(
    tname: str, Q: FloatArray, names: list[str], sims: SimilarityMatrices,
) -> tuple[FloatArray, TargetResults]:
    n = len(names)
    R = rankdata(Q, axis=1)  # 品質數值越小越好, 第 1 名是最佳流程(同分時取平均名次)。
    S = pref_similarity(Q)
    res: TargetResults = {'mantel': {}, 'recommend': [], 'per_design': []}
    size_diff = -sims['size_only']
    for sname, sim in sims.items():
        r, p = mantel(S, sim)
        rp, pp = mantel(S, sim, size_diff) if sname != 'size_only' else (np.nan, np.nan)
        res['mantel'][sname] = {'r': r, 'p': p, 'partial_r': rp, 'partial_p': pp}
    for m in (1, 5, 20):
        rows: list[dict[str, RecipeScore]] = []
        for t in range(n):
            q = Q[t]
            others = [j for j in range(n) if j != t]
            row: dict[str, RecipeScore] = {}
            row['random'] = expected_random_regret(q, m)
            row['global_best'] = evaluate(q, np.argsort(R[others].mean(0), kind='stable')[:m])
            for sname, sim in sims.items():
                for k in (1, 3, 5):
                    row[f'{sname}_k{k}'] = evaluate(q, recommend(R, sim, t, k, m))
            # 隨機挑 3 個鄰居推薦, 重複 200 次取平均, 檢查依結構挑鄰居的效果。
            draws = [evaluate(q, np.argsort(R[rng.choice(others, 3, replace=False)].mean(0))[:m]) for _ in range(200)]
            mean_regret, mean_pct = np.mean(draws, axis=0)
            row['random_neighbours_k3'] = (float(mean_regret), float(mean_pct))
            rows.append(row)

            details: dict[str, str | int | dict[str, float]] = {'design': names[t], 'm': m}
            for method, (regret, percentile) in row.items():
                details[method] = {'regret': regret, 'pct': percentile}
            res['per_design'].append(details)
        for meth in rows[0]:
            reg = np.array([rows[t][meth][0] for t in range(n)])
            pct = np.array([rows[t][meth][1] for t in range(n)])
            gb = np.array([rows[t]['global_best'][1] for t in range(n)])
            diff = pct - gb
            p = np.nan
            if meth != 'global_best' and np.any(diff):
                _, p_value = wilcoxon(pct, gb)
                p = float(np.asarray(p_value, dtype=np.float64))
            res['recommend'].append({'target': tname, 'm': m, 'method': meth, 'mean_regret_%': 100 * reg.mean(),
                                     'mean_pct': pct.mean(), 'wins_vs_global': int((diff < 0).sum()),
                                     'losses_vs_global': int((diff > 0).sum()), 'wilcoxon_p_vs_global': p})
    return S, res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_synthesis_statistics()
    graphs, desc = load_descriptors()
    names = sorted(graphs)
    graphs = {d: graphs[d] for d in names}
    sims = struct_similarities(names, desc, graphs)
    summary = {}
    for tname, idx in TARGETS.items():
        Q = np.array([stats[d][idx] for d in names], dtype=float)
        S, res = run_target(tname, Q, names, sims)
        np.save(OUT / f'pref_sim_{tname}.npy', S)
        pd.DataFrame(res['per_design']).to_json(OUT / f'per_design_{tname}.json', orient='records', indent=1)
        rec = pd.DataFrame(res['recommend'])
        rec.to_csv(OUT / f'recommend_{tname}.csv', index=False)
        summary[tname] = res['mantel']
        print(f'\n===== target: {tname} =====')
        print(f'preference similarity (off-diagonal Spearman): mean {upper(S).mean():.3f}, '
              f'min {upper(S).min():.3f}, max {upper(S).max():.3f}')
        print(pd.DataFrame(res['mantel']).T.round(3).to_string())
        for m in (1, 5, 20):
            sub = rec[(rec.m == m) & rec.method.isin(
                ['random', 'global_best', 'random_neighbours_k3', 'size_only_k3'] +
                [f'{s}_k{k}' for s in sims if s != 'size_only' for k in (1, 3, 5)])]
            print(f'\n-- recommendation m={m} (pct: 0 = best recipe, 0.5 = median) --')
            print(sub.drop(columns=['target', 'm']).sort_values('mean_pct').round(4).to_string(index=False))
    # 用零維物件陣列保存整份字典，讀取端可用 .item() 取回各方法的矩陣。
    np.save(OUT / 'struct_sims.npy', np.asarray(sims, dtype=object), allow_pickle=True)
    (OUT / 'mantel.json').write_text(json.dumps(summary, indent=1))
    (OUT / 'designs.json').write_text(json.dumps(names))


if __name__ == '__main__':
    main()
