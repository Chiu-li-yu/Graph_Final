"""主線第二步：混合推薦(27 個課程電路，練習題)。

推薦分數[s] = 共通[s] + α × (5 個鄰居的平均 z[s] − 共通[s])
  共通 = 候選池(不含目標)的平均 z 分數；z 越小越好，推薦分數最小的 5 組流程。
  α = 0 即大眾最佳；α = 1 即只看 5 個鄰居。
評分：regret = (推薦 5 組中最好的 AND 數 − 1500 組中最好的) / 1500 組中最好的，越小越好。
挑 α 的兩種算法(差距就是「挑選帶進來的運氣」)：
  偷看版：用 27 個電路挑 α，再用同樣 27 個電路報告。
  留一版：評分電路 t 時，只用其他 26 個電路(且候選池也不含 t)挑 α。
鄰居：WL h=3(主角)、只比大小(對照)、隨機(對照，平均 RANDOM_DRAWS 次)。
探索：每個電路各自最好的 α，和 R² 的關係(只看看，不下結論)。

執行 uv run python -m experiments.mix(需先跑 experiments.residual)，結果寫入 results/mix/。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from dataset_tools.data import load_synthesis_statistics
from experiments import pilot_a, pilot_b
from experiments.graph_features import FloatArray, load_descriptors

OUT = Path('results/mix')
ALPHAS = np.array([0, 0.25, 0.5, 1, 2])
K = M = 5
RANDOM_DRAWS = 100
rng = np.random.default_rng(20261208)


def regrets(Z: FloatArray, Q: FloatArray, sim: FloatArray, exclude: int | None = None,
            targets=None, candidates=None) -> FloatArray:
    """[目標電路, α] 的 regret；候選池 = candidates(預設全部)扣掉目標本身與 exclude。
    只計算 targets(預設全部)的列，其他列與被排除的目標填 nan。"""
    n = len(Z)
    out = np.full((n, len(ALPHAS)), np.nan)
    cand = range(n) if candidates is None else candidates
    for t in range(n) if targets is None else targets:
        if t == exclude:
            continue
        pool = np.array([j for j in cand if j not in (t, exclude)])
        shared = Z[pool].mean(0)
        nn = pool[np.argsort(-sim[t, pool], kind='stable')[:K]]
        resid = Z[nn].mean(0) - shared
        for a, alpha in enumerate(ALPHAS):
            picks = np.argsort(shared + alpha * resid, kind='stable')[:M]
            out[t, a] = pilot_b.evaluate(Q[t], picks)[0]
    return out


def evaluate_sim(Z: FloatArray, Q: FloatArray, sim: FloatArray) -> dict:
    full = regrets(Z, Q, sim)
    peek_a = int(np.argmin(full.mean(0)))
    loo_a = [int(np.nanargmin(np.nanmean(regrets(Z, Q, sim, exclude=t), 0))) for t in range(len(Z))]
    return {'by_alpha': full, 'peek_alpha': ALPHAS[peek_a], 'peek': full[:, peek_a],
            'loo_alpha': ALPHAS[loo_a], 'loo': full[np.arange(len(Z)), loo_a]}


def bootstrap_ci(d: FloatArray, n: int = 10000) -> tuple[float, float]:
    means = rng.choice(d, (n, len(d))).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _selfcheck() -> None:
    # α = 0 時鄰居不影響推薦：任何相似度都應得到同樣的 regret。
    r = np.random.default_rng(0)
    Q = r.integers(100, 120, (8, 50)).astype(float)
    Z = (Q - Q.mean(1, keepdims=True)) / Q.std(1, keepdims=True)
    a, b = regrets(Z, Q, r.random((8, 8))), regrets(Z, Q, r.random((8, 8)))
    assert np.allclose(a[:, 0], b[:, 0])


def main() -> None:
    _selfcheck()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_synthesis_statistics()
    graphs, desc = load_descriptors()
    names = sorted(graphs)
    graphs = {d: graphs[d] for d in names}
    Q = np.array([stats[d][0] for d in names], dtype=float)
    Z = pilot_a.zscores(stats, names, 0)
    sims = pilot_b.struct_similarities(names, desc, graphs)

    res = {'WL_h3': evaluate_sim(Z, Q, sims['G4_WL_h3']), 'size_only': evaluate_sim(Z, Q, sims['size_only'])}
    draws = []
    for _ in range(RANDOM_DRAWS):
        s = rng.random((len(Z), len(Z)))
        draws.append(evaluate_sim(Z, Q, s + s.T))
    res['random'] = {'by_alpha': np.mean([d['by_alpha'] for d in draws], 0),
                     'peek': np.mean([d['peek'] for d in draws], 0), 'loo': np.mean([d['loo'] for d in draws], 0),
                     'peek_alpha': np.nan, 'loo_alpha': np.concatenate([d['loo_alpha'] for d in draws])}
    gb = res['WL_h3']['by_alpha'][:, 0]  # α = 0：大眾最佳

    print('## 1. 每個 α 的平均 regret(%)，27 個電路')
    grid = pd.DataFrame({k: 100 * v['by_alpha'].mean(0) for k, v in res.items()}, index=ALPHAS).rename_axis('alpha')
    grid.to_csv(OUT / 'regret_by_alpha.csv')
    print(grid.round(3).to_string())

    print('\n## 2. 偷看版 vs 留一版(%)；大眾最佳 =', f'{100 * gb.mean():.3f}')
    rows = []
    for k, v in res.items():
        d = v['loo'] - gb
        alphas, counts = np.unique(v['loo_alpha'], return_counts=True)
        rows.append({'neighbors': k, 'peek_alpha': v['peek_alpha'], 'peek_regret': 100 * v['peek'].mean(),
                     'loo_regret': 100 * v['loo'].mean(), 'loo_alpha_picked': dict(zip(alphas.tolist(), counts.tolist())),
                     'loo_minus_global': 100 * d.mean(), 'ci95': tuple(100 * x for x in bootstrap_ci(d)),
                     'wins': int((d < 0).sum()), 'losses': int((d > 0).sum()),
                     'wilcoxon_p_one_sided': float(wilcoxon(v['loo'], gb, alternative='less')[1]) if np.any(d) else np.nan})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / 'summary.csv', index=False)
    print(summary.round(3).to_string(index=False))

    print('\n## 3. 探索：每個電路各自最好的 α vs R²(只看看)')
    r2 = pd.read_csv('results/residual/r2.csv', index_col=0).R2.reindex(names)
    full = res['WL_h3']['by_alpha']
    best_alpha = ALPHAS[np.argmin(full, 1)]  # 並列時取最小的 α
    ex = pd.DataFrame({'R2': r2, 'best_alpha': best_alpha, 'regret_gain_vs_global_%': 100 * (gb - full.min(1))}, index=names)
    ex.to_csv(OUT / 'per_design_best_alpha.csv')
    rho, p = spearmanr(ex.R2, ex.best_alpha)
    print(ex.sort_values('R2').round(3).to_string())
    print(f'Spearman(R², 最佳 α) = {rho:.3f}, p = {p:.3f}(雙尾，未校正)')


if __name__ == '__main__':
    main()
