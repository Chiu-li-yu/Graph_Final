"""
先導實驗的補充：處理先導結果文件中列出、但尚未完成的項目。

1. 延遲異常：「大眾最佳」比亂選差，是 bug 還是隨機波動？(每個電路各自打亂結果的虛無分布)
2. G5 子圖特徵: MFFC 大小(後支配樹)與 4-cut 數的分布，加入實驗 B 的 Mantel 檢定。
3. 預先固定的主要設定 k=3、m=5: 以「打亂電路標籤」的置換檢定比較結構鄰居與隨機鄰居，並與大眾最佳比較；多個相似度一起做 Holm 校正。只做 AND 閘數(延遲沒有共同偏好，見第 1 項)。
4. 實驗 A 加強正則化，並加入 G5 摘要特徵，看「加了圖反而變差」是否改善。

執行 uv run python -m experiments.followup, 結果寫入 results/followup/。
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wasserstein_distance, wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor

from dataset_tools.data import load_synthesis_statistics
from experiments import pilot_a, pilot_b
from experiments.graph_features import FloatArray, g5_descriptors, load_descriptors

OUT = Path('results/followup')
rng = np.random.default_rng(2026)
K, M = 3, 5          # 預先固定的主要設定
NULL_DRAWS = 1000


def global_best_pct(Q: FloatArray, m: int = M) -> float:
    R = rankdata(Q, axis=1)
    return float(np.mean([pilot_b.evaluate(Q[t], np.argsort(np.delete(R, t, 0).mean(0), kind='stable')[:m])[1]
                          for t in range(len(Q))]))


def delay_check(stats, names) -> pd.DataFrame:
    rows = []
    for tname, idx in pilot_b.TARGETS.items():
        Q = np.array([stats[d][idx] for d in names], dtype=float)
        null = np.array([global_best_pct(np.array([rng.permutation(q) for q in Q])) for _ in range(300)])
        obs = global_best_pct(Q)
        rows.append({'target': tname, 'global_best_pct': obs, 'null_mean': null.mean(),
                     'null_2.5%': np.percentile(null, 2.5), 'null_97.5%': np.percentile(null, 97.5),
                     'p_better_than_null': (1 + (null <= obs).sum()) / 301,
                     'p_worse_than_null': (1 + (null >= obs).sum()) / 301})
    return pd.DataFrame(rows)


def g5_similarities(names, g5) -> dict[str, FloatArray]:
    n, sims = len(names), {}
    for key in ('mffc', 'max_mffc', 'cuts'):
        m = np.zeros((n, n))
        for i, j in combinations(range(n), 2):
            m[i, j] = m[j, i] = -wasserstein_distance(np.log1p(g5[names[i]][key]), np.log1p(g5[names[j]][key]))
        sims[f'G5_{key}'] = m
    return sims


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1)
    return out


def knn_scores(R, Q, sim) -> np.ndarray:
    """[電路, (regret, 名次百分位)]"""
    return np.array([pilot_b.evaluate(Q[t], pilot_b.recommend(R, sim, t, K, M)) for t in range(len(Q))])


def recommendation_test(Q, sims) -> pd.DataFrame:
    """主要設定下，每種相似度的 regret(提案的主要指標)與名次百分位；
    置換檢定把相似度矩陣的電路標籤打亂；兩個指標都和大眾最佳做配對比較。"""
    R = rankdata(Q, axis=1)
    gb = np.array([pilot_b.evaluate(Q[t], np.argsort(np.delete(R, t, 0).mean(0), kind='stable')[:M])
                   for t in range(len(Q))])
    rows = []
    for name, sim in sims.items():
        sc = knn_scores(R, Q, sim)
        null = []
        for _ in range(NULL_DRAWS):
            p = rng.permutation(len(sim))
            null.append(knn_scores(R, Q, sim[np.ix_(p, p)]).mean(0))
        null = np.array(null)
        row = {'similarity': name}
        for j, metric in enumerate(('regret', 'pct')):
            obs, diff = sc[:, j].mean(), sc[:, j] - gb[:, j]
            row |= {f'mean_{metric}': obs, f'shuffled_mean_{metric}': null[:, j].mean(),
                    f'p_{metric}_vs_shuffled': (1 + (null[:, j] <= obs).sum()) / (NULL_DRAWS + 1),
                    f'global_best_{metric}': gb[:, j].mean(),
                    f'wins_{metric}': int((diff < 0).sum()), f'losses_{metric}': int((diff > 0).sum()),
                    f'wilcoxon_p_{metric}_vs_global': float(wilcoxon(sc[:, j], gb[:, j])[1]) if np.any(diff) else np.nan}
        rows.append(row)
    df = pd.DataFrame(rows)
    for metric in ('regret', 'pct'):
        df[f'holm_p_{metric}_vs_shuffled'] = holm(df[f'p_{metric}_vs_shuffled'].to_numpy())
    return df


def a_followup(stats, names, desc, g5) -> pd.DataFrame:
    rec, gfeat = pilot_a.features(names, desc)
    g5feat = np.array([[np.log1p(g5[d]['mffc']).mean(), (g5[d]['mffc'] >= 3).mean(),
                        np.log1p(g5[d]['max_mffc']).mean(), np.log1p(g5[d]['cuts']).mean(),
                        (g5[d]['cuts'] >= 20).mean()] for d in names])
    feats = {'recipe_only': None, 'recipe_graph': gfeat, 'recipe_graph_g5': np.hstack([gfeat, g5feat]),
             'recipe_g5': g5feat}
    configs = {'default': dict(max_iter=200),
               'regularized': dict(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=500,
                                   l2_regularization=1.0)}
    Y = pilot_a.zscores(stats, names, 0)
    allrows = np.array([(d, s) for d in range(len(names)) for s in range(1500)])
    splits = {'set2': [pilot_a.course_rows('set2', names, stats)],
              'LOCO': [(allrows[allrows[:, 0] != d], allrows[allrows[:, 0] == d]) for d in range(len(names))]}
    out = []
    for cname, cfg in configs.items():
        for fname, gf in feats.items():
            if cname == 'default' and fname in ('recipe_only', 'recipe_graph'):
                continue  # 已在 pilot_a 跑過
            for sname, folds in splits.items():
                preds, tests = [], []
                for train, test in folds:
                    X = lambda r: rec[r[:, 1]] if gf is None else np.hstack([rec[r[:, 1]], gf[r[:, 0]]])
                    hgb = HistGradientBoostingRegressor(early_stopping=False, random_state=0, **cfg)
                    hgb.fit(X(train), Y[train[:, 0], train[:, 1]])
                    preds.append(hgb.predict(X(test)))
                    tests.append(test)
                rows, pred = np.vstack(tests), np.concatenate(preds)
                mse, rhos = pilot_a.score(rows, Y[rows[:, 0], rows[:, 1]], pred)
                for d, r in rhos.items():
                    out.append({'config': cname, 'features': fname, 'split': sname, 'design': names[d],
                                'spearman': r, 'mse': mse})
                print(cname, fname, sname, f'mse {mse:.4f} spearman {np.mean(list(rhos.values())):.4f}', flush=True)
    return pd.DataFrame(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_synthesis_statistics()
    graphs, desc = load_descriptors()
    names = sorted(graphs)
    graphs = {d: graphs[d] for d in names}

    print('\n## 1. delay anomaly: global-best vs no-shared-preference null (m=5)')
    dc = delay_check(stats, names)
    dc.to_csv(OUT / 'delay_check.csv', index=False)
    print(dc.round(4).to_string(index=False))

    print('\n## 2. G5 features + Mantel (AND count)')
    g5 = g5_descriptors(graphs)
    sims = pilot_b.struct_similarities(names, desc, graphs) | g5_similarities(names, g5)
    Q = np.array([stats[d][0] for d in names], dtype=float)
    S = pilot_b.pref_similarity(Q)
    size_diff = -sims['size_only']
    mantel = []
    for name, sim in sims.items():
        r, p = pilot_b.mantel(S, sim)
        rp, pp = pilot_b.mantel(S, sim, size_diff) if name != 'size_only' else (np.nan, np.nan)
        mantel.append({'similarity': name, 'r': r, 'p': p, 'partial_r': rp, 'partial_p': pp})
    mantel = pd.DataFrame(mantel)
    mantel['holm_p'] = holm(mantel.p.to_numpy())
    has_partial = mantel.partial_p.notna()
    mantel.loc[has_partial, 'holm_partial_p'] = holm(mantel.loc[has_partial, 'partial_p'].to_numpy())
    mantel.to_csv(OUT / 'mantel_and.csv', index=False)
    print(mantel.round(4).to_string(index=False))

    print(f'\n## 3. pre-registered recommendation k={K}, m={M} (AND count, pct: 0 = best)')
    rt = recommendation_test(Q, sims)
    rt.to_csv(OUT / 'recommend_main.csv', index=False)
    print(rt.sort_values('mean_pct').round(4).to_string(index=False))

    print('\n## 4. pilot A follow-up (AND count, unseen designs)')
    af = a_followup(stats, names, desc, g5)
    af.to_csv(OUT / 'pilot_a_followup.csv', index=False)
    base = pd.read_csv('results/pilot_a/per_design.csv')
    base = base[(base.target == 'and') & base.split.isin(['set2', 'LOCO']) & (base.model != 'zero')]
    base = base.rename(columns={'model': 'features'}).assign(config='default')
    allr = pd.concat([base[['config', 'features', 'split', 'design', 'spearman']],
                      af[['config', 'features', 'split', 'design', 'spearman']]])
    table = allr.groupby(['split', 'config', 'features']).spearman.mean().unstack('split')
    print(table.round(4).to_string())
    # 同一(設定, 切分)下, 三種圖特徵組合都和同一個基準比較, 視為一組做 Holm 校正。
    comps = []
    for cfg in ('default', 'regularized'):
        for sname in ('set2', 'LOCO'):
            b = allr[(allr.config == cfg) & (allr.features == 'recipe_only') & (allr.split == sname)].set_index('design').spearman
            for f in ('recipe_graph', 'recipe_graph_g5', 'recipe_g5'):
                a = allr[(allr.config == cfg) & (allr.features == f) & (allr.split == sname)].set_index('design').spearman
                d = a - b.reindex(a.index)
                comps.append({'config': cfg, 'split': sname, 'features': f, 'mean_diff': d.mean(),
                              'wins': int((d > 0).sum()), 'n': len(d), 'p': float(wilcoxon(d)[1])})
    comps = pd.DataFrame(comps)
    comps['holm_p_within_config_split'] = comps.groupby(['config', 'split']).p.transform(lambda p: holm(p.to_numpy()))
    comps.to_csv(OUT / 'pilot_a_comparisons.csv', index=False)
    print(comps.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
