"""匯出網頁(site/)用的資料，並產生模擬器的標準答案。

產出
  site/data/demo.json      推薦模擬器：41 個電路的 1500 組 AND 數、大小、三種相似度
  site/data/results.json   網頁圖表：R²、兩張 27×27 相似度、α 折線、正式測試、理想鄰居
  site/data/expected.json  標準答案：用實驗程式(mix.regrets)算出的 regret，供 site/check.mjs 比對

候選池與正式測試相同：課程電路的目標用其他 26 個課程電路；新電路的目標用 27 個課程電路。
理想鄰居 = 只看前 10% 流程的專屬偏好相似度(failure.py 的 oracle_residual_top10)。
  新電路的專屬偏好 = 它的 z − 27 個課程電路的平均 z(新電路不在 failure.py 中，這是延伸算法)。

執行 uv run python -m experiments.export_site(需先跑 residual、mix、confirm_ext、failure)，
再執行 node site/check.mjs 確認網頁的計算和實驗程式一致。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from dataset_tools.data import load_synthesis_statistics
from experiments import pilot_a, pilot_b
from experiments.download_ext import load_ext_graphs
from experiments.failure import TOP_FRAC
from experiments.graph_features import describe, load_descriptors
from experiments.mix import ALPHAS, regrets
from experiments.residual import split_preference

SITE = Path('site/data')


def ideal_similarity(Z: np.ndarray, course: np.ndarray) -> np.ndarray:
    """前 10% 流程的專屬偏好相似度；課程電路之間與 failure.py 完全相同。"""
    _, res_c = split_preference(Z[course])
    top = np.argsort(Z[course].mean(0), kind='stable')[:int(TOP_FRAC * Z.shape[1])]
    res = Z - Z[course].mean(0)            # 新電路：減去 27 個課程電路的平均
    res[course] = res_c                    # 課程電路：留一平均(同 failure.py)
    S = np.asarray(spearmanr(res[:, top], axis=1)[0])
    return S


def main() -> None:
    SITE.mkdir(parents=True, exist_ok=True)
    stats = load_synthesis_statistics()
    graphs, desc = load_descriptors()
    course_names = sorted(graphs)
    ext = load_ext_graphs()
    ext_names = sorted(d for d in ext if np.ptp(stats[d][0]) > 0)  # 排除 xbar
    graphs |= {d: ext[d] for d in ext_names}
    desc |= {d: describe(ext[d]) for d in ext_names}
    names = sorted(graphs)
    graphs = {d: graphs[d] for d in names}
    course = np.array([names.index(d) for d in course_names])
    ext_idx = np.array([names.index(d) for d in ext_names])

    Q = np.array([stats[d][0] for d in names], dtype=float)
    assert np.all(Q == np.round(Q))
    Z = pilot_a.zscores(stats, names, 0)
    sims = pilot_b.struct_similarities(names, desc, graphs)
    sim = {'wl': sims['G4_WL_h3'], 'size': sims['size_only'], 'ideal': ideal_similarity(Z, course)}

    demo = {
        'names': names,
        'group': ['course' if d in course_names else 'ext' for d in names],
        'n_and': [int(desc[d]['n_and']) for d in names],
        'Q': Q.astype(int).tolist(),
        'sim': {k: v.tolist() for k, v in sim.items()},
        'k': 5, 'm': 5,
    }
    (SITE / 'demo.json').write_text(json.dumps(demo, separators=(',', ':')), encoding='utf-8')

    # 標準答案：課程電路用其他 26 個；新電路用 27 個課程電路
    expected = {}
    for k, s in sim.items():
        r = regrets(Z, Q, s, targets=course, candidates=list(course))
        r[ext_idx] = regrets(Z, Q, s, targets=ext_idx, candidates=list(course))[ext_idx]
        expected[k] = r.tolist()
    (SITE / 'expected.json').write_text(json.dumps({'alphas': ALPHAS.tolist(), 'regret': expected}), encoding='utf-8')

    # 和已存的實驗結果對照：證明匯出時的算法沒有走樣
    grid = pd.read_csv('results/mix/regret_by_alpha.csv', index_col=0)
    for k, col in (('wl', 'WL_h3'), ('size', 'size_only')):
        assert np.allclose(100 * np.array(expected[k])[course].mean(0), grid[col].values), k
    oracle = pd.read_csv('results/failure/oracle_neighbors.csv', index_col=0).loc['oracle_residual_top10']
    assert np.allclose(100 * np.array(expected['ideal'])[course].mean(0), oracle[[f'alpha_{a}' for a in ALPHAS]].values)
    formal = json.loads(Path('results/confirm_ext/summary.json').read_text(encoding='utf-8'))
    a5 = int(np.flatnonzero(ALPHAS == 0.5)[0])
    for i, d in zip(ext_idx, ext_names):
        p = formal['per_design_regret_pct'][d]
        assert np.isclose(100 * expected['wl'][i][0], p['global_best']), d
        assert np.isclose(100 * expected['wl'][i][a5], p['WL_mix']), d
        assert np.isclose(100 * expected['size'][i][a5], p['size_mix']), d

    # 網頁圖表資料
    r2 = pd.read_csv('results/residual/r2.csv', index_col=0).R2.reindex(course_names)
    S_res = np.load('results/residual/pref_similarity_residual.npy')
    assert S_res.shape == (27, 27)
    # 熱圖的電路順序：依專屬偏好相似度做平均連結分群，口味相近的排在一起(兩張熱圖共用)
    order = leaves_list(linkage(squareform(1 - S_res, checks=False), 'average')).tolist()
    results = {
        'course': course_names,
        'order27': order,
        'r2': r2.round(4).tolist(),
        'wl27': np.round(sim['wl'][np.ix_(course, course)], 4).tolist(),
        'res27': np.round(S_res, 4).tolist(),
        'alpha_grid': {'alphas': ALPHAS.tolist(), **{c: grid[c].round(4).tolist() for c in grid.columns}},
        'formal': {'mean': formal['mean_regret_pct'], 'primary': formal['primary'],
                   'per_design': formal['per_design_regret_pct']},
        'oracle': pd.read_csv('results/failure/oracle_neighbors.csv').round(4).to_dict('records'),
    }
    (SITE / 'results.json').write_text(json.dumps(results, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'匯出 {len(names)} 個電路(課程 {len(course)}、新 {len(ext_idx)})到 {SITE.resolve()}；與實驗結果一致')


if __name__ == '__main__':
    main()
