"""
先導實驗 A: 加入電路圖特徵, 能否更準確地預測合成品質？

固定梯度提升模型的參數, 分別使用流程特徵(recipe_only)及流程加圖特徵
(recipe_graph)。零值基準(zero)對每條流程都預測該電路的平均品質。
比較課程的未見流程切分()、未見電路切分(set2)，以及逐一留出電路的 27 折驗證。
以均方誤差衡量預測誤差，並用各電路的 Spearman 排名相關衡量流程排序品質。

執行 uv run python -m experiments.pilot_a, 結果寫入 results/pilot_a/。
"""
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import Tensor

from dataset_tools.data import build_split, load_recipe_table, load_synthesis_statistics
from experiments.graph_features import GRAPH_KEYS, FloatArray, GraphDescriptor, IntArray, load_descriptors

# 原始統計資料依序以電路名稱、指標編號及流程編號索引。
SynthesisStats = dict[str, list[list[float]]]
ModelName = Literal['zero', 'recipe_only', 'recipe_graph']

OUT = Path('results/pilot_a')
TARGETS = {'and': 0, 'delay': 4}
LOG_KEYS = {'n_pi', 'n_po', 'n_and', 'n_edges', 'depth', 'fanout_max', 'balance'}


def features(names: list[str], desc: dict[str, GraphDescriptor]) -> tuple[FloatArray, FloatArray]:
    """分別建立每條流程與每個電路的特徵表，供後續依編號查取。"""
    recipes = load_recipe_table().numpy()  # 每列是一條流程，含 20 步操作。
    counts = np.stack([(recipes == o).sum(1) for o in range(7)], 1)
    onehot = np.eye(7)[recipes].reshape(len(recipes), -1)
    rec = np.hstack([counts, onehot])  # 7 種操作的次數，加上各步驟的 20 × 7 個位置特徵。
    gfeat = np.array([[np.log(desc[d][k]) if k in LOG_KEYS else desc[d][k] for k in GRAPH_KEYS]
                      for d in names])  # 每個電路有 12 個圖特徵。
    return rec, gfeat


def zscores(stats: SynthesisStats, names: list[str], idx: int) -> FloatArray:
    """各電路分開計算流程品質的 z 分數；同一電路若全為相同值，就回傳零。"""
    Q = np.array([stats[d][idx] for d in names], dtype=float)
    sd = Q.std(1, keepdims=True)
    return (Q - Q.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)


def design_matrix(rows: IntArray, rec: FloatArray, gfeat: FloatArray, with_graph: bool) -> FloatArray:
    """rows 的兩欄依序是電路與流程編號；每一列對應一筆模型輸入。"""
    d, s = rows[:, 0], rows[:, 1]
    return np.hstack([rec[s], gfeat[d]]) if with_graph else rec[s]


def score(rows: IntArray, y: FloatArray, pred: FloatArray) -> tuple[float, dict[int, float]]:
    """回傳整體均方誤差與各電路的 Spearman 相關；無法區分名次時記為零。"""
    rhos = {}
    for d in np.unique(rows[:, 0]):
        m = rows[:, 0] == d
        rho = 0.0
        if np.ptp(pred[m]) > 0 and np.ptp(y[m]) > 0:
            correlation, _ = spearmanr(pred[m], y[m])
            rho = float(np.asarray(correlation, dtype=np.float64))
        rhos[int(d)] = rho
    return float(np.mean((pred - y) ** 2)), rhos


def fit_predict(
    train: IntArray, test: IntArray, Y: FloatArray, rec: FloatArray,
    gfeat: FloatArray, model: ModelName,
) -> FloatArray:
    if model == 'zero':
        return np.zeros(len(test))
    with_graph = model == 'recipe_graph'
    hgb = HistGradientBoostingRegressor(max_iter=200, early_stopping=False, random_state=0)
    hgb.fit(design_matrix(train, rec, gfeat, with_graph), Y[train[:, 0], train[:, 1]])
    return hgb.predict(design_matrix(test, rec, gfeat, with_graph))


def course_rows(split: str, names: list[str], stats: SynthesisStats) -> tuple[IntArray, IntArray]:
    data = build_split(split, stats)
    idx = {d: names.index(d) for d in data.designs}

    def sample_rows(designs: Tensor, recipes: Tensor) -> IntArray:
        # 課程切分有自己的電路編號，先換成特徵表使用的編號，再與流程配對。
        design_ids = [idx[data.designs[i]] for i in designs.tolist()]
        return np.stack([design_ids, recipes.numpy()], axis=1)

    return sample_rows(data.train_design, data.train_syn), sample_rows(data.test_design, data.test_syn)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_synthesis_statistics()
    graphs, desc = load_descriptors()
    names = sorted(graphs)
    rec, gfeat = features(names, desc)
    allrows = np.array([(d, s) for d in range(len(names)) for s in range(1500)])
    models: list[ModelName] = ['zero', 'recipe_only', 'recipe_graph']
    summary_rows: list[dict[str, str | int | float]] = []
    per_design_rows: list[dict[str, str | float]] = []
    for tname, tidx in TARGETS.items():
        Y = zscores(stats, names, tidx)
        splits = {'set1': [course_rows('set1', names, stats)], 'set2': [course_rows('set2', names, stats)],
                  'LOCO': [(allrows[allrows[:, 0] != d], allrows[allrows[:, 0] == d]) for d in range(len(names))]}
        for sname, folds in splits.items():
            for model in models:
                preds: list[FloatArray] = []
                test_folds: list[IntArray] = []
                for train, test in folds:
                    preds.append(fit_predict(train, test, Y, rec, gfeat, model))
                    test_folds.append(test)
                rows_all, pred = np.vstack(test_folds), np.concatenate(preds)
                mse, rhos = score(rows_all, Y[rows_all[:, 0], rows_all[:, 1]], pred)
                summary_rows.append({'target': tname, 'split': sname, 'model': model, 'mse': mse,
                                'mean_spearman': float(np.mean(list(rhos.values()))), 'n_designs': len(rhos)})
                per_design_rows += [{'target': tname, 'split': sname, 'model': model, 'design': names[d], 'spearman': r}
                               for d, r in rhos.items()]
                print(summary_rows[-1], flush=True)
    summary = pd.DataFrame(summary_rows)
    per_design = pd.DataFrame(per_design_rows)
    summary.to_csv(OUT / 'summary.csv', index=False)
    per_design.to_csv(OUT / 'per_design.csv', index=False)
    print('\n' + summary.round(4).to_string(index=False))
    for tname in TARGETS:
        for sname in ('set2', 'LOCO'):
            p = per_design[(per_design.target == tname) & (per_design.split == sname)]
            w = p.pivot(index='design', columns='model', values='spearman')
            d = w.recipe_graph - w.recipe_only
            _, p_value = wilcoxon(d)
            print(f'\n[{tname} / {sname}] recipe_graph - recipe_only Spearman: mean {d.mean():+.4f}, '
                  f'wins {int((d > 0).sum())}/{len(d)}, Wilcoxon p = {p_value:.4f}')
            print(w[['recipe_only', 'recipe_graph']].assign(diff=d).sort_values('diff').round(3).to_string())


if __name__ == '__main__':
    main()
