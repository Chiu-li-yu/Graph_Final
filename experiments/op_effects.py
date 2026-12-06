"""
方案二：哪些圖結構會讓某個化簡操作特別有效？

操作代碼(OpenABC datagen/utilities/synthID2SeqMapping.py): 
0 rf, 1 rf -z, 2 rw, 3 rw -z, 4 rs, 5 rs -z, 6 b

操作效果：每條流程的 20 步都從 7 種操作均勻抽樣，所以比較「某操作用得多」與「用得少」的流程，
近似一個隨機化實驗。效果 = 100 × (用 ≥4 次的流程平均相對品質 − 用 ≤1 次的流程平均相對品質), 
相對品質 = 品質 / 該電路 1500 條流程的平均。負值表示這個操作用得越多，結果越小(越好)。
因為每條流程固定 20 步，多用一種操作就少用其他操作，所以效果是「相對於其他操作」的。

事先固定的假設(雙尾檢定，3 個主要檢定做 Holm 校正)：
  H1 rf 對 AND 數的效果 vs 平均 MFFC 大小      預期 ρ < 0(MFFC 越大，rf 越有效)
  H2 rw 對 AND 數的效果 vs 平均 4-cut 數       預期 ρ < 0
  H3 b  對深度的效果   vs 不平衡度 depth/log2(n) 預期 ρ < 0
對照：(a) 拆半信度：效果本身量得準嗎；(b) 配對專一性：特徵只對「對應」的操作有關；(c) 控制電路規模的偏相關；(d) 留一電路預測效果，與「預測平均效果」的基準比較。

執行 uv run python -m experiments.op_effects，結果寫入 results/op_effects/。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon

from dataset_tools.data import load_recipe_table, load_synthesis_statistics
from experiments.graph_features import FloatArray, g5_descriptors, load_descriptors

OUT = Path('results/op_effects')
OPS = ['rf', 'rf -z', 'rw', 'rw -z', 'rs', 'rs -z', 'b']
TARGETS = {'and': 0, 'depth': 2}
HYPOTHESES = [('H1', 'rf', 'and', 'mffc'), ('H2', 'rw', 'and', 'cuts'), ('H3', 'b', 'depth', 'imbalance')]
PERMS = 10000
rng = np.random.default_rng(2026)


def op_effects(Q: FloatArray, counts: np.ndarray, rows: np.ndarray | None = None) -> FloatArray:
    """回傳 [電路, 操作] 的效果矩陣；rows 可只用部分流程(拆半信度用)。"""
    if rows is None:
        rows = np.arange(Q.shape[1])
    rel = Q[:, rows] / Q.mean(1, keepdims=True)
    c = counts[rows]
    return np.stack([100 * (rel[:, c[:, o] >= 4].mean(1) - rel[:, c[:, o] <= 1].mean(1))
                     for o in range(len(OPS))], 1)


def perm_spearman(x: FloatArray, y: FloatArray, z: FloatArray | None = None) -> tuple[float, float]:
    """Spearman ρ(x, y)(若給 z 則為控制 z 的偏相關)，雙尾置換 p 值(打亂 y)。"""
    rx, ry = rankdata(x), rankdata(y)
    rz = None if z is None else rankdata(z)

    def stat(ry_):
        if rz is None:
            return np.corrcoef(rx, ry_)[0, 1]
        rxy, rxz, ryz = np.corrcoef([rx, ry_, rz])[[0, 0, 1], [1, 2, 2]]
        return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    r = stat(ry)
    null = np.array([stat(rng.permutation(ry)) for _ in range(PERMS)])
    return float(r), float((1 + (np.abs(null) >= abs(r)).sum()) / (PERMS + 1))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1)
    return out


def loco_prediction(effect: FloatArray, feat: FloatArray) -> dict[str, float]:
    """留一電路：用其餘 26 個電路的線性迴歸(效果 ~ 特徵)預測，對照「預測其餘電路的平均效果」。"""
    err_fit, err_mean = [], []
    for t in range(len(effect)):
        m = np.arange(len(effect)) != t
        slope, intercept = np.polyfit(feat[m], effect[m], 1)
        err_fit.append(abs(slope * feat[t] + intercept - effect[t]))
        err_mean.append(abs(effect[m].mean() - effect[t]))
    err_fit, err_mean = np.array(err_fit), np.array(err_mean)
    return {'loco_mae_fit': err_fit.mean(), 'loco_mae_mean': err_mean.mean(),
            'loco_wins': int((err_fit < err_mean).sum()), 'loco_wilcoxon_p': float(wilcoxon(err_fit, err_mean)[1])}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_synthesis_statistics()
    graphs, desc = load_descriptors()
    names = sorted(graphs)
    g5 = g5_descriptors({d: graphs[d] for d in names})
    recipes = load_recipe_table().numpy()
    counts = np.stack([(recipes == o).sum(1) for o in range(len(OPS))], 1)

    feats = pd.DataFrame({
        'mffc': [np.log1p(g5[d]['mffc']).mean() for d in names],
        'max_mffc': [np.log1p(g5[d]['max_mffc']).mean() for d in names],
        'cuts': [np.log1p(g5[d]['cuts']).mean() for d in names],
        'imbalance': [np.log(desc[d]['balance']) for d in names],
        'fanout1_frac': [desc[d]['fanout1_frac'] for d in names],
        'log_size': [np.log(desc[d]['n_and']) for d in names],
    }, index=names)

    E, rel = {}, {}
    for tname, idx in TARGETS.items():
        Q = np.array([stats[d][idx] for d in names], dtype=float)
        E[tname] = op_effects(Q, counts)
        # (a) 拆半信度：隨機分兩半各算一次效果，跨電路的 Spearman；再用 Spearman-Brown 換算成全樣本信度
        rs = []
        for _ in range(200):
            p = rng.permutation(Q.shape[1])
            a, b = op_effects(Q, counts, p[:750]), op_effects(Q, counts, p[750:])
            rs.append([spearmanr(a[:, o], b[:, o])[0] for o in range(len(OPS))])
        r = np.nanmean(rs, 0)
        rel[tname] = 2 * r / (1 + r)
        pd.DataFrame(E[tname], index=names, columns=OPS).to_csv(OUT / f'effects_{tname}.csv')

    print('## operation effects (% change in QoR, negative = op helps); mean over 27 designs, '
          'designs where op helps, split-half reliability')
    for tname in TARGETS:
        e = E[tname]
        table = pd.DataFrame({'mean_effect_%': e.mean(0), 'sd_across_designs': e.std(0),
                              'n_designs_helps': (e < 0).sum(0), 'reliability': rel[tname]}, index=OPS)
        print(f'\n[{tname}]\n' + table.round(3).to_string())

    print('\n## pre-registered hypotheses')
    rows = []
    for hid, op, tname, f in HYPOTHESES:
        e = E[tname][:, OPS.index(op)]
        r, p = perm_spearman(feats[f].to_numpy(), e)
        rp, pp = perm_spearman(feats[f].to_numpy(), e, feats['log_size'].to_numpy())
        rows.append({'hyp': hid, 'op': op, 'target': tname, 'feature': f, 'rho': r, 'p': p,
                     'partial_rho_size': rp, 'partial_p': pp, **loco_prediction(e, feats[f].to_numpy())})
    hyp = pd.DataFrame(rows)
    hyp['holm_p'] = holm(hyp.p)
    hyp.to_csv(OUT / 'hypotheses.csv', index=False)
    print(hyp.round(4).to_string(index=False))

    print('\n## specificity matrix: Spearman rho(feature, op effect) — exploratory, no correction')
    for tname in TARGETS:
        m = pd.DataFrame([[spearmanr(feats[f], E[tname][:, o])[0] for o in range(len(OPS))] for f in feats],
                         index=feats.columns, columns=OPS)
        m.to_csv(OUT / f'specificity_{tname}.csv')
        print(f'\n[{tname}]\n' + m.round(2).to_string())

    feats.to_csv(OUT / 'features.csv')


if __name__ == '__main__':
    main()
