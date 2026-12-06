"""樣本外驗證：在 15 個課程未附圖的官方電路上，檢驗 op_effects 的探索性發現。

假設在下載這 15 張圖之前寫定(2026-12-06)，依據 27 個課程電路的探索結果
(fanout1_frac vs rs 效果 ρ = -0.70)。驗證資料與探索資料沒有重疊。

主要假設(單尾，α = 0.05，不校正)：
  V1  單一扇出 AND 比例(fanout1_frac)越高，rs 對 AND 數的效果越負(越有效)。ρ < 0
次要假設(單尾，兩個一起 Holm 校正)：
  V2  fanout1_frac 與 rs -z 效果  ρ < 0
  V3  最大 MFFC 平均大小(log)與 rs 效果  ρ < 0
預測檢定：
  V4  用 27 個電路擬合「rs 效果 ~ fanout1_frac」的直線，預測 15 個新電路；
      絕對誤差比「預測 27 個電路的平均效果」小(單尾 Wilcoxon)。
穩健性：
  V5  同系列變體(Rocket_*、or1200*、picorv32_*)各合併成一個單位(取平均)，重做 V1。
排除規則：1500 條流程的 AND 數完全相同的電路，效果無定義，排除。
(撰寫時已知 xbar 的 AND 數 min = max = 10512；標籤分布在先前檢查資料時看過，圖特徵與效果尚未計算。)

事後註記(驗證完成後加入，不改變上面的假設)：xbar 的效果其實有定義且等於 0，
排除理由更準確的說法是「主分析限於流程會改變 AND 數的電路」。另外補兩項事後分析：
  S1  把 xbar 放回去重做 V1(敏感度分析)。
  S2  「可優化空間」解釋：單一扇出比例與(a)流程間變異係數、(b)最佳流程相對初始圖省下的 AND 比例
      的相關，27 個課程電路與新電路分開計算。

執行：先 uv run python -m experiments.download_ext，再 uv run python -m experiments.validate_ext。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from dataset_tools.data import load_recipe_table, load_synthesis_statistics
from experiments.download_ext import load_ext_graphs
from experiments.graph_features import describe, g5_descriptors
from experiments.op_effects import OPS, op_effects
from experiments.op_effects import holm as holm_adjust

OUT = Path('results/validate_ext')
PERMS = 100000
FAMILIES = {'Rocket': 'Rocket_', 'or1200': 'or1200', 'picorv32': 'picorv32_'}
rng = np.random.default_rng(20261206)


def one_sided_spearman(x, y) -> tuple[float, float]:
    """ρ 與單尾置換 p 值 P(ρ_null <= ρ)。"""
    rx, ry = rankdata(x), rankdata(y)
    r = np.corrcoef(rx, ry)[0, 1]
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(PERMS)])
    return float(r), float((1 + (null <= r).sum()) / (PERMS + 1))


def family(d: str) -> str:
    return next((f for f, p in FAMILIES.items() if d.startswith(p)), d)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_synthesis_statistics()
    recipes = load_recipe_table().numpy()
    counts = np.stack([(recipes == o).sum(1) for o in range(len(OPS))], 1)

    graphs = load_ext_graphs()
    names = sorted(d for d in graphs if np.ptp(stats[d][0]) > 0)
    excluded = sorted(set(graphs) - set(names))
    g5 = g5_descriptors({d: graphs[d] for d in names}, cache='results/cache/g5_ext.npz')
    Q = np.array([stats[d][0] for d in names], dtype=float)
    E = pd.DataFrame(op_effects(Q, counts), index=names, columns=OPS)
    feat = pd.DataFrame({'fanout1_frac': [describe(graphs[d])['fanout1_frac'] for d in names],
                         'max_mffc': [np.log1p(g5[d]['max_mffc']).mean() for d in names]}, index=names)
    table = feat.join(E[['rs', 'rs -z']]).assign(family=[family(d) for d in names])
    table.to_csv(OUT / 'ext_designs.csv')
    print(f'excluded (constant AND count): {excluded}\n')
    print(table.round(4).to_string())

    res = {}
    res['V1'] = one_sided_spearman(feat.fanout1_frac, E['rs'])
    res['V2'] = one_sided_spearman(feat.fanout1_frac, E['rs -z'])
    res['V3'] = one_sided_spearman(feat.max_mffc, E['rs'])
    p2, p3 = res['V2'][1], res['V3'][1]
    holm = dict(zip(('V2', 'V3'), holm_adjust([p2, p3])))

    # V4：以 27 個課程電路擬合，預測新電路
    train_f = pd.read_csv('results/op_effects/features.csv', index_col=0)
    train_e = pd.read_csv('results/op_effects/effects_and.csv', index_col=0)
    slope, intercept = np.polyfit(train_f.fanout1_frac, train_e['rs'], 1)
    err_fit = np.abs(slope * feat.fanout1_frac + intercept - E['rs'])
    err_mean = np.abs(train_e['rs'].mean() - E['rs'])
    v4_p = float(wilcoxon(err_fit, err_mean, alternative='less')[1])

    # V5：系列合併
    fam = table.groupby('family')[['fanout1_frac', 'rs']].mean()
    res['V5'] = one_sided_spearman(fam.fanout1_frac, fam['rs'])

    # 描述性：42 個電路合併
    allf = pd.concat([train_f.fanout1_frac, feat.fanout1_frac])
    alle = pd.concat([train_e['rs'], E['rs']])
    r_all = float(np.corrcoef(rankdata(allf), rankdata(alle))[0, 1])

    # S1：xbar 放回去(效果為 0)
    all15 = sorted(graphs)
    e15 = pd.DataFrame(op_effects(np.array([stats[d][0] for d in all15], dtype=float), counts),
                       index=all15, columns=OPS)
    f15 = pd.Series({d: describe(graphs[d])['fanout1_frac'] for d in all15})
    s1 = one_sided_spearman(f15[all15], e15['rs'])

    # S2：可優化空間的兩種指標(事後分析)
    from experiments.graph_features import load_descriptors
    _, desc27 = load_descriptors()

    def room(names_, nand):
        cv = [np.std(stats[d][0]) / np.mean(stats[d][0]) for d in names_]
        saving = [(nand[d] - min(stats[d][0])) / nand[d] for d in names_]
        return cv, saving

    s2 = {}
    for label, names_, f1, nand in [
            ('course_27', list(train_f.index), train_f.fanout1_frac, {d: desc27[d]['n_and'] for d in train_f.index}),
            ('ext_14', names, feat.fanout1_frac, {d: describe(graphs[d])['n_and'] for d in names})]:
        cv, saving = room(names_, nand)
        s2[label] = {'rho_fanout1_vs_cv': float(np.corrcoef(rankdata(f1[names_]), rankdata(cv))[0, 1]),
                     'rho_fanout1_vs_saving': float(np.corrcoef(rankdata(f1[names_]), rankdata(saving))[0, 1])}

    summary = {
        'n_ext': len(names), 'excluded': excluded, 'n_family_units': len(fam),
        'V1_fanout1_vs_rs': {'rho': res['V1'][0], 'p_one_sided': res['V1'][1]},
        'V2_fanout1_vs_rs-z': {'rho': res['V2'][0], 'p_one_sided': p2, 'holm_p': holm['V2']},
        'V3_maxmffc_vs_rs': {'rho': res['V3'][0], 'p_one_sided': p3, 'holm_p': holm['V3']},
        'V4_prediction': {'train_slope': slope, 'train_intercept': intercept,
                          'mae_fit': float(err_fit.mean()), 'mae_mean': float(err_mean.mean()),
                          'wins': int((err_fit < err_mean).sum()), 'p_one_sided': v4_p},
        'V5_family_units': {'rho': res['V5'][0], 'p_one_sided': res['V5'][1]},
        'descriptive_all_42_rho': r_all,
        'S1_V1_including_xbar': {'n': len(all15), 'rho': s1[0], 'p_one_sided': s1[1]},
        'S2_optimization_room': s2,
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    print('\n' + json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
