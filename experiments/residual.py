"""主線第一步：專屬偏好。

偏好 = 共通部分 + 專屬部分。
  z[d, s]     ：電路 d 對流程 s 的 AND 數 z 分數(越小越好)
  共通[d, s]  ：其他 26 個電路在流程 s 的平均 z 分數(留一法，不含自己)
  專屬[d, s]  ：z[d, s] − 共通[d, s]
輸出
  1. 每個電路的 R² = corr(z[d], 共通[d])²：共通部分能解釋多少。
  2. Mantel：結構相似度 vs「原始偏好相似」與「專屬偏好相似」並列。
     主要：WL h=3；機制(兩個一起 Holm)：MFFC、4-cut 分布；對照：只比大小。

執行 uv run python -m experiments.residual，結果寫入 results/residual/。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dataset_tools.data import load_synthesis_statistics
from experiments import pilot_a, pilot_b
from experiments.followup import g5_similarities, holm
from experiments.graph_features import FloatArray, g5_descriptors, load_descriptors

OUT = Path('results/residual')
SIMS = {'G4_WL_h3': 'primary', 'G5_mffc': 'mechanism', 'G5_cuts': 'mechanism', 'size_only': 'control'}


def split_preference(Z: FloatArray) -> tuple[FloatArray, FloatArray]:
    """回傳(共通, 專屬)；共通部分用留一平均。"""
    n = len(Z)
    shared = (Z.sum(0, keepdims=True) - Z) / (n - 1)
    return shared, Z - shared


def _selfcheck() -> None:
    # 筆記裡的 3 電路 × 4 流程例子
    Z = np.array([[-1.2, -0.4, 0.3, 1.3], [-1.0, 0.5, -0.6, 1.1], [-1.3, -0.2, 0.2, 1.3]])
    _, res = split_preference(Z)
    assert np.allclose(res[0], [-0.05, -0.55, 0.5, 0.1])
    assert np.allclose(res[1], [0.25, 0.8, -0.85, -0.2])


def main() -> None:
    _selfcheck()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_synthesis_statistics()
    graphs, desc = load_descriptors()
    names = sorted(graphs)
    graphs = {d: graphs[d] for d in names}  # struct_similarities 要求順序與 names 相同

    Z = pilot_a.zscores(stats, names, 0)
    shared, res = split_preference(Z)
    r2 = pd.Series([np.corrcoef(Z[d], shared[d])[0, 1] ** 2 for d in range(len(names))], index=names, name='R2')
    r2.to_csv(OUT / 'r2.csv')
    print('## 1. 共通部分能解釋的比例 R²')
    print(r2.sort_values().round(3).to_string())
    print(f'平均 {r2.mean():.3f}，中位數 {r2.median():.3f}\n')

    sims = pilot_b.struct_similarities(names, desc, graphs) | g5_similarities(names, g5_descriptors(graphs))
    S_raw = pilot_b.pref_similarity(Z)
    S_res = np.asarray(spearmanr(res, axis=1)[0])
    np.save(OUT / 'pref_similarity_residual.npy', S_res)
    rows = []
    for name, role in SIMS.items():
        r_raw, p_raw = pilot_b.mantel(S_raw, sims[name])
        r_res, p_res = pilot_b.mantel(S_res, sims[name])
        rows.append({'similarity': name, 'role': role, 'r_raw': r_raw, 'p_raw': p_raw,
                     'r_residual': r_res, 'p_residual': p_res})
    mt = pd.DataFrame(rows)
    mech = mt.role == 'mechanism'
    mt.loc[mech, 'holm_p_residual'] = holm(mt.loc[mech, 'p_residual'].to_numpy())
    mt.to_csv(OUT / 'mantel.csv', index=False)
    print('## 2. Mantel(單尾，9999 次洗牌)：原始偏好 vs 專屬偏好')
    print(mt.round(4).to_string(index=False))

    # H3：結構不只是規模。放在上面之後計算，不改變上面已有的置換亂數順序。
    size_diff = -sims['size_only']  # |log AND 數差|
    r, p = pilot_b.mantel(S_res, sims['G4_WL_h3'], size_diff)
    pd.DataFrame([{'similarity': 'G4_WL_h3', 'control': 'abs_log_and_diff', 'partial_r': r, 'partial_p': p}]
                 ).to_csv(OUT / 'partial_mantel_h3.csv', index=False)
    print(f'\n## 3. H3 偏 Mantel(控制 |log AND 數差|)：WL h=3 vs 專屬偏好 partial r = {r:.4f}, p = {p:.4f}')


if __name__ == '__main__':
    main()
