"""失敗分析(探索性，只用 27 個課程電路，看過正式考試結果後才做)。

A. 看的範圍不一致：Mantel 用整份 1500 組流程，推薦只看前段。
   只取「大家平均最好」的前 TOP_FRAC 流程，重算專屬偏好相似度，再和 WL 做 Mantel。
   若相關在前段消失，代表 WL 抓到的關係主要不在推薦會用到的那一段。
B. 人氣王：每個電路被其他 26 個電路選進 WL 前 5 名鄰居的次數(平均必為 5)。
   也列出鄰居與目標的大小差距(|log AND 數比|)，WL 與只比大小對照。

執行 uv run python -m experiments.failure，結果寫入 results/failure/。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments import pilot_a, pilot_b
from experiments.graph_features import load_descriptors
from experiments.residual import split_preference
from dataset_tools.data import load_synthesis_statistics

OUT = Path('results/failure')
TOP_FRAC = 0.10
K = 5


def neighbors(sim: np.ndarray) -> np.ndarray:
    """[目標, K] 每個電路在其他電路中最像的 K 個。"""
    s = sim.astype(float).copy()
    np.fill_diagonal(s, -np.inf)
    return np.argsort(-s, axis=1, kind='stable')[:, :K]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_synthesis_statistics()
    graphs, desc = load_descriptors()
    names = sorted(graphs)
    graphs = {d: graphs[d] for d in names}
    Z = pilot_a.zscores(stats, names, 0)
    _, res = split_preference(Z)
    sims = pilot_b.struct_similarities(names, desc, graphs)

    print(f'## A. 只看前 {TOP_FRAC:.0%} 流程的專屬偏好 vs WL h=3(Mantel，單尾，9999 次洗牌)')
    top = np.argsort(Z.mean(0), kind='stable')[:int(TOP_FRAC * Z.shape[1])]
    rows = []
    for label, cols in (('全部 1500 組', slice(None)), (f'前 {len(top)} 組', top)):
        S = np.asarray(spearmanr(res[:, cols], axis=1)[0])
        for sname in ('G4_WL_h3', 'size_only'):
            r, p = pilot_b.mantel(S, sims[sname])
            rows.append({'recipes': label, 'similarity': sname, 'r': r, 'p': p})
    a = pd.DataFrame(rows)
    a.to_csv(OUT / 'mantel_top.csv', index=False)
    print(a.round(4).to_string(index=False))

    print('\n## B. 被選為前 5 名鄰居的次數(平均 = 5)')
    size = np.log([desc[d]['n_and'] for d in names])
    b = {}
    for sname in ('G4_WL_h3', 'size_only'):
        nn = neighbors(sims[sname])
        b[sname] = pd.Series(np.bincount(nn.ravel(), minlength=len(names)), index=names)
        gap = np.exp(np.abs(size[nn] - size[:, None]))  # 鄰居與目標的 AND 數倍數差
        print(f'{sname}: 次數最多 {b[sname].nlargest(3).to_dict()}，從未被選 {int((b[sname] == 0).sum())} 個；'
              f'鄰居大小倍數差 中位數 {np.median(gap):.2f} 倍，最大 {gap.max():.1f} 倍')
    counts = pd.DataFrame(b)
    counts.to_csv(OUT / 'neighbor_counts.csv')
    print(counts.sort_values('G4_WL_h3', ascending=False).to_string())


if __name__ == '__main__':
    main()
