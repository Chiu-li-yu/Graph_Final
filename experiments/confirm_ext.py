"""主線正式考試：在 14 個新電路上，一次性檢驗混合推薦。

本檔在執行正式考試之前寫定並 commit(2026-12-09)；commit 之後不改設定。
設定(全部由 27 個課程電路決定，見 experiments/mix.py 與 results/mix/)：
  推薦分數 = (1 − α) × 候選池平均 z + α × 5 個鄰居平均 z；z 越小越好，取最小的 5 組流程。
  α = 0.5、k = 5、推薦 m = 5；主角鄰居 = WL h=3。
  候選池 = 27 個課程電路(新電路彼此不互相參考)；只評分 14 個新電路。
    理由：新電路中有同系列的兄弟(Rocket_full 包含 Rocket_csr、Rocket_muldiv；or1200 包含
    or1200_cpu 等；picorv32 三種設定)，互相參考等於偷看近乎相同電路的答案。
    27 個也和挑 α 時的候選池(26 個)條件接近。
  排除：1500 組流程 AND 數完全相同的電路(xbar)，regret 恆為 0，無法比較。
比較(同樣 α = 0.5)：
  主要：WL 混合 vs 大眾最佳(α = 0)，單尾 Wilcoxon(WL 較小)，α = 0.05。
  次要(兩個一起 Holm)：WL 混合 vs 隨機鄰居(1000 次平均)、WL 混合 vs 只比大小。
判讀(regret 差 = WL − 大眾最佳，單位：百分點；bootstrap 95% 信賴區間)：
  p < 0.05 且區間上界 < 0             → 結構提供了大眾最佳以外的資訊
  否則，區間下界 > −MEANINGFUL         → 就算有幫助，也小到沒有實用價值
  否則                                 → 樣本太少，無法下結論
  MEANINGFUL = 0.1 百分點(約大眾最佳 regret 的六分之一)。

執行
  uv run python -m experiments.confirm_ext --check   只用 27 個課程電路，應重現 mix.py 的 α = 0.5 數字
  uv run python -m experiments.confirm_ext --run     正式考試(只跑一次；結果已存在就拒絕執行)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from dataset_tools.data import load_synthesis_statistics
from experiments import pilot_a, pilot_b
from experiments.download_ext import load_ext_graphs
from experiments.followup import holm
from experiments.graph_features import describe, load_descriptors
from experiments.mix import ALPHAS, bootstrap_ci, regrets

ALPHA = 0.5
MEANINGFUL = 0.1
RANDOM_DRAWS = 1000
TOL = 1e-12  # 配對差的絕對值小於此值視為平手(消除浮點誤差)
OUT = Path('results/confirm_ext')
rng = np.random.default_rng(20261209)


def paired_p(x: np.ndarray, y: np.ndarray) -> float | None:
    """單尾 Wilcoxon(x 較小)；全部平手時回傳 None。"""
    d = x - y
    d[np.abs(d) < TOL] = 0
    return float(wilcoxon(d, alternative='less')[1]) if np.any(d) else None


def verdict(p: float | None, lo: float, hi: float) -> str:
    if p is not None and p < 0.05 and hi < 0:
        return '結構提供了大眾最佳以外的資訊'
    if lo > -MEANINGFUL:
        return '就算有幫助，也小到沒有實用價值'
    return '樣本太少，無法下結論'


def main(check: bool) -> None:
    stats = load_synthesis_statistics()
    graphs, desc = load_descriptors()
    course = sorted(graphs)
    targets = course
    if not check:
        ext = load_ext_graphs()
        targets = sorted(d for d in ext if np.ptp(stats[d][0]) > 0)
        graphs |= {d: ext[d] for d in targets}
        desc |= {d: describe(ext[d]) for d in targets}
    names = sorted(graphs)
    graphs = {d: graphs[d] for d in names}
    idx = np.array([names.index(d) for d in targets])
    cand = [names.index(d) for d in course]
    a = int(np.flatnonzero(ALPHAS == ALPHA)[0])

    Q = np.array([stats[d][0] for d in names], dtype=float)
    Z = pilot_a.zscores(stats, names, 0)
    sims = pilot_b.struct_similarities(names, desc, graphs)
    run = lambda sim: regrets(Z, Q, sim, targets=idx, candidates=cand)[idx]
    full_wl = run(sims['G4_WL_h3'])
    wl, gb = full_wl[:, a], full_wl[:, 0]
    size = run(sims['size_only'])[:, a]
    draws = []
    for _ in range(RANDOM_DRAWS):
        s = rng.random((len(names), len(names)))
        draws.append(run(s + s.T)[:, a])
    rand = np.mean(draws, 0)
    pool_size = len(course) - 1 if check else len(course)

    print(f'{"check(27 個課程電路)" if check else "正式考試"}：目標 {len(idx)} 個，候選池 {pool_size} 個')
    print(f'平均 regret(%)：大眾最佳 {100 * gb.mean():.3f}、WL 混合 {100 * wl.mean():.3f}、'
          f'只比大小 {100 * size.mean():.3f}、隨機鄰居 {100 * rand.mean():.3f}')
    if check:
        return

    d = 100 * (wl - gb)
    lo, hi = bootstrap_ci(d)
    p = paired_p(wl, gb)
    p2 = [paired_p(wl, other) for other in (rand, size)]
    valid = [i for i, x in enumerate(p2) if x is not None]
    holm2: list[float | None] = [None, None]
    for i, h in zip(valid, holm(np.array([p2[i] for i in valid])) if valid else []):
        holm2[i] = float(h)
    summary = {
        'targets': targets, 'pool': 'course designs only', 'pool_size': pool_size, 'alpha': ALPHA, 'k': 5, 'm': 5,
        'mean_regret_pct': {'global_best': 100 * gb.mean(), 'WL_mix': 100 * wl.mean(),
                            'size_mix': 100 * size.mean(), 'random_mix': 100 * rand.mean()},
        'primary': {'mean_diff_pp': float(d.mean()), 'ci95': [lo, hi], 'wins': int((d < 0).sum()),
                    'losses': int((d > 0).sum()), 'wilcoxon_p_one_sided': p, 'verdict': verdict(p, lo, hi)},
        'secondary_holm': dict(zip(('WL_vs_random', 'WL_vs_size'), holm2)),
        'note': 'p 值為 null 表示所有配對差值為零(全部平手)',
        'per_design_regret_pct': {t: {'global_best': 100 * g, 'WL_mix': 100 * w, 'size_mix': 100 * s_, 'random_mix': 100 * r}
                                  for t, g, w, s_, r in zip(targets, gb, wl, size, rand)},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_design_regret_pct'}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    # 必須明確指定 --check 或 --run；拼錯或漏填就退出，避免誤跑正式考試。
    mode = sys.argv[1:]
    if mode not in (['--check'], ['--run']):
        sys.exit('用法：uv run python -m experiments.confirm_ext --check | --run')
    if mode == ['--run'] and (OUT / 'summary.json').exists():
        sys.exit(f'{OUT / "summary.json"} 已存在：正式考試只跑一次，不覆寫。')
    main(check=mode == ['--check'])
