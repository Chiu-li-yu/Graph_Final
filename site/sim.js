// 推薦模擬器的計算，與 experiments/mix.py 的 regrets() 相同；site/check.mjs 會比對兩者。

// 每個電路各自的 z 分數(母體標準差；全部相同時為 0)
export function zscores(Q) {
  return Q.map(q => {
    const n = q.length;
    const mean = q.reduce((a, b) => a + b, 0) / n;
    const sd = Math.sqrt(q.reduce((a, b) => a + (b - mean) ** 2, 0) / n);
    return q.map(v => (v - mean) / (sd > 0 ? sd : 1));
  });
}

const argsort = (arr) => arr.map((v, i) => i).sort((a, b) => arr[a] - arr[b]); // 穩定排序，同 numpy stable

function meanRows(Z, rows) {
  const out = new Array(Z[0].length).fill(0);
  for (const r of rows) for (let s = 0; s < out.length; s++) out[s] += Z[r][s];
  return out.map(v => v / rows.length);
}

// 候選池：課程電路的目標用其他 26 個課程電路；新電路的目標用 27 個課程電路
export function poolFor(data, t) {
  return data.group.map((g, i) => i).filter(i => data.group[i] === 'course' && i !== t);
}

// neighbors: 鄰居編號陣列(依相似度挑，或隨機抽)；回傳推薦的 m 組流程
export function recommend(Z, pool, neighbors, alpha, m) {
  const shared = meanRows(Z, pool);
  const nnMean = meanRows(Z, neighbors);
  const score = shared.map((v, s) => v + alpha * (nnMean[s] - v));
  return argsort(score).slice(0, m);
}

export function nearest(sim, t, pool, k) {
  return argsort(pool.map(j => -sim[t][j])).slice(0, k).map(i => pool[i]);
}

export function regret(q, picks) {
  const best = Math.min(...picks.map(s => q[s]));
  const min = Math.min(...q);
  return (best - min) / min;
}
