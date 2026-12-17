// 確認網頁模擬器(sim.js)和實驗程式算出的 regret 完全一致。
// 先跑 uv run python -m experiments.export_site，再執行 node site/check.mjs
import { readFileSync } from 'node:fs';
import { zscores, poolFor, recommend, nearest, regret } from './sim.js';

const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url)));
const data = read('./data/demo.json');
const { alphas, regret: expected } = read('./data/expected.json');
const Z = zscores(data.Q);
let checked = 0, bad = [];
for (const kind of ['wl', 'size', 'ideal']) {
  data.names.forEach((name, t) => {
    const pool = poolFor(data, t);
    const nn = nearest(data.sim[kind], t, pool, data.k);
    alphas.forEach((a, i) => {
      const r = regret(data.Q[t], recommend(Z, pool, nn, a, data.m));
      const e = expected[kind][t][i];
      checked++;
      if (Math.abs(r - e) > 1e-12) bad.push(`${kind} ${name} α=${a}: 網頁 ${r} vs 實驗 ${e}`);
    });
  });
}
if (bad.length) { console.error(bad.join('\n')); process.exit(1); }
console.log(`一致：${checked} 個 regret(3 種鄰居 × ${data.names.length} 個電路 × ${alphas.length} 個 α)`);
