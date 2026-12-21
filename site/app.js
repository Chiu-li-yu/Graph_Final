import { zscores, poolFor, recommend, nearest, regret } from './sim.js';

const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
const svgBox = (w, h) => el('svg', { viewBox: `0 0 ${w} ${h}`, 'aria-hidden': 'true' });
const fmt = (n) => n.toLocaleString('en-US');
const pct = (r, d = 3) => `${(100 * r).toFixed(d)}%`;
const $ = (id) => document.getElementById(id);

// 1500 組配方的分布，加上幾條標記線；marks: [{value, cls}]
function recipeStrip(box, q, marks, { width = 560, height = 210, bins = 48 } = {}) {
  const pad = { l: 8, r: 8, t: 10, b: 26 };
  const lo = Math.min(...q), hi = Math.max(...q), span = hi - lo || 1;
  const x = (v) => pad.l + ((v - lo) / span) * (width - pad.l - pad.r);
  const counts = new Array(bins).fill(0);
  for (const v of q) counts[Math.min(bins - 1, Math.floor(((v - lo) / span) * bins))]++;
  const cmax = Math.max(...counts), base = height - pad.b, bw = (width - pad.l - pad.r) / bins;
  const svg = svgBox(width, height);
  counts.forEach((c, i) => {
    const h = (c / cmax) * (base - pad.t);
    if (c) svg.append(el('rect', { class: 'bar', x: pad.l + i * bw + 0.5, y: base - h, width: Math.max(bw - 1, 1), height: h }));
  });
  svg.append(el('line', { class: 'axis', x1: pad.l, x2: width - pad.r, y1: base, y2: base }));
  svg.append(el('text', { x: pad.l, y: height - 6 }, fmt(lo)));
  svg.append(el('text', { x: width - pad.r, y: height - 6, 'text-anchor': 'end' }, fmt(hi)));
  // 標記線的說明放在下方表格的圖例裡，避免文字擠在一起
  for (const m of marks) { const mx = x(m.value); svg.append(el('line', { class: m.cls, x1: mx, x2: mx, y1: pad.t, y2: base })); }
  box.replaceChildren(svg);
}

// 橫條圖：rows [{name, value, cls}]
function hbars(box, rows, { max, label = (v) => v.toFixed(2), rowH = 22, nameW = 150, width = 760 } = {}) {
  const top = 6, h = top + rows.length * rowH + 6, x0 = nameW, x1 = width - 70;
  const vmax = max ?? Math.max(...rows.map((r) => r.value));
  const svg = svgBox(width, h);
  rows.forEach((r, i) => {
    const y = top + i * rowH, w = Math.max(0, (r.value / vmax) * (x1 - x0));
    svg.append(el('text', { class: 'name', x: x0 - 10, y: y + rowH * 0.68, 'text-anchor': 'end' }, r.name));
    svg.append(el('rect', { class: `hbar ${r.cls || ''}`, x: x0, y: y + 4, width: w, height: rowH - 8, rx: 1 }));
    svg.append(el('text', { class: 'val', x: x0 + w + 6, y: y + rowH * 0.68 }, label(r.value)));
  });
  svg.append(el('line', { class: 'axis', x1: x0, x2: x0, y1: top, y2: h - 6 }));
  box.replaceChildren(svg);
}

// 熱圖：顏色深淺用矩陣內的排名(Mantel 也只看排名)，對角線留白
function heatmap(box, M, order, names) {
  const n = order.length, cell = 12, left = 92, top = 4;
  const vals = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) vals.push(M[order[i]][order[j]]);
  const sorted = [...vals].sort((a, b) => a - b);
  const rank = (v) => { let lo = 0, hi = sorted.length; while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < v) lo = m + 1; else hi = m; } return lo / (sorted.length - 1); };
  const svg = svgBox(left + n * cell + 4, top + n * cell + 4);
  order.forEach((a, i) => {
    svg.append(el('text', { class: 'cell-lbl', x: left - 6, y: top + i * cell + cell * 0.78, 'text-anchor': 'end' }, names[a]));
    order.forEach((b, j) => {
      if (i === j) return;
      const r = el('rect', { class: 'heat', x: left + j * cell, y: top + i * cell, width: cell - 1, height: cell - 1, 'fill-opacity': (0.06 + 0.9 * rank(M[a][b])).toFixed(3) });
      r.append(el('title', {}, `${names[a]} 和 ${names[b]}：${M[a][b].toFixed(2)}`));
      svg.append(r);
    });
  });
  box.replaceChildren(svg);
}

const [data, res] = await Promise.all(['data/demo.json', 'data/results.json'].map((f) => fetch(f).then((r) => r.json())));
const Z = zscores(data.Q);

// hero：iir 的 1500 種配方，只畫分布
recipeStrip($('hero-chart'), data.Q[data.names.indexOf('iir')], []);

// 圖 1：R²
hbars($('fig-r2'), res.course.map((name, i) => ({ name, value: res.r2[i] })).sort((a, b) => b.value - a.value),
  { max: 1, rowH: 18, nameW: 120 });

// 圖 2：兩張熱圖
heatmap($('fig-heat-wl'), res.wl27, res.order27, res.course);
heatmap($('fig-heat-res'), res.res27, res.order27, res.course);

// 圖 3：α 折線
{
  const g = res.alpha_grid, W = 760, H = 300, pad = { l: 56, r: 24, t: 16, b: 40 };
  const all = [...g.WL_h3, ...g.size_only, ...g.random], lo = 0.5, hi = Math.ceil(Math.max(...all) * 10) / 10;
  const x = (i) => pad.l + (i / (g.alphas.length - 1)) * (W - pad.l - pad.r);
  const y = (v) => pad.t + ((hi - v) / (hi - lo)) * (H - pad.t - pad.b);
  const svg = svgBox(W, H);
  for (let v = lo; v <= hi + 1e-9; v += 0.1) {
    svg.append(el('line', { class: 'grid', x1: pad.l, x2: W - pad.r, y1: y(v), y2: y(v) }));
    svg.append(el('text', { x: pad.l - 8, y: y(v) + 4, 'text-anchor': 'end' }, `${v.toFixed(1)}%`));
  }
  g.alphas.forEach((a, i) => svg.append(el('text', { x: x(i), y: H - 16, 'text-anchor': 'middle' }, `α = ${a}`)));
  svg.append(el('line', { class: 'line-global', x1: pad.l, x2: W - pad.r, y1: y(g.WL_h3[0]), y2: y(g.WL_h3[0]) }));
  for (const [key, cls] of [['random', 'rand'], ['size_only', 'size'], ['WL_h3', 'wl']]) {
    svg.append(el('polyline', { class: `line-${cls}`, points: g[key].map((v, i) => `${x(i)},${y(v)}`).join(' ') }));
    g[key].forEach((v, i) => svg.append(el('circle', { class: `pt-${cls}`, cx: x(i), cy: y(v), r: cls === 'wl' ? 4.5 : 3.5 })));
  }
  const best = g.WL_h3.indexOf(Math.min(...g.WL_h3));
  svg.append(el('text', { class: 'val', x: x(best), y: y(g.WL_h3[best]) + 20, 'text-anchor': 'middle' }, `${g.WL_h3[best].toFixed(3)}%`));
  svg.append(el('text', { class: 'val', x: W - pad.r, y: y(g.WL_h3[0]) - 6, 'text-anchor': 'end' }, `大眾最佳 ${g.WL_h3[0].toFixed(3)}%`));
  $('fig-alpha').replaceChildren(svg);
}

// 圖 5：正式測試逐電路
{
  const rows = Object.entries(res.formal.per_design).sort((a, b) => a[1].global_best - b[1].global_best);
  const W = 760, rowH = 26, pad = { l: 130, r: 24, t: 8, b: 34 }, H = pad.t + rows.length * rowH + pad.b;
  const vmax = Math.ceil(Math.max(...rows.flatMap(([, v]) => Object.values(v))) * 2) / 2;
  const x = (v) => pad.l + (v / vmax) * (W - pad.l - pad.r);
  const svg = svgBox(W, H);
  for (let v = 0; v <= vmax + 1e-9; v += 0.5) {
    svg.append(el('line', { class: 'grid', x1: x(v), x2: x(v), y1: pad.t, y2: H - pad.b }));
    svg.append(el('text', { x: x(v), y: H - 12, 'text-anchor': 'middle' }, `${v.toFixed(1)}%`));
  }
  rows.forEach(([name, v], i) => {
    const cy = pad.t + i * rowH + rowH / 2;
    svg.append(el('text', { class: 'name', x: pad.l - 12, y: cy + 4, 'text-anchor': 'end' }, name));
    svg.append(el('circle', { class: 'pt-rand', cx: x(v.random_mix), cy, r: 4 }));
    svg.append(el('rect', { class: 'pt-size', x: x(v.size_mix) - 4, y: cy - 4, width: 8, height: 8 }));
    svg.append(el('circle', { class: 'pt-global', cx: x(v.global_best), cy, r: 6 }));
    svg.append(el('circle', { class: 'pt-wl', cx: x(v.WL_mix), cy, r: 3.5 }));
  });
  $('fig-formal').replaceChildren(svg);
}

// 圖 6：理想鄰居(只用其他 26 個電路挑 α)
{
  const o = Object.fromEntries(res.oracle.map((r) => [r.neighbors, r]));
  hbars($('fig-ideal'), [
    { name: '大眾最佳', value: o.WL_h3['alpha_0.0'], cls: 'ink' },
    { name: 'WL 鄰居', value: o.WL_h3.loo_regret, cls: 'wl' },
    { name: '理想鄰居（全部 1500 組）', value: o.oracle_residual_all.loo_regret },
    { name: '理想鄰居（前 10%）', value: o.oracle_residual_top10.loo_regret },
  ], { label: (v) => `${v.toFixed(3)}%`, rowH: 34, nameW: 200 });
}

// 圖 7：第二部分的 Spearman(數字來自組員的實驗表)
{
  const cfg = ['base', 'remove inverter info', 'direction=undirected', 'direction=bidir', 'pool=max', 'pool=mean', 'pool=sum', '僅配方', '配方加手工圖特徵'];
  const sets = {
    'Set1（未見配方）': [[0.598, 0.008], [0.543, 0.010], [0.584, 0.020], [0.621, 0.009], [0.602, 0.003], [0.561, 0.005], [0.431, 0.134], [0.308, 0.028], [0.602, 0.031]],
    'Set2（未見電路）': [[0.454, 0.036], [0.393, 0.004], [0.464, 0.026], [0.456, 0.027], [0.448, 0.046], [0.421, 0.040], [0.373, 0.086], [0.484, 0.012], [0.407, 0.036]],
  };
  const W = 760, rowH = 26, nameW = 160, colW = (W - nameW) / 2, top = 30, H = top + cfg.length * rowH + 30, lo = 0.2, hi = 0.8;
  const svg = svgBox(W, H);
  cfg.forEach((c, i) => svg.append(el('text', { class: 'name', x: nameW - 12, y: top + i * rowH + rowH / 2 + 4, 'text-anchor': 'end' }, c)));
  Object.entries(sets).forEach(([title, vals], k) => {
    const x0 = nameW + k * colW + 24, x1 = x0 + colW - 60, x = (v) => x0 + ((v - lo) / (hi - lo)) * (x1 - x0);
    svg.append(el('text', { class: 'name', x: (x0 + x1) / 2, y: 14, 'text-anchor': 'middle' }, title));
    for (let v = lo; v <= hi + 1e-9; v += 0.2) {
      svg.append(el('line', { class: 'grid', x1: x(v), x2: x(v), y1: top - 4, y2: H - 24 }));
      svg.append(el('text', { x: x(v), y: H - 8, 'text-anchor': 'middle' }, v.toFixed(1)));
    }
    svg.append(el('line', { class: 'ref', x1: x(vals[0][0]), x2: x(vals[0][0]), y1: top - 4, y2: H - 24 }));
    const rec = vals[cfg.indexOf('僅配方')][0];
    svg.append(el('line', { class: 'ref-recipe', x1: x(rec), x2: x(rec), y1: top - 4, y2: H - 24 }));
    vals.forEach(([m, s], i) => {
      const cy = top + i * rowH + rowH / 2;
      svg.append(el('line', { class: 'err', x1: x(Math.max(lo, m - s)), x2: x(Math.min(hi, m + s)), y1: cy, y2: cy }));
      svg.append(el('circle', { class: i === 0 ? 'pt-base' : cfg[i] === '僅配方' ? 'pt-size' : cfg[i] === '配方加手工圖特徵' ? 'pt-global' : 'pt-ab', cx: x(m), cy, r: 4.5 }));
    });
  });
  $('fig-ablation').replaceChildren(svg);
}

// 推薦模擬器
{
  const sel = $('sim-design'), alphaIn = $('sim-alpha'), redraw = $('sim-redraw');
  for (const [g, label] of [['course', '課程電路（27 個）'], ['ext', '新電路（14 個）']]) {
    const og = document.createElement('optgroup');
    og.label = label;
    data.names.forEach((n, i) => { if (data.group[i] === g) og.append(new Option(`${n}（${fmt(data.n_and[i])} 個閘）`, i)); });
    sel.append(og);
  }
  sel.value = String(data.names.indexOf('iir'));
  const kindName = { wl: 'WL 鄰居', size: '只比大小', random: '隨機鄰居', ideal: '理想鄰居' };
  let randomNN = null;
  const drawRandom = (pool) => [...pool].sort(() => Math.random() - 0.5).slice(0, data.k); // ponytail: 粗略洗牌，示範用

  function update() {
    const t = Number(sel.value), kind = document.querySelector('input[name="kind"]:checked').value;
    const alpha = Number(alphaIn.value), q = data.Q[t], pool = poolFor(data, t);
    $('sim-alpha-out').textContent = alpha.toFixed(2);
    redraw.hidden = kind !== 'random';
    if (kind === 'random' && (!randomNN || randomNN.t !== t)) randomNN = { t, nn: drawRandom(pool) };
    const nn = kind === 'random' ? randomNN.nn : nearest(data.sim[kind], t, pool, data.k);
    const picks = recommend(Z, pool, nn, alpha, data.m), gpicks = recommend(Z, pool, nn, 0, data.m);
    const best = (p) => Math.min(...p.map((s) => q[s]));
    const r = regret(q, picks), rg = regret(q, gpicks), isWL = kind === 'wl';
    $('sim-title').textContent = `${data.names[t]} 的 1500 組配方`;
    recipeStrip($('sim-chart'), q, [
      { value: best(gpicks), cls: 'mark-global' }, { value: Math.min(...q), cls: 'mark-best' },
      { value: best(picks), cls: isWL ? 'mark-wl' : 'mark-other' }]);
    const row = (sw, name, v, rr, hl) => `<tr${hl ? ' class="hl"' : ''}><td><span class="sw ${sw}" aria-hidden="true"></span>${name}</td><td class="num">${fmt(v)}</td><td class="num">${pct(rr)}</td></tr>`;
    $('sim-table').innerHTML = row('sw-global', '大眾最佳', best(gpicks), rg)
      + row(isWL ? 'sw-wl' : 'sw-other', `${kindName[kind]}，α = ${alpha.toFixed(2)}`, best(picks), r, isWL)
      + row('sw-best', '1500 組中最好的', Math.min(...q), 0);
    const d = 100 * (rg - r);
    $('sim-verdict').textContent = Math.abs(d) < 1e-9 ? '這次推薦和大眾最佳一樣好。'
      : `這次推薦比大眾最佳${d > 0 ? '好' : '差'} ${Math.abs(d).toFixed(3)} 個百分點。`;
    const ratios = nn.map((j) => Math.max(data.n_and[j], data.n_and[t]) / Math.min(data.n_and[j], data.n_and[t]));
    $('sim-nn').innerHTML = nn.map((j, i) => `<tr><td>${data.names[j]}</td><td class="num">${fmt(data.n_and[j])}</td><td class="num">差 ${ratios[i].toFixed(1)} 倍</td></tr>`).join('');
    const med = [...ratios].sort((a, b) => a - b)[2];
    $('sim-size').textContent = `${data.names[t]} 有 ${fmt(data.n_and[t])} 個閘；這 5 個鄰居和它的大小差距中位數是 ${med.toFixed(1)} 倍。`;
  }
  sel.addEventListener('change', update);
  alphaIn.addEventListener('input', update);
  document.querySelectorAll('input[name="kind"]').forEach((r) => r.addEventListener('change', update));
  redraw.addEventListener('click', () => { randomNN = null; update(); });
  update();
}

// 目錄：標出目前讀到的章節
{
  const links = new Map([...document.querySelectorAll('.toc a')].map((a) => [a.getAttribute('href').slice(1), a]));
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) {
      links.forEach((a) => a.removeAttribute('aria-current'));
      links.get(e.target.id)?.setAttribute('aria-current', 'true');
    }
  }, { rootMargin: '0px 0px -70% 0px' });
  links.forEach((a, id) => { const s = document.getElementById(id); if (s) io.observe(s); });
}
