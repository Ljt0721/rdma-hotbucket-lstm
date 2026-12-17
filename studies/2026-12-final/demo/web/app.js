'use strict';
/* ---------------------------------------------------------------- i18n */
const ZH = {
  title: '代价感知的 LSTM 热点 bucket 复制', subtitle: 'RDMA 实体状态键值存储 · 10 万实体 · 16 个内存节点',
  tab_overview: '项目总览', tab_lab: '复制实验室', tab_replay: '战场回放', tab_results: '实验结果',
  hero_h: 'LSTM 能否在热点到来之前，提前选对要复制的数据？',
  hero_p: '仿真把每个实体的状态存放在分布式键值存储中。实体按地图格子分成 bucket，再哈希到各个内存节点。交战集中时，少数 bucket 承担了大部分读请求，最忙的节点拖慢每一个窗口。把热点 bucket 复制到空闲节点可以缓解，但副本需要准备时间，所以系统必须提前决策。',
  t_entities: '个实体（1,000 个编队 × 100）', t_buckets: '个 bucket，每个地图格子一个', t_nodes: '个内存节点，每窗复制 8 个', t_workloads: '类负载：3 个真实数据集 + 2 代战场',
  pipe_h: '同一条流水线，只有预测这一步不同',
  p1: '仿真', p1s: '战场生成器每 30 秒产生每个 bucket 的读写请求',
  p2: '预测', p2s: '先知、LSTM、线性模型、EWMA、照抄、Recent-window —— 只用截至 t − H 的数据',
  p3: '复制', p3s: '把预测最热的 8 个 bucket 复制到最空闲的节点',
  p4: '计分', p4s: '最忙节点决定窗口耗时；副本也要承担写入',
  find_h: '实验发现了什么',
  f1h: '准备时间带来机会', f1p: '没有准备时间时，照抄上一窗的热点就已接近最优。',
  f2h: '负载节奏决定机会来得多快', f2p: '高烈度战斗 10 分钟内就有 11.8 点空间；按历史校准的战斗要 60 分钟才有 3.3 点。',
  f3h: '可学习结构决定 LSTM 能拿回多少', f3p: 'LSTM 在 v1 中追回约一半差距，在 v4 中约七分之一，在 Twitter、维基、阿里云上为零。',
  go_lab: '打开复制实验室 →', go_replay: '回放一场战斗 →',
  run_h: '1 · 运行一个场景', workload: '负载', scenario: '评估场景', lead: '准备时间 H', run_btn: '▶ 启动仿真',
  run_note: '后端按该随机种子实时运行冻结的生成器，核对与正式评估的场景逐位一致，再回放各方法在预先登记的评估中做出的复制决策。',
  console_h: '后端控制台', perf_h: '2 · 各方法的性能', mem_h: '3 · 某一窗口的内存节点',
  lg_bucket: '本节点的 bucket（颜色 = 本窗口读请求数）', lg_rep: '收到的副本', lg_src: '正被复制出去的 bucket', lg_busy: '复制后最忙的节点',
  ops_h: '本窗口的复制操作', rp_need: '请先在复制实验室运行一个场景，或直接点击加载。', method: '方法', rp_load: '加载回放',
  nodes_h: '本窗口各内存节点负载', nodes_note: '灰色：不复制时 · 彩色：该方法复制后。最高的一根决定窗口耗时。',
  ev_h: '战场事件', lg_blue: '蓝方实体', lg_red: '红方实体', lg_reads: '每个 bucket 的读请求', lg_repmap: '被复制的 bucket', lg_front: '战线',
  foot: '刘谨滔 · DMT2309228 · 厦门大学马来西亚分校 · 所有数字均来自预先登记的正式评估',
  m_oracle: '先知（完美预测）', m_lstm: 'LSTM', m_ridge_nb: '线性模型 + 邻居', m_ewma: 'EWMA', m_last: '照抄上一窗', m_recent_window: 'Recent-window',
  saved: '比不复制节省', copies: '新建副本', cum_h: '累计节省的时间（%）', window: '窗口', wtime: '窗口耗时', norep: '不复制',
  entities: '存活实体', getsw: '本窗口读请求', putsw: '本窗口写请求', busiest: '最忙节点负载', day: '第', dayu: '天', night: '夜间', battle: '战斗时间',
  replicate: '复制', reads_moved: '次读转移', writes_mirrored: '次写同步到副本', no_ops: '本窗口没有新的复制操作（沿用上一窗的副本）', kept: '沿用',
  ev_main_effort_attack: '主攻发起', ev_main_effort_planned: '黄昏策划主攻', ev_counterattack: '反击突出部', ev_raid: '夜间袭扰', ev_probe: '白天试探', ev_rout: '部队溃退', ev_operation: '进攻行动',
  blue: '蓝方', red: '红方', running: '运行中…', loaded: '已加载', choose: '选择',
};
let LANG = 'en';
const T = (k, en) => (LANG === 'zh' && ZH[k]) || en || k;
const EN = {};
function applyI18n() {
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const k = el.dataset.i18n; if (!(k in EN)) EN[k] = el.textContent;
    el.textContent = LANG === 'zh' ? (ZH[k] || EN[k]) : EN[k];
  });
  document.getElementById('lang').textContent = LANG === 'zh' ? 'English' : '中文';
  drawOverviewChart(); renderResults(); if (S.summary) { renderCards(); drawCum(); loadWindow(S.t); }
  fillMethodSelects(); if (S.meta) { const v = $('wl').value; $('wl').innerHTML = Object.keys(S.meta.workloads).map(k => `<option value="${k}" ${k === v ? 'selected' : ''}>${WLNAME(k)}</option>`).join(''); } if (RP.frames) drawFrame();
}

/* ---------------------------------------------------------------- constants */
const METHODS = ['oracle', 'lstm', 'ridge_nb', 'ewma', 'last', 'recent_window'];
const MLABEL = { oracle: 'Oracle (perfect forecast)', lstm: 'LSTM', ridge_nb: 'Ridge + neighbours', ewma: 'EWMA', last: 'Copy last window', recent_window: 'Recent-window' };
const MCOL = { oracle: '#0f172a', lstm: '#7c3aed', ridge_nb: '#0ea5e9', ewma: '#64748b', last: '#a3a3a3', recent_window: '#d6d3d1' };
const ml = m => T('m_' + m, MLABEL[m]);
const $ = id => document.getElementById(id);
const fmt = (v, d = 0) => Number(v).toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: d });
const S = { meta: null, wl: 'v1', scn: 50, H: 20, summary: null, t: 0, win: null, playing: null };
const RP = { frames: null, i: 0, playing: null, key: null };

/* ---------------------------------------------------------------- tabs */
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));
document.querySelectorAll('[data-go]').forEach(b => b.onclick = () => showTab(b.dataset.go));
function showTab(id) {
  document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === id));
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('on', p.id === id));
  if (id === 'replay' && S.summary && (!RP.frames || RP.key !== rpKey())) loadReplay();
}
$('lang').onclick = () => { LANG = LANG === 'en' ? 'zh' : 'en'; applyI18n(); };

/* ---------------------------------------------------------------- small svg helper */
function svg(w, h, inner) { return `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:${w}px">${inner}</svg>`; }
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');

/* ---------------------------------------------------------------- overview chart */
const HEAD = { v1: [[0.5, 0.20, 0.03], [2.5, 1.53, 0.82], [5, 4.73, 2.81], [10, 11.75, 5.72]],
  v4: [[0.5, 0.08, 0.01], [2.5, 0.19, 0.01], [5, 0.31, 0.02], [10, 0.57, 0.03], [30, 1.69, 0.15], [60, 3.32, 0.48]] };
function headroomChart() {
  const W = 1100, H = 330, y0 = 270, sc = 190 / 12; let g = '';
  const title = LANG === 'zh' ? '空间来得越快，LSTM 拿回越多（评估集，N=16，计入写入）' : 'The faster the headroom appears, the more the LSTM recovers (evaluation, N = 16, write-aware)';
  g += `<text x="10" y="22" font-size="16" font-weight="650" fill="#172033">${title}</text>`;
  const panels = [['v1', 30, 440, LANG === 'zh' ? 'v1 高烈度（5 小时）' : 'v1 · high intensity (5 h)'], ['v4', 520, 560, LANG === 'zh' ? 'v4 按历史校准（72 小时）' : 'v4 · historically calibrated (72 h)']];
  for (const [k, x0, w, lab] of panels) {
    const rows = HEAD[k], band = w / rows.length, bw = Math.min(46, band * .55);
    g += `<text x="${x0}" y="56" font-size="14" font-weight="600" fill="#172033">${lab}</text><line x1="${x0}" x2="${x0 + w}" y1="${y0}" y2="${y0}" stroke="#94a3b8"/>`;
    rows.forEach(([lead, hd, gn], i) => {
      const x = x0 + i * band + (band - bw) / 2;
      g += `<rect x="${x}" y="${y0 - hd * sc}" width="${bw}" height="${hd * sc}" fill="#cbd5e1"><title>${lead} min: headroom ${hd} pt</title></rect>`;
      g += `<rect x="${x}" y="${y0 - gn * sc}" width="${bw}" height="${gn * sc}" fill="#7c3aed"><title>LSTM gain ${gn} pt</title></rect>`;
      g += `<text x="${x + bw / 2}" y="${y0 - hd * sc - 6}" text-anchor="middle" font-size="12" fill="#5b6577">${hd}</text>`;
      if (hd >= 1) g += `<text x="${x + bw / 2}" y="${y0 - hd * sc - 22}" text-anchor="middle" font-size="12" font-weight="600" fill="#7c3aed">${Math.round(100 * gn / hd)}%</text>`;
      g += `<text x="${x + bw / 2}" y="${y0 + 18}" text-anchor="middle" font-size="12" fill="#5b6577">${lead}${LANG === 'zh' ? ' 分钟' : ' min'}</text>`;
    });
  }
  g += `<rect x="30" y="${H - 18}" width="12" height="12" fill="#cbd5e1"/><text x="48" y="${H - 8}" font-size="12.5" fill="#172033">${LANG === 'zh' ? '可争取的空间：先知 − 照抄（百分点）' : 'Headroom: oracle minus copy-last (points)'}</text>`;
  g += `<rect x="370" y="${H - 18}" width="12" height="12" fill="#7c3aed"/><text x="388" y="${H - 8}" font-size="12.5" fill="#172033">${LANG === 'zh' ? 'LSTM 比照抄多拿回的部分（紫色数字 = 占比）' : 'Recovered by LSTM over copy-last (purple % = share)'}</text>`;
  return svg(W, H, g);
}
function drawOverviewChart() { $('ov-chart').innerHTML = headroomChart(); }

/* ---------------------------------------------------------------- lab: setup & run */
async function init() {
  S.meta = await (await fetch('/api/meta')).json();
  const wl = $('wl'); wl.innerHTML = Object.keys(S.meta.workloads).map(k => `<option value="${k}">${WLNAME(k)}</option>`).join('');
  $('scn').innerHTML = S.meta.scenarios.map(s => `<option value="${s}">#${s}</option>`).join('');
  wl.onchange = fillLeads; fillLeads(); fillMethodSelects();
  $('run').onclick = run; applyI18n();
}
function fillLeads() {
  const w = S.meta.workloads[$('wl').value]; const def = $('wl').value === 'v1' ? 20 : 120;
  $('lead').innerHTML = w.leads.map(h => `<option value="${h}" ${h === def ? 'selected' : ''}>${h * 0.5} min (H = ${h})</option>`).join('');
}
function fillMethodSelects() {
  for (const [id, def] of [['mA', 'lstm'], ['mB', 'ewma'], ['rpm', 'lstm']]) {
    const el = $(id), cur = el.value || def;
    el.innerHTML = METHODS.map(m => `<option value="${m}" ${m === cur ? 'selected' : ''}>${ml(m)}</option>`).join('');
  }
}
function log(msg) { const c = $('console'); c.textContent += msg + '\n'; c.scrollTop = c.scrollHeight; }
async function runJob(wl, scn, H, onMsg) {   // start a backend job and poll its progress
  const { job } = await (await fetch(`/api/start?wl=${wl}&scn=${scn}&H=${H}`)).json();
  let n = 0, quiet = 0;
  while (true) {
    await new Promise(r => setTimeout(r, 300));
    let st; try { st = await (await fetch(`/api/status?job=${encodeURIComponent(job)}&since=${n}`)).json(); } catch (e) { if (++quiet > 100) throw new Error('backend not responding'); continue; }
    n = st.n; st.msgs.forEach(onMsg);
    if (st.error) throw new Error(st.error);
    if (st.done) return;
  }
}
async function run() {
  S.wl = $('wl').value; S.scn = +$('scn').value; S.H = +$('lead').value;
  $('run').disabled = true; $('console').textContent = ''; $('prog').style.width = '0';
  log(`> run ${S.wl} scenario #${S.scn}, lead time ${S.H * 0.5} min, N = 16 nodes, k = 8 replicas per window`);
  let lastLog = -1;
  try {
    await runJob(S.wl, S.scn, S.H, m => {
      if (m.kind === 'progress') {
        $('prog').style.width = (100 * m.t / m.T) + '%';
        const step = Math.floor(m.t / (m.T / 8)); if (step !== lastLog) { lastLog = step; log(`  simulating window ${fmt(m.t)} / ${fmt(m.T)}  (${m.elapsed} s)`); }
      } else if (m.kind === 'log') log('  ' + m.msg);
    });
    $('prog').style.width = '100%'; log('  done — results below');
    S.summary = await (await fetch(`/api/summary?wl=${S.wl}&scn=${S.scn}&H=${S.H}`)).json(); RP.frames = null; showLab();
  } catch (e) { log('ERROR ' + e.message); }
  $('run').disabled = false;
}

/* ---------------------------------------------------------------- lab: results */
function showLab() {
  $('lab-results').classList.remove('hidden'); renderCards(); drawCum();
  const s = S.summary, sl = $('tslider'); sl.min = s.start; sl.max = s.start + s.T - 1;
  // start on the window where LSTM beats EWMA the most (among sampled points)
  let best = 0, bi = 0; s.idx.forEach((t, i) => { const d = s.methods.ewma.busiest[i] - s.methods.lstm.busiest[i]; if (d > best) { best = d; bi = i; } });
  sl.value = s.idx[bi]; sl.oninput = () => loadWindow(+sl.value);
  $('evmarks').innerHTML = s.events.filter(e => /attack|operation|counter/.test(e.type)).map(e => `<i style="left:${100 * e.window / s.windows}%"></i>`).join('');
  $('play').onclick = togglePlay; $('mA').onchange = $('mB').onchange = () => renderWindow();
  loadWindow(+sl.value);
}
function renderCards() {
  const s = S.summary, top = s.methods.oracle.score;
  $('cards').innerHTML = METHODS.map(m => {
    const d = s.methods[m];
    return `<div class="mcard ${m === 'lstm' ? 'lstm' : ''}"><div class="nm">${ml(m)}</div><div class="sc" style="color:${m === 'lstm' ? '#7c3aed' : '#172033'}">${fmt(100 * d.score, 2)}%</div>
      <div class="bar"><i style="width:${Math.max(0, 100 * d.score / top)}%;background:${MCOL[m]}"></i></div>
      <div class="sub">${T('saved', 'time saved vs no replication')} · ${T('copies', 'new copies')} ${fmt(d.copies)}</div></div>`;
  }).join('');
}
function drawCum() {
  const s = S.summary, W = 700, H = 470, L = 46, R = 175, y0 = 260, top = 30;
  const all = METHODS.flatMap(m => s.methods[m].curve.slice(20)); const lo = Math.min(0, ...all), hi = Math.max(...all);
  const X = i => L + i / (s.idx.length - 1) * (W - L - R), Y = v => y0 - (v - lo) / (hi - lo) * (y0 - top);
  let g = `<text x="0" y="16" font-size="14" font-weight="600" fill="#172033">${T('cum_h', 'Cumulative time saved vs no replication (%)')}</text>`;
  for (let k = 0; k <= 4; k++) { const v = lo + (hi - lo) * k / 4; g += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#eef1f5"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end" font-size="11" fill="#5b6577">${fmt(v, 0)}</text>`; }
  for (const m of [...METHODS].reverse()) {
    const c = s.methods[m].curve; const pts = c.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(' ');
    g += `<polyline points="${pts}" fill="none" stroke="${MCOL[m]}" stroke-width="${m === 'lstm' ? 3 : 1.6}" ${m === 'oracle' ? 'stroke-dasharray="5 4"' : ''}/>`;
  }
  const ends = METHODS.map(m => [m, Y(s.methods[m].curve.at(-1))]).sort((a, b) => a[1] - b[1]);
  let last = -99; for (const [m, y] of ends) { const yy = Math.max(y, last + 14); last = yy; g += `<text x="${W - R + 6}" y="${yy + 4}" font-size="11.5" fill="${m === 'recent_window' ? '#8a8580' : MCOL[m]}" font-weight="${m === 'lstm' ? 700 : 400}">${ml(m)}</text>`; }
  g += `<text x="${L}" y="${y0 + 22}" font-size="11.5" fill="#5b6577">${clock(s.idx[0])}</text><text x="${W - R}" y="${y0 + 22}" text-anchor="end" font-size="11.5" fill="#5b6577">${clock(s.idx.at(-1))}</text>`;
  // second panel: gap to EWMA, the strongest simple baseline
  const gy0 = 440, gtop = 320, gaps = ['oracle', 'lstm', 'ridge_nb'].map(m => [m, s.methods[m].curve.map((v, i) => v - s.methods.ewma.curve[i])]);
  const gv = gaps.flatMap(([, c]) => c.slice(20)), glo = Math.min(0, ...gv), ghi = Math.max(0.01, ...gv), GY = v => gy0 - (v - glo) / (ghi - glo) * (gy0 - gtop);
  g += `<text x="0" y="${gtop - 14}" font-size="13" font-weight="600" fill="#172033">${LANG === 'zh' ? '相对 EWMA 的累计差距（百分点）' : 'Cumulative gap to EWMA (points)'}</text>`;
  g += `<line x1="${L}" x2="${W - R}" y1="${GY(0)}" y2="${GY(0)}" stroke="#94a3b8"/><text x="${L - 6}" y="${GY(0) + 4}" text-anchor="end" font-size="11" fill="#5b6577">0</text><text x="${L - 6}" y="${GY(ghi) + 4}" text-anchor="end" font-size="11" fill="#5b6577">${fmt(ghi, 2)}</text>`;
  for (const [m, c] of gaps) g += `<polyline points="${c.map((v, i) => i < 20 ? '' : `${X(i).toFixed(1)},${GY(v).toFixed(1)}`).join(' ')}" fill="none" stroke="${MCOL[m]}" stroke-width="${m === 'lstm' ? 3 : 1.6}" ${m === 'oracle' ? 'stroke-dasharray="5 4"' : ''}/><text x="${W - R + 6}" y="${GY(c.at(-1)) + 4}" font-size="11.5" fill="${MCOL[m]}" font-weight="${m === 'lstm' ? 700 : 400}">${ml(m)} ${c.at(-1) >= 0 ? '+' : ''}${fmt(c.at(-1), 2)}</text>`;
  $('cum').innerHTML = svg(W, H, g);
}
function clock(t) {
  if (S.wl === 'v4') { const h = 6 + t / 120, d = Math.floor(h / 24) + 1, hh = h % 24; return `${LANG === 'zh' ? `第 ${d} 天` : `Day ${d}`} ${String(Math.floor(hh)).padStart(2, '0')}:${String(Math.round((hh % 1) * 60) % 60).padStart(2, '0')}`; }
  const s = t * 30; return `${T('battle', 'battle time')} ${String(Math.floor(s / 3600)).padStart(2, '0')}:${String(Math.floor(s / 60) % 60).padStart(2, '0')}`;
}
let winReq = 0;
async function loadWindow(t) {
  const id = ++winReq; const r = await (await fetch(`/api/window?wl=${S.wl}&scn=${S.scn}&H=${S.H}&t=${t}`)).json();
  if (id !== winReq) return; S.win = r; S.t = r.t; renderWindow();
}
function heatColor(v, max) {
  if (!v) return '#eef1f5'; const x = Math.min(1, Math.log1p(v) / Math.log1p(max));
  const stops = [[238, 241, 245], [253, 230, 138], [245, 158, 11], [180, 83, 9]]; const p = x * 3, i = Math.min(2, Math.floor(p)), f = p - i;
  const c = stops[i].map((a, k) => Math.round(a + (stops[i + 1][k] - a) * f)); return `rgb(${c})`;
}
const bname = b => `(${Math.floor(b / 16)},${b % 16})`;
function renderWindow() {
  const r = S.win; if (!r) return; const s = S.summary;
  $('tlabel').textContent = `${clock(r.t)} · ${T('window', 'window')} ${fmt(r.t)} / ${fmt(s.windows)}`;
  const maxG = Math.max(...r.gets, 1), maxB = Math.max(...r.methods.last.before);
  for (const [box, sel, stat] of [['memA', 'mA', 'mAstat'], ['memB', 'mB', 'mBstat']]) {
    const m = $(sel).value, d = r.methods[m], busy = d.after.indexOf(Math.max(...d.after));
    const saved = 100 * (1 - d.time / d.none);
    $(stat).innerHTML = `${T('wtime', 'window time')} <b>${fmt(d.time)}</b> · ${T('norep', 'no replication')} ${fmt(d.none)} · <b style="color:${saved > 0 ? '#16a34a' : '#dc2626'}">${saved >= 0 ? '−' : '+'}${fmt(Math.abs(saved), 1)}%</b>`;
    let html = '';
    for (let n = 0; n < 16; n++) {
      const home = s.nodeOf.map((x, b) => x === n ? b : -1).filter(b => b >= 0);
      const reps = d.chosen.map((b, j) => d.target[j] === n ? b : -1).filter(b => b >= 0);
      html += `<div class="node ${n === busy ? 'busy' : ''}"><div class="nh"><b>N${String(n).padStart(2, '0')}</b><span>${fmt(d.after[n])}</span></div>
        <div class="lb"><i style="width:${100 * d.before[n] / maxB}%;background:#cbd5e1"></i><i style="width:${100 * d.after[n] / maxB}%;background:${MCOL[m] === '#d6d3d1' ? '#a8a29e' : MCOL[m]};opacity:.85"></i></div>
        <div class="cells">${home.map(b => `<div class="cell ${d.chosen.includes(b) ? 'src' : ''}" style="background:${heatColor(r.gets[b], maxG)}" title="bucket ${bname(b)} · ${r.gets[b]} reads · ${r.puts[b]} writes"></div>`).join('')}
        ${reps.map(b => `<div class="rep" style="border-color:${MCOL[m] === '#d6d3d1' ? '#a8a29e' : MCOL[m]};background:${heatColor(r.gets[b] / 2, maxG)}" title="replica of ${bname(b)} from N${String(s.nodeOf[b]).padStart(2, '0')}"></div>`).join('')}</div></div>`;
    }
    $(box).innerHTML = html;
  }
  const m = $('mA').value, d = r.methods[m];
  $('ops').innerHTML = d.chosen.map((b, j) => {
    const fresh = !d.prev.includes(b);
    return `<div><span class="tag" style="color:${MCOL[m]}">${fresh ? T('replicate', 'REPLICATE') : T('kept', 'KEEP')}</span>${ml(m)} · bucket ${bname(b)} · N${String(s.nodeOf[b]).padStart(2, '0')} → N${String(d.target[j]).padStart(2, '0')} · ${fmt(r.gets[b] / 2)} ${T('reads_moved', 'reads moved')} · ${fmt(r.puts[b])} ${T('writes_mirrored', 'writes mirrored to the replica')}</div>`;
  }).join('');
}
function togglePlay() {
  if (S.playing) { clearInterval(S.playing); S.playing = null; $('play').textContent = '▶'; return; }
  $('play').textContent = '❚❚'; const step = S.wl === 'v4' ? 10 : 1;
  S.playing = setInterval(() => { const sl = $('tslider'); let v = +sl.value + step; if (v > +sl.max) v = +sl.min; sl.value = v; loadWindow(v); }, 450);
}

/* ---------------------------------------------------------------- replay */
const rpKey = () => `${S.wl}/${S.scn}/${S.H}/${$('rpm').value}`;
$('rpload').onclick = loadReplay; $('rpm').onchange = loadReplay;
let OFF = null;
function offsets(n) { // deterministic gaussian jitter, std 2 km, for up to n formations x 100 entities
  OFF = new Float32Array(n * 200); let s = 12345; const r = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < n * 100; i++) { const u = Math.max(r(), 1e-9), v = r(), m = Math.sqrt(-2 * Math.log(u)) * 2; OFF[2 * i] = m * Math.cos(6.2832 * v); OFF[2 * i + 1] = m * Math.sin(6.2832 * v); }
}
async function loadReplay() {
  if (!S.summary) { S.wl = $('wl').value; S.scn = +$('scn').value; S.H = +$('lead').value; }
  $('rp-info').textContent = `${T('running', 'loading…')} ${S.wl} #${S.scn}`;
  if (!S.summary) { await runJob(S.wl, S.scn, S.H, () => {}); S.summary = await (await fetch(`/api/summary?wl=${S.wl}&scn=${S.scn}&H=${S.H}`)).json(); showLab(); }
  const r = await (await fetch(`/api/frames?wl=${S.wl}&scn=${S.scn}&H=${S.H}&method=${$('rpm').value}`)).json();
  RP.frames = r.frames; RP.km = r.km; RP.key = rpKey(); if (!OFF) offsets(1500);
  const sl = $('rpslider'); sl.min = 0; sl.max = RP.frames.length - 1; sl.oninput = () => { RP.i = +sl.value; drawFrame(); };
  { let bi = 0, bd = 1e9; RP.frames.forEach((fr, i) => { const d = Math.abs(fr.t - S.t); if (fr.after && d < bd) { bd = d; bi = i; } }); RP.i = bi; } sl.value = RP.i;
  $('rp-info').textContent = `${WLAB()} · #${S.scn} · ${T('lead', 'lead time')} ${S.H * 0.5} min · ${RP.frames.length} frames`;
  $('rpplay').onclick = () => { if (RP.playing) { clearInterval(RP.playing); RP.playing = null; $('rpplay').textContent = '▶'; } else { $('rpplay').textContent = '❚❚'; RP.playing = setInterval(() => { RP.i = (RP.i + 1) % RP.frames.length; $('rpslider').value = RP.i; drawFrame(); }, +$('rpspeed').value); } };
  $('rpspeed').onchange = () => { if (RP.playing) { $('rpplay').click(); $('rpplay').click(); } };
  drawFrame();
}
const WLAB = () => WLNAME(S.wl);
function WLNAME(k) { const zh = { v1: 'v1 战场 · 高烈度 · 5 小时', v4: 'v4 战场 · 按历史校准 · 72 小时' }; return LANG === 'zh' ? zh[k] : S.meta.workloads[k].label; }
let ENT = null;
function drawFrame() {
  const f = RP.frames[RP.i], km = RP.km, W = 760, sc = W / km, cv = $('map'), ctx = cv.getContext('2d');
  if (!ENT) { ENT = document.createElement('canvas'); ENT.width = W; ENT.height = W; }
  const ec = ENT.getContext('2d'), img = ec.createImageData(W, W), px = img.data;
  let alive = 0;
  for (let i = 0; i < f.x.length; i++) {
    const n = Math.min(100, f.s[i]); alive += f.s[i]; const blue = f.side[i] === 0, back = f.role[i] === 1 || f.role[i] === 2;
    const c = blue ? (back ? [120, 155, 235] : [37, 99, 235]) : (back ? [235, 140, 140] : [210, 30, 30]);
    for (let j = 0; j < n; j++) {
      const o = 2 * (i * 100 + j), x = Math.round((f.x[i] + OFF[o]) * sc), y = Math.round(W - (f.y[i] + OFF[o + 1]) * sc);
      if (x < 0 || y < 0 || x >= W - 1 || y >= W - 1) continue;
      for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const p = 4 * ((y + dy) * W + x + dx); px[p] = c[0]; px[p + 1] = c[1]; px[p + 2] = c[2]; px[p + 3] = 235; }
    }
  }
  ec.putImageData(img, 0, 0);
  const b = W / 16, maxG = Math.max(...f.gets, 1);
  ctx.fillStyle = '#f7f8f3'; ctx.fillRect(0, 0, W, W);
  for (let k = 0; k < 256; k++) {
    const x = Math.floor(k / 16), y = k % 16, a = Math.log1p(f.gets[k]) / Math.log1p(maxG);
    if (a > 0.5) { ctx.fillStyle = `rgba(245,158,11,${(0.55 * (a - 0.5) / 0.5).toFixed(3)})`; ctx.fillRect(x * b, W - (y + 1) * b, b, b); }
  }
  ctx.drawImage(ENT, 0, 0);
  const ov = $('overlay').getContext('2d'); ov.clearRect(0, 0, W, W);
  if (f.night) { ov.fillStyle = 'rgba(20,33,61,0.16)'; ov.fillRect(0, 0, W, W); }
  ov.strokeStyle = 'rgba(20,33,61,0.08)'; ov.lineWidth = 1;
  for (let k = 1; k < 16; k++) { ov.beginPath(); ov.moveTo(k * b, 0); ov.lineTo(k * b, W); ov.moveTo(0, k * b); ov.lineTo(W, k * b); ov.stroke(); }
  ov.setLineDash([6, 5]); ov.strokeStyle = '#111'; ov.lineWidth = 1.5; ov.beginPath();
  f.front.forEach((fx, i) => { const yy = W - (i + 0.5) * (km / f.front.length) * sc; i ? ov.lineTo(fx * sc, yy) : ov.moveTo(fx * sc, yy); }); ov.stroke(); ov.setLineDash([]);
  const m = $('rpm').value, col = MCOL[m] === '#d6d3d1' ? '#a8a29e' : MCOL[m];
  ov.lineWidth = 3; ov.strokeStyle = col; ov.font = '600 11px Segoe UI, sans-serif'; ov.fillStyle = col;
  f.chosen.forEach((k, j) => { const x = Math.floor(k / 16), y = k % 16; ov.strokeRect(x * b + 1.5, W - (y + 1) * b + 1.5, b - 3, b - 3); ov.fillText(`→N${String(f.target[j]).padStart(2, '0')}`, x * b + 4, W - y * b - 5); });
  ov.fillStyle = 'rgba(255,255,255,0.85)'; ov.fillRect(6, W - 26, 300, 20); ov.fillStyle = '#5b6577'; ov.font = '11px Segoe UI, sans-serif'; ov.fillText(`${km} km × ${km} km · 16 × 16 buckets of ${km / 16} km`, 12, W - 10);
  $('clock').textContent = `${clockFrame(f)}${f.night ? ' · ' + T('night', 'night') : ''}`;
  const gs = f.gets.reduce((a, v) => a + v, 0), ps = f.puts.reduce((a, v) => a + v, 0);
  const aft = f.after ? Math.max(...f.after) : null, bef = f.before ? Math.max(...f.before) : null;
  $('counters').innerHTML = [[fmt(alive), T('entities', 'entities alive')], [fmt(gs), T('getsw', 'reads this window')], [fmt(ps), T('putsw', 'writes this window')],
    [aft ? `${fmt(aft)} <small style="font-size:12px;color:#5b6577">/ ${fmt(bef)}</small>` : '—', T('busiest', 'busiest node (after / before)')]].map(([v, l]) => `<div class="counter"><b>${v}</b><span>${l}</span></div>`).join('');
  if (f.after) {
    const mx = Math.max(...f.before), Wb = 460, Hb = 150; let g = '';
    f.before.forEach((v, n) => { const x = 8 + n * 28; g += `<rect x="${x}" y="${120 - v / mx * 105}" width="20" height="${v / mx * 105}" fill="#e2e8f0"/><rect x="${x + 5}" y="${120 - f.after[n] / mx * 105}" width="10" height="${f.after[n] / mx * 105}" fill="${col}"/><text x="${x + 10}" y="136" text-anchor="middle" font-size="10" fill="#5b6577">${n}</text>`; });
    const top = Math.max(...f.after); g += `<line x1="4" x2="${Wb - 4}" y1="${120 - top / mx * 105}" y2="${120 - top / mx * 105}" stroke="#dc2626" stroke-dasharray="4 3"/>`;
    $('nodebars').innerHTML = svg(Wb, Hb, g);
  } else $('nodebars').innerHTML = '<p class="note">—</p>';
  const ev = S.summary.events.filter(e => e.window <= f.t && e.type !== 'probe').slice(-9).reverse();
  $('ticker').innerHTML = ev.map((e, i) => `<div class="${i === 0 && f.t - e.window < 60 ? 'now' : ''}"><span style="color:${e.side === 1 ? '#dc2626' : '#2563eb'}">●</span> ${clock(e.window)} · ${T('ev_' + e.type, e.type.replace(/_/g, ' '))}${e.side != null ? ' · ' + (e.side === 0 ? T('blue', 'Blue') : T('red', 'Red')) : ''}</div>`).join('');
}
function clockFrame(f) { return `${clock(f.t)} · ${T('window', 'window')} ${fmt(f.t)}`; }

/* ---------------------------------------------------------------- results page */
function table(head, rows, winCol) {
  return `<table class="rt"><tr>${head.map(h => `<th>${h}</th>`).join('')}</tr>${rows.map(r => `<tr>${r.map((v, i) => `<td class="${i === winCol ? 'win' : ''}">${v}</td>`).join('')}</tr>`).join('')}</table>`;
}
function renderResults() {
  const zh = LANG === 'zh';
  const c1 = table(zh ? ['负载', '不复制', 'Reactive', 'Recent-window', 'LSTM'] : ['Workload', 'No replication', 'Reactive', 'Recent-window', 'LSTM'],
    [[zh ? '持续热点' : 'Persistent hotspot', '803.13 ms', '640.02 ms', '645.36 ms', '648.92 ms'], [zh ? '短暂热点' : 'Transient hotspot', '815.58 ms', '822.67 ms', '818.65 ms', '823.07 ms'], [zh ? '均匀读取' : 'Uniform reads', '472.66 ms', '475.60 ms', '475.38 ms', '476.14 ms']], 4);
  const c2 = table(zh ? ['数据集', '先知', '照抄', 'EWMA', '线性', 'LSTM', '结论'] : ['Dataset', 'Oracle', 'Copy-last', 'EWMA', 'Ridge', 'LSTM', 'Verdict'],
    [['Twitter (6 clusters)', '8.81%', '4.78%', '5.25%', '5.21%', '5.24%', zh ? '与 EWMA 打平' : 'tie with EWMA'], ['Wikipedia (Jan 12–14, 2024)', '4.62%', '4.57%', '4.56%', '4.53%', '—', zh ? '无空间' : 'no headroom'], ['Alibaba (Jan 19–24, 60 min)', '26.92%', '26.44%', '26.44%', '26.46%', '26.46%', zh ? '无效' : 'not effective']], 5);
  const c3 = table(zh ? ['准备时间', '先知', '照抄', 'EWMA', '线性', 'LSTM', 'LSTM 更好的场景'] : ['Lead time', 'Oracle', 'Copy-last', 'EWMA', 'Ridge', 'LSTM', 'LSTM better in'],
    [['0.5 min', '21.76%', '21.56%', '21.55%', '21.48%', '21.59%', '7/10 · 8/10'], ['2.5 min', '21.76%', '20.24%', '20.18%', '20.72%', '21.06%', '10/10 · 10/10'], ['5 min', '21.76%', '17.03%', '16.96%', '18.83%', '19.84%', '10/10 · 10/10'], ['10 min', '21.76%', '10.01%', '9.96%', '13.14%', '15.73%', '10/10 · 10/10']], 5);
  const c4 = table(zh ? ['准备时间', '先知', '照抄', 'EWMA', '线性', 'LSTM', 'LSTM − EWMA', 'LSTM − 线性'] : ['Lead time', 'Oracle', 'Copy-last', 'EWMA', 'Ridge', 'LSTM', 'LSTM − EWMA', 'LSTM − ridge'],
    [['5 min', '32.54%', '32.23%', '32.25%', '32.21%', '32.25%', '+0.01 (6/10)', '+0.04 (9/10)'], ['10 min', '32.54%', '31.97%', '31.98%', '31.94%', '32.00%', '+0.02 (7/10)', '+0.07 (9/10)'], ['30 min', '32.54%', '30.86%', '30.87%', '30.76%', '31.00%', '+0.13 (7/10)', '+0.24 (9/10)'], ['60 min', '32.54%', '29.22%', '29.25%', '29.16%', '29.70%', '+0.45 (8/10)', '+0.54 (9/10)']], 5);
  $('res').innerHTML = `<div class="card">${headroomChart()}</div>
    <div class="card"><h3>${zh ? '云上 eRDMA 原型：4 台阿里云实例、3 个内存节点、真实远程 CRUD（5 个配对块）' : 'Cloud eRDMA prototype: 4 Alibaba Cloud instances, 3 memory nodes, real remote CRUD (5 paired blocks)'}</h3>${c1}<p class="note">${zh ? '持续热点下复制快约 20%；LSTM 与 Recent-window 差异不显著。' : 'Replication is about 20% faster under a persistent hotspot; LSTM and Recent-window do not differ significantly.'}</p></div>
    <div class="card"><h3>${zh ? '三个真实数据集（评估集，N=16）' : 'Three real-world traces (evaluation, N = 16)'}</h3>${c2}</div>
    <div class="card"><h3>${zh ? '战场 v1：高烈度（评估集 10 个场景，N=16，计入写入）' : 'Battlefield v1, high intensity (10 evaluation scenarios, N = 16, write-aware)'}</h3>${c3}</div>
    <div class="card"><h3>${zh ? '战场 v4：按历史校准（评估集 10 个场景，N=16，计入写入）' : 'Battlefield v4, historically calibrated (10 evaluation scenarios, N = 16, write-aware)'}</h3>${c4}
      <p class="note">${zh ? '60 分钟时 LSTM 比照抄总耗时只少 0.68%；低、高强度版本结论相同。5–10 分钟的差异小于 0.03 点，不算有效。' : 'At 60 min the LSTM saves only 0.68% of total time over copy-last; low- and high-intensity variants agree. Differences below 0.03 points at 5–10 min are not counted as effective.'}</p></div>`;
}

init();
