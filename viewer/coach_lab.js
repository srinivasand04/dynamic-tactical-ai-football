// Coach Lab, 2D tactics board. Data: data/coach_lab/*.json from scripts/coach_lab.py (library -> refine -> confirm -> extras).
// Top: the board at the real moment (drag a gold-ringed player; the map shows where moves help). Bottom: three pitches in sync -
// real match, model with no change, model with your move. Static files only; live mode switches on when viewer_server.py answers.
const $ = (id) => document.getElementById(id);
const BASE = 'data/coach_lab/';
const NS = 'http://www.w3.org/2000/svg';
const IDX = await (await fetch(BASE + 'index.json', { cache: 'no-cache' })).json();
const last = (n) => String(n).split(' ').slice(-1)[0];
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const pct = (v) => v == null ? '–' : `${Math.round(v * 100)}%`;
const fx = (v, d = 2) => v == null ? '–' : v.toFixed(d);
const sg = (v, d = 2) => v == null ? '–' : `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;
const MET = { max_threat: ['Threat', 2, false], xg: ['xG', 2, false], goal: ['Goal chance', 0, true], shots: ['Shots', 2, false], touched: ['Gets the ball', 0, true] };
const X0 = 26, VB = `${X0} -1 ${106 - X0} 70`;          // crop: the attacking two thirds (the team on the ball attacks right)
const VB_SMALL = '46 -1 60 70';                           // the three result pitches: the attacking half, bigger

const S = { M: null, slot: null, move: null, drop: null, metric: 'max_threat', map: 'effect', delay: '0', run: 'typical',
            t: 0, playing: false, speed: 1, live: null, liveOn: false };

// ------------------------------------------------------------------ svg helpers
const el = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const Y = (y) => 68 - y;                                  // pitch y (to the attacker's left) -> screen up
function drawPitch(svg, vb = VB) {
  svg.setAttribute('viewBox', vb); svg.setAttribute('preserveAspectRatio', 'xMidYMid meet'); svg.innerHTML = '';
  for (let i = 0; i < 14; i++) el('rect', { x: i * 7.5, y: 0, width: 7.5, height: 68, fill: i % 2 ? '#1a5132' : '#17482d' }, svg);
  const g = el('g', { fill: 'none', stroke: 'rgba(255,255,255,.55)', 'stroke-width': 0.25 }, svg);
  el('rect', { x: 0, y: 0, width: 105, height: 68 }, g); el('line', { x1: 52.5, y1: 0, x2: 52.5, y2: 68 }, g);
  el('circle', { cx: 52.5, cy: 34, r: 9.15 }, g);
  el('rect', { x: 88.5, y: Y(54.16), width: 16.5, height: 40.32 }, g); el('rect', { x: 99.5, y: Y(43.16), width: 5.5, height: 18.32 }, g);
  el('path', { d: `M 88.5 ${Y(41.3)} A 9.15 9.15 0 0 0 88.5 ${Y(26.7)}` }, g);
  el('rect', { x: 105, y: Y(37.66), width: 1, height: 7.32, fill: 'rgba(255,255,255,.5)' }, g);
  el('circle', { cx: 94, cy: 34, r: 0.3, fill: 'rgba(255,255,255,.6)' }, g);
  return svg;
}
function makeTeam(svg, small) {
  const layer = el('g', {}, svg);
  const trail = el('polyline', { fill: 'none', stroke: '#f5be46', 'stroke-width': small ? 0.6 : 0.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', opacity: 0.9 }, layer);
  const btrail = el('polyline', { fill: 'none', stroke: '#fff', 'stroke-width': 0.3, opacity: 0.5 }, layer);
  const P = [];
  for (let k = 0; k < 22; k++) {
    const g = el('g', {}, layer);
    const c = el('circle', { r: small ? 1.25 : 1.35, stroke: '#0a1222', 'stroke-width': 0.25 }, g);
    const t = el('text', { 'text-anchor': 'middle', 'dominant-baseline': 'central', 'font-size': small ? 1.2 : 1.3, 'font-weight': 700, fill: '#0a1222', 'pointer-events': 'none' }, g);
    P.push({ g, c, t });
  }
  const ball = el('circle', { r: 0.7, fill: '#fff', stroke: '#000', 'stroke-width': 0.2 }, layer);
  return { layer, trail, btrail, P, ball };
}

// ------------------------------------------------------------------ tracks
const fps = () => S.M.fps, dur = () => S.M.seconds;
function at(tr, k, t) {
  const arr = k < 0 ? tr.b : tr.p[k];
  const f = clamp(t * fps(), 0, arr.length - 1), i = Math.floor(f), j = Math.min(i + 1, arr.length - 1), u = f - i;
  const a = arr[i], b = arr[j];
  if (a[0] <= -999 || b[0] <= -999) return null;
  return [(a[0] + (b[0] - a[0]) * u) / 10, (a[1] + (b[1] - a[1]) * u) / 10];
}
const own = (k) => S.M.own.includes(k);
function poseTeam(T, tr, t, slot) {
  T.layer.style.display = tr ? '' : 'none'; if (!tr) return;
  for (let k = 0; k < 22; k++) {
    const p = tr === 'start' ? S.M.start[k] : at(tr, k, t), q = T.P[k];
    q.g.style.display = p ? '' : 'none'; if (!p) continue;
    q.g.setAttribute('transform', `translate(${p[0]},${Y(p[1])})`);
    q.c.setAttribute('fill', k === slot ? '#f5be46' : own(k) ? '#6aa8ff' : '#ff6f61');
    q.t.textContent = S.M.shirts[k];
  }
  const b = tr === 'start' ? S.M.ball : at(tr, -1, t);
  T.ball.style.display = b ? '' : 'none'; if (b) { T.ball.setAttribute('cx', b[0]); T.ball.setAttribute('cy', Y(b[1])); }
  const pts = [], bp = [];
  if (tr !== 'start' && slot != null) for (let u = 0; u <= t + 1e-6; u += 0.1) { const p = at(tr, slot, u); if (p) pts.push(`${p[0].toFixed(2)},${Y(p[1]).toFixed(2)}`); }
  if (tr !== 'start') for (let u = Math.max(0, t - 1.5); u <= t + 1e-6; u += 0.1) { const p = at(tr, -1, u); if (p) bp.push(`${p[0].toFixed(2)},${Y(p[1]).toFixed(2)}`); }
  T.trail.setAttribute('points', pts.join(' ')); T.btrail.setAttribute('points', bp.join(' '));
}

// ------------------------------------------------------------------ the move and its numbers
const movesOf = (slot) => S.M.moves.filter((m) => m.slot === slot);
function cur() {                                            // {base, sum, kind}: what the panels and the result card show
  if (S.liveOn && S.live) return { base: S.live.base, sum: S.live.moves[0], kind: 'live' };
  const m = S.move;
  if (m && m.confirm && m.confirm.by_delay[S.delay]) return { base: S.M.confirm_base, sum: m.confirm.by_delay[S.delay], kind: 'confirm' };
  return { base: S.M.base, sum: m, kind: 'library' };
}
function seedShown() {
  const { base, sum } = cur();
  if (!sum || !sum.show) return +Object.keys(base.runs)[0];
  return S.run === 'goal' && sum.show.goal != null ? sum.show.goal : sum.show.typical;
}
function snap(slot, xy) {
  const a = S.M.start[slot];
  if (Math.hypot(xy[0] - a[0], xy[1] - a[1]) < 2.5) return null;
  let best = null, bd = 1e9;
  for (const m of movesOf(slot)) { const d = Math.hypot(m.to[0] - xy[0], m.to[1] - xy[1]); if (d < bd) { bd = d; best = m; } }
  return best;
}
const diffOf = (m, k = S.metric) => m[k]?.diff ?? 0;
function scaleOf(slot) {
  const floor = { max_threat: 0.1, xg: 0.04, goal: 0.2 }[S.metric];
  return Math.max(floor, ...movesOf(slot).map((m) => Math.abs(diffOf(m))));
}
function estimate(slot, xy) {                               // the map value at any spot: inverse-distance mix of the computed moves
  const a = S.M.start[slot]; let sw = 1 / (Math.hypot(xy[0] - a[0], xy[1] - a[1]) ** 2 + 1), sv = 0;
  for (const m of movesOf(slot)) { const w = 1 / (Math.hypot(xy[0] - m.to[0], xy[1] - m.to[1]) ** 2 + 1); sw += w; sv += w * diffOf(m); }
  return sv / sw;
}
const verdictBadge = (v) => v === 'up' ? '<span class="badge b-up">clear gain</span>' : v === 'down' ? '<span class="badge b-down">clear loss</span>' : '<span class="badge b-no">within noise</span>';

// ------------------------------------------------------------------ board
const board = $('board');
let B = null;
function buildBoard() {
  drawPitch(board);
  const heat = el('image', { x: 0, y: 0, width: 105, height: 68, preserveAspectRatio: 'none', opacity: 0.85 }, board);
  const dots = el('g', {}, board);
  const arrow = el('g', {}, board);
  el('defs', {}, board).innerHTML = '<marker id="ah" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#f5be46"/></marker>';
  const line = el('line', { stroke: '#f5be46', 'stroke-width': 0.55, 'stroke-dasharray': '1.2 0.7', 'marker-end': 'url(#ah)' }, arrow);
  const spot = el('circle', { r: 2.2, fill: 'none', stroke: '#f5be46', 'stroke-width': 0.4 }, arrow);
  const drop = el('circle', { r: 0.7, fill: '#fff', opacity: 0.8 }, arrow);
  const rings = el('g', {}, board);
  const team = makeTeam(board, false);
  B = { heat, dots, arrow, line, spot, drop, rings, team };
}
function drawBoard() {
  const M = S.M; poseTeam(B.team, 'start', 0, S.slot);
  B.rings.innerHTML = '';
  for (const k of M.keys) el('circle', { cx: M.start[k][0], cy: Y(M.start[k][1]), r: 2.3, fill: 'none', stroke: '#f5be46', 'stroke-width': k === S.slot ? 0.45 : 0.25, 'stroke-dasharray': k === S.slot ? '' : '0.8 0.6', opacity: k === S.slot ? 1 : 0.7 }, B.rings);
  B.dots.innerHTML = '';
  if (S.slot != null && S.map !== 'space') for (const m of movesOf(S.slot)) {
    const d = diffOf(m), v = m[S.metric]?.verdict;
    const col = v === 'up' ? '#46c878' : v === 'down' ? '#ff6f61' : d > 0 ? '#a8dcb6' : d < 0 ? '#efb3ab' : '#9aa6bc';
    const on = m === S.move;
    el('circle', { cx: m.to[0], cy: Y(m.to[1]), r: on ? 1.05 : m.fine ? 0.5 : 0.7, fill: col, stroke: m.confirm ? '#fff' : '#0a1222', 'stroke-width': m.confirm ? 0.35 : 0.15 }, B.dots);
    if (m.confirm) el('text', { x: m.to[0] + 1.1, y: Y(m.to[1]) - 0.9, 'font-size': 1.6, fill: '#fff', 'font-weight': 700 }, B.dots).textContent = '✓';
  }
  const to = S.liveOn && S.live ? S.live.moves[0].to : S.move?.to;
  B.arrow.style.display = S.slot != null && (to || S.drop) ? '' : 'none';
  if (S.slot != null && (to || S.drop)) {
    const a = M.start[S.slot], b = to || S.drop;
    B.line.setAttribute('x1', a[0]); B.line.setAttribute('y1', Y(a[1])); B.line.setAttribute('x2', b[0]); B.line.setAttribute('y2', Y(b[1]));
    B.spot.setAttribute('cx', b[0]); B.spot.setAttribute('cy', Y(b[1])); B.spot.style.display = to ? '' : 'none';
    B.drop.style.display = S.drop ? '' : 'none'; if (S.drop) { B.drop.setAttribute('cx', S.drop[0]); B.drop.setAttribute('cy', Y(S.drop[1])); }
  }
  drawHeat();
  const who = S.slot != null ? last(M.names[S.slot]) : '';
  $('boardTip').innerHTML = S.slot == null ? 'Pick a player.' : S.move || S.liveOn
    ? `<b class="gold">${who}</b>: ${moveWords()}. Press ▶ or drag again.`
    : `Drag <b class="gold">${who}</b> (or click a spot). Dots: computed moves · ✓ confirmed on new seeds.`;
}
const heatCanvas = document.createElement('canvas');
function drawHeat() {
  if (S.map === 'off' || S.slot == null) { B.heat.setAttribute('href', ''); $('mapKey').style.display = 'none'; return; }
  $('mapKey').style.display = '';
  if (S.map === 'space') return drawSpaceMap();
  const W = 105, H = 68; heatCanvas.width = W; heatCanvas.height = H;
  const g = heatCanvas.getContext('2d'), img = g.createImageData(W, H);
  const a = S.M.start[S.slot], R = Math.max(...movesOf(S.slot).map((m) => Math.hypot(m.to[0] - a[0], m.to[1] - a[1]))) + 3, sc = scaleOf(S.slot);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const x = i + 0.5, y = 68 - (j + 0.5), r = Math.hypot(x - a[0], y - a[1]);
    if (r > R) continue;
    const v = clamp(estimate(S.slot, [x, y]) / sc, -1, 1), o = (j * W + i) * 4, edge = clamp((R - r) / 3);
    if (v >= 0) { img.data[o] = 70; img.data[o + 1] = 200; img.data[o + 2] = 120; } else { img.data[o] = 255; img.data[o + 1] = 111; img.data[o + 2] = 97; }
    img.data[o + 3] = 230 * Math.min(1, Math.abs(v) * 1.15) * edge;
  }
  g.putImageData(img, 0, 0); B.heat.setAttribute('href', heatCanvas.toDataURL());
  const [nm, d, isP] = MET[S.metric];
  $('mapKey').innerHTML = `${nm} change if he runs there: <i style="background:#ff6f61"></i>${isP ? `−${Math.round(sc * 100)} pts` : `−${sc.toFixed(2)}`} <i style="background:#46c878"></i>${isP ? `+${Math.round(sc * 100)} pts` : `+${sc.toFixed(2)}`}`;
}

// ------------------------------------------------------------------ space control (Spearman-style pitch control, in the browser)
const PCW = 53, PCH = 34;
function spaceControl(pos, vel, ball) {
  const out = new Float32Array(PCW * PCH), K = Math.PI / Math.sqrt(3) / 0.45, LAM = 4.3, DT = 0.08, att = S.M.own;
  const rp = pos.map((p, k) => [p[0] + vel[k][0] * 0.7, p[1] + vel[k][1] * 0.7]), tt = new Float32Array(22);
  for (let j = 0; j < PCH; j++) for (let i = 0; i < PCW; i++) {
    const x = (i + 0.5) * 105 / PCW, y = (j + 0.5) * 68 / PCH; let tmin = 1e9;
    for (let k = 0; k < 22; k++) { tt[k] = 0.7 + Math.hypot(x - rp[k][0], y - rp[k][1]) / 5; if (tt[k] < tmin) tmin = tt[k]; }
    let T = Math.max(Math.hypot(x - ball[0], y - ball[1]) / 15, tmin - 1.5), pa = 0, pd = 0;
    for (let s = 0; s < 80 && pa + pd < 0.99; s++, T += DT) {
      const free = 1 - pa - pd; let da = 0, dd = 0;
      for (let k = 0; k < 22; k++) { if (tt[k] > T + 3) continue; const f = LAM * DT * free / (1 + Math.exp(-K * (T - tt[k]))); if (att.includes(k)) da += f; else dd += f; }
      pa += da; pd += dd;
    }
    out[j * PCW + i] = pa / Math.max(pa + pd, 1e-6);
  }
  return out;
}
function zones(pc, pos) {
  const opp = [...Array(22).keys()].filter((k) => !S.M.own.includes(k));
  const line = opp.map((k) => pos[k][0]).sort((a, b) => b - a)[1];
  let bx = 0, bn = 0, hx = 0, hn = 0;
  for (let j = 0; j < PCH; j++) for (let i = 0; i < PCW; i++) {
    const x = (i + 0.5) * 105 / PCW, y = (j + 0.5) * 68 / PCH, v = pc[j * PCW + i];
    if (x > 88.5 && y > 13.84 && y < 54.16) { bx += v; bn++; }
    if (x > line) { hx += v; hn++; }
  }
  return { box: bx / Math.max(bn, 1), behind: hx / Math.max(hn, 1) };
}
let pcNow = null, pcLast = null;
function spaceFor(xy) {
  const M = S.M, pos = M.start.map((p) => p.slice()), vel = M.vel.map((v) => v.slice());
  if (!pcNow) pcNow = zones(spaceControl(pos, vel, M.ball), pos);
  if (S.slot != null && xy) { pos[S.slot] = xy; vel[S.slot] = [0, 0]; }
  const pc = spaceControl(pos, vel, M.ball); pcLast = pc;
  const after = zones(pc, pos), who = S.slot != null ? last(M.names[S.slot]) : '';
  const bar = (lab, v, col) => `<span>${lab}</span><div class="b" style="width:${Math.round(v * 100)}%;background:${col}"></div><span>${pct(v)}</span>`;
  $('space').innerHTML = `<h4>Fast check · space control (in your browser)</h4>
    <div class="bars">${bar('Box, now', pcNow.box, '#8a96aa')}${bar(xy ? `Box, ${who} there` : 'Box', after.box, '#6aa8ff')}
    ${bar('Behind line, now', pcNow.behind, '#8a96aa')}${bar(xy ? 'Behind line, moved' : 'Behind line', after.behind, '#6aa8ff')}</div>
    <div class="note">Share of the space ${last(M.att_team)} would reach first (Spearman-style pitch control) if ${who || 'he'} stood on the spot now. Instant for any spot; the model runs above are the real test.</div>`;
}
function drawSpaceMap() {
  if (!pcLast) spaceFor(S.move?.to || null);
  heatCanvas.width = PCW; heatCanvas.height = PCH;
  const g = heatCanvas.getContext('2d'), img = g.createImageData(PCW, PCH);
  for (let j = 0; j < PCH; j++) for (let i = 0; i < PCW; i++) {
    const v = pcLast[j * PCW + i], o = ((PCH - 1 - j) * PCW + i) * 4;
    img.data[o] = 255 * (1 - v) + 70 * v; img.data[o + 1] = 111 * (1 - v) + 160 * v; img.data[o + 2] = 97 * (1 - v) + 255 * v;
    img.data[o + 3] = 200 * Math.min(1, Math.abs(v - 0.5) * 2.2);
  }
  g.putImageData(img, 0, 0); B.heat.setAttribute('href', heatCanvas.toDataURL());
  $('mapKey').innerHTML = `Space: <i style="background:#6aa8ff"></i>${last(S.M.att_team)} <i style="background:#ff6f61"></i>${last(S.M.def_team)}`;
}

// ------------------------------------------------------------------ sidebar cards
function moveWords() {
  const mv = cur().sum; if (!mv) return 'no instruction';
  const dl = cur().kind === 'confirm' && S.delay !== '0' ? `, starting after ${S.delay} s` : '';
  return mv.dir === 'free' ? `${mv.dist} m to your exact spot (live)` : `${fx(mv.dist, 0)} m ${mv.dir}${mv.fine ? ' (fine step)' : ''}${dl}`;
}
function showMove() {
  const M = S.M;
  if (S.slot == null) { $('moveTxt').textContent = 'Pick a player.'; return; }
  const who = last(M.names[S.slot]), mv = S.liveOn && S.live ? S.live.moves[0] : S.move;
  const est = S.drop ? estimate(S.slot, S.drop) : null, [nm, d, isP] = MET[S.metric];
  $('moveTxt').innerHTML = !mv ? `<b class="gold">${who}</b>: no instruction yet. Drag him to a new spot.`
    : `<b class="gold">${who}</b>, go <b>${moveWords()}</b> to (${mv.to[0].toFixed(0)}, ${mv.to[1].toFixed(0)}). We play you there.
       ${est != null && !S.liveOn ? `<div class="note">Map estimate at your exact drop point: <b>${isP ? sg(est * 100, 0) + ' pts' : sg(est, 2)}</b> ${nm.toLowerCase()} (mixed from the nearest computed moves). The runs below are the snapped move.</div>` : ''}`;
  const has = !!(S.move && S.move.confirm && !S.liveOn);
  $('timingBox').style.display = has ? '' : 'none';
  if (has) for (const b of $('timing').children) { b.disabled = !S.move.confirm.by_delay[b.dataset.d]; b.classList.toggle('on', b.dataset.d === S.delay); }
}
function metricRow(k, r) {
  if (!r || r.move == null) return '';
  const [nm, d, isP] = MET[k], f = (v) => isP ? pct(v) : fx(v, d);
  const cls = r.verdict === 'up' ? 'up' : r.verdict === 'down' ? 'down' : '';
  const diff = r.diff == null ? '' : `<span class="mut">(${isP ? sg(r.diff * 100, 0) + ' pts' : sg(r.diff, d)} ± ${isP ? Math.round(r.ci95 * 100) : fx(r.ci95, d)})</span>`;
  return `<div class="row"><span>${nm}</span><span>${r.no_change == null ? '' : f(r.no_change) + ' →'} <b class="${cls}">${f(r.move)}</b> ${diff}</span></div>`;
}
function showResult() {
  const { sum, kind, base } = cur(), M = S.M;
  if (!sum) {
    const b = M.base.stats;
    $('result').innerHTML = `<h4>No change · ${M.seeds} model runs</h4>
      <div class="row"><span>Threat (peak)</span><span>${fx(b.max_threat)}</span></div><div class="row"><span>xG per run</span><span>${fx(b.xg)}</span></div>
      <div class="row"><span>Shots per run</span><span>${fx(b.shots)}</span></div><div class="row"><span>Goal chance</span><span>${pct(b.goal)}</span></div>
      <div class="note">The team models playing the real moment as it was. Drag a gold-ringed player to give an instruction.</div>`;
    return;
  }
  const k = S.metric, h = sum[k], [nm, d, isP] = MET[k];
  const headVal = (v) => isP ? pct(v) : fx(v, d);
  const goals = sum.per_seed.filter((r) => r.goal).length, n = sum.per_seed.length;
  const tag = kind === 'confirm' ? `CONFIRMED · ${sum.seeds} new seeds` : kind === 'live' ? `LIVE · ${sum.seeds} runs` : `SCREEN · ${sum.seeds} seeds`;
  let extra = '';
  if (kind === 'confirm') {
    const sc = S.move[k];
    const rows = Object.entries(S.move.confirm.by_delay).map(([dl, s]) => `<div class="row"><span>${dl === '0' ? 'Run now' : `Run after ${dl} s`}</span><span>${isP ? sg(s[k].diff * 100, 0) + ' pts' : sg(s[k].diff, d)} <span class="mut">± ${isP ? Math.round(s[k].ci95 * 100) : fx(s[k].ci95, d)}</span> ${verdictBadge(s[k].verdict)}</span></div>`).join('');
    extra = `<div class="note" style="margin-top:10px"><b>Timing</b> (${nm.toLowerCase()} change, ${sum.seeds} new seeds each):</div>${rows}
      <div class="note">Screening on the library seeds said ${isP ? sg(sc.diff * 100, 0) + ' pts' : sg(sc.diff, d)} ± ${isP ? Math.round(sc.ci95 * 100) : fx(sc.ci95, d)}. Picked on those seeds, then re-played on new ones, so a lucky pick cannot fake the result.</div>`;
  } else if (kind === 'library') {
    extra = `<div class="note">Screening result: not re-played on new seeds, so treat it as a hint. Moves with ✓ on the board are confirmed.</div>`;
  }
  $('result').innerHTML = `<h4>${tag} · no change → your move</h4>
    <div class="head"><span class="mut">${nm}</span><span class="mut">${headVal(h.no_change)} →</span><span class="big ${h.verdict === 'up' ? 'up' : h.verdict === 'down' ? 'down' : ''}">${headVal(h.move)}</span>${verdictBadge(h.verdict)}</div>
    <div class="note" style="margin:2px 0 6px">Paired difference ${isP ? sg(h.diff * 100, 0) + ' pts' : sg(h.diff, d)} ± ${isP ? Math.round(h.ci95 * 100) : fx(h.ci95, d)} (95% interval).</div>
    ${['max_threat', 'xg', 'shots', 'goal'].filter((x) => x !== k).map((x) => metricRow(x, sum[x])).join('')}
    <div class="row"><span>${last(M.names[sum.slot ?? S.slot])} gets the ball</span><span>${pct(sum.touched?.move)}</span></div>
    <div class="row"><span>Runs that scored</span><span>${goals} of ${n}</span></div>${extra}`;
  const gb = $('runs').querySelector('[data-r=goal]'); gb.disabled = !sum.show || sum.show.goal == null;
  if (gb.disabled && S.run === 'goal') { S.run = 'typical'; syncButtons(); }
}
function showCard() {
  const c = S.M.cards?.[S.slot];
  if (!c) { $('card').innerHTML = '<h4>Player model</h4><div class="mut">No card yet (run scripts/coach_lab.py --stage extras).</div>'; return; }
  let h = `<h4>Player model · ${c.name} · ${c.position}</h4>`;
  if (c.behind90 != null) {
    const mx = Math.max(c.behind90, c.role_median90, 0.1);
    const bar = (lab, v, col) => `<span>${lab}</span><div class="b" style="width:${Math.round(v / mx * 100)}%;background:${col}"></div><span>${v.toFixed(1)}</span>`;
    h += `<div class="bars">${bar(`${last(c.name)}, per 90`, c.behind90, '#f5be46')}${bar(`${c.role}s, median (${c.role_n})`, c.role_median90, '#8a96aa')}</div>
      <div class="note">Runs in behind the last defender (real tracking, ${c.behind_runs} in ${c.minutes} min, ${c.matches} matches): more than ${c.pct}% of ${c.role}s.
      ${c.behind90 >= c.role_median90 ? 'A forward run is a habit of his.' : 'Forward runs are not his habit: the coach asks for something new.'}</div>`;
  }
  if (c.movement) h += `<div class="row" style="margin-top:6px"><span>Movement model, with the ball</span><span>${sg(c.movement.with_ball_fwd_m)} m fwd / 2 s</span></div>
      <div class="row"><span>Without the ball</span><span>${sg(c.movement.without_ball_fwd_m)} m</span></div>
      <div class="row"><span>His own model vs role model</span><span class="mut">${c.movement.verdict || '–'}</span></div>`;
  $('card').innerHTML = h;
}
function showReality() {
  const r = S.M.reality;
  if (!r) { $('reality').innerHTML = '<h4>Reality check</h4><div class="mut">Not computed yet.</div>'; return; }
  const ok = r.real_pct >= 5 && r.real_pct <= 95;
  $('reality').innerHTML = `<h4>Reality check · is the no-change model believable here?</h4>
    <div class="row"><span>Furthest the ball got (12 s), real</span><span><b>${r.real_furthest_x} m</b></span></div>
    <div class="row"><span>Model, no change (${r.runs} runs)</span><span>${r.model_furthest_x[0]}–${r.model_furthest_x[2]} m <span class="mut">median ${r.model_furthest_x[1]}</span></span></div>
    <div class="row"><span>Ball in the box: real / model</span><span>${r.real_box ? 'yes' : 'no'} / ${pct(r.model_box)} of runs</span></div>
    <div class="note">${ok ? `The real attack sits inside the model's range (percentile ${r.real_pct}): the model plays this moment believably.` : `The real attack is outside most model runs (percentile ${r.real_pct}): read this moment's results with care.`}</div>`;
}

// ------------------------------------------------------------------ the three pitches
const PAN = {};
for (const id of ['pReal', 'pBase', 'pMove']) { const svg = $(id).querySelector('svg'); drawPitch(svg, VB_SMALL); PAN[id] = { svg, team: makeTeam(svg, true), goal: $(id).querySelector('.goal'), info: $(id).querySelector('.t span:last-child') }; }
function panelTracks() {
  const { base, sum } = cur(), s = String(seedShown());
  return { real: S.M.real, base: base.runs[s] || Object.values(base.runs)[0], move: sum && sum.runs ? sum.runs[s] : null, seed: +s };
}
function seedRow(rows, s) { return (rows || []).find((r) => r.seed === s); }
function drawPanels() {
  const tr = panelTracks(), { base, sum } = cur(), t = S.t;
  poseTeam(PAN.pReal.team, tr.real, t, S.slot); poseTeam(PAN.pBase.team, tr.base, t, S.slot); poseTeam(PAN.pMove.team, tr.move, t, S.slot);
  const rb = seedRow(base.per_seed, tr.seed), rm = sum ? seedRow(sum.per_seed, tr.seed) : null;
  const gTime = (r) => r && r.goal ? (r.goal_s ?? dur() - 0.5) : null;
  const gb = gTime(rb), gm = gTime(rm);
  PAN.pReal.goal.style.opacity = 0; PAN.pBase.goal.style.opacity = gb != null && t >= gb - 0.2 ? 1 : 0; PAN.pMove.goal.style.opacity = gm != null && t >= gm - 0.2 ? 1 : 0;
  const info = (r, g) => r ? (g != null ? `goal at ${g.toFixed(1)} s` : `no goal · threat ${fx(r.max_threat)}`) : '';
  PAN.pReal.info.textContent = S.M.clock;
  PAN.pBase.info.textContent = `seed ${tr.seed} · ${info(rb, gb)}`;
  PAN.pMove.info.textContent = tr.move ? `seed ${tr.seed} · ${info(rm, gm)}` : 'drag a player';
  $('clock').textContent = `${t.toFixed(1)} s · ${clockAt(t)}`;
}
const clockAt = (t) => { const c = S.M.clock.split(':'), s = +c[0] * 60 + +c[1] + t; return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`; };

// ------------------------------------------------------------------ input
function svgXY(ev) {
  const pt = board.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
  const p = pt.matrixTransform(board.getScreenCTM().inverse());
  return [clamp(p.x, 1, 104), clamp(68 - p.y, 1, 67)];
}
let dragging = false;
board.addEventListener('pointerdown', (ev) => {
  const xy = svgXY(ev), M = S.M;
  const near = M.keys.map((k) => [k, Math.hypot(M.start[k][0] - xy[0], M.start[k][1] - xy[1])]).sort((a, b) => a[1] - b[1])[0];
  if (near[1] <= 3 && near[0] !== S.slot) selectPlayer(near[0]);
  if (S.slot == null) return;
  dragging = true; board.setPointerCapture(ev.pointerId);
  stop(); S.t = 0; S.liveOn = false;
  if (near[1] > 3 || near[0] !== S.slot || S.move) update(xy);
});
board.addEventListener('pointermove', (ev) => { if (dragging) update(svgXY(ev)); });
board.addEventListener('pointerup', () => {
  if (!dragging) return; dragging = false;
  $('liveBtn').disabled = !S.drop;
  showResult(); drawAll();
  if (S.move) { S.t = 0; play(); }
});
function update(xy) {
  const prev = S.move;
  S.drop = xy; S.move = snap(S.slot, xy);
  if (S.move !== prev) { S.delay = S.move?.confirm ? (S.move.confirm.by_delay[S.delay] ? S.delay : '0') : '0'; }
  spaceFor(xy); showMove(); drawBoard(); drawPanels();
}

function stop() { S.playing = false; $('play').textContent = '▶ Play'; }
function play() { if (S.t >= dur() - 0.05) S.t = 0; S.playing = true; $('play').textContent = '❚❚ Pause'; }
$('play').onclick = () => (S.playing ? stop() : play());
$('speed').onclick = () => { S.speed = S.speed === 1 ? 0.5 : 1; $('speed').textContent = S.speed === 1 ? '1×' : '½×'; };
$('t').oninput = (e) => { stop(); S.t = +e.target.value; drawPanels(); };
let lastT = performance.now();
function loop(now) {
  const dt = (now - lastT) / 1000; lastT = now;
  if (S.playing && S.M) { S.t = Math.min(dur(), S.t + dt * S.speed); $('t').value = S.t; if (S.t >= dur()) stop(); drawPanels(); }
  requestAnimationFrame(loop);
}
function syncButtons() {
  for (const b of $('metric').children) b.classList.toggle('on', b.dataset.m === S.metric);
  for (const b of $('mapMode').children) b.classList.toggle('on', b.dataset.p === S.map);
  for (const b of $('runs').querySelectorAll('[data-r]')) b.classList.toggle('on', b.dataset.r === S.run);
}
$('metric').onclick = (e) => { const m = e.target.dataset.m; if (!m) return; S.metric = m; syncButtons(); showMove(); showResult(); drawBoard(); };
$('mapMode').onclick = (e) => { const p = e.target.dataset.p; if (!p) return; S.map = p; syncButtons(); if (p === 'space') spaceFor(S.move?.to || null); drawBoard(); };
$('runs').onclick = (e) => { const r = e.target.dataset.r; if (!r || e.target.disabled) return; S.run = r; syncButtons(); showResult(); S.t = 0; play(); };
$('timing').onclick = (e) => { const d = e.target.dataset.d; if (d == null || e.target.disabled) return; S.delay = d; showMove(); showResult(); drawBoard(); S.t = 0; play(); };
$('open3d').onclick = () => {
  const q = new URLSearchParams({ moment: S.M.id }); if (S.slot != null) q.set('slot', S.slot);
  if (S.move) { q.set('to', S.move.to.join(',')); q.set('run', S.run); if (S.move.confirm) q.set('delay', S.delay); }
  window.open(`coach_lab_3d.html?${q}`, '_blank');
};
function selectPlayer(k) {
  S.slot = k; S.move = null; S.drop = null; S.liveOn = false; S.delay = '0'; pcLast = null;
  for (const b of $('players').children) b.classList.toggle('on', +b.dataset.k === k);
  $('liveBtn').disabled = true;
  spaceFor(null); showMove(); showResult(); showCard(); drawAll();
}
function drawAll() { drawBoard(); drawPanels(); }

async function loadMoment(id) {
  stop();
  const it = IDX.moments.find((m) => m.id === id);
  S.M = await (await fetch(BASE + it.file, { cache: 'no-cache' })).json();
  Object.assign(S, { move: null, drop: null, live: null, liveOn: false, t: 0 }); pcNow = null;
  $('t').max = dur();
  const M = S.M;
  $('players').innerHTML = M.keys.map((k) => `<button data-k="${k}">${last(M.names[k])} <span class="mut">#${M.shirts[k]} ${M.roles[k]}</span></button>`).join('');
  $('players').onclick = (e) => { const b = e.target.closest('button'); if (b) selectPlayer(+b.dataset.k); };
  const conf = M.confirm_base ? `; best ${M.moves.filter((m) => m.confirm).length} confirmed on ${M.confirm_base.seeds} new seeds with run timing` : '';
  $('about').innerHTML = `${M.home} v ${M.away}, ${M.clock}. ${last(M.names[M.carrier])} has the ball, ${M.carrier_free_m} m free. ${M.moves.length} computed moves × ${M.seeds} seeds${conf}. Made ${M.made}.
    Blue: ${M.att_team} (on the ball, attacking right) · red: ${M.def_team}. Tracking: DFL open data (Bassek et al. 2025, CC BY 4.0); simulation: Google Research Football.`;
  showReality(); selectPlayer(M.keys[0]);
}
$('moment').innerHTML = IDX.moments.map((m) => `<option value="${m.id}">${m.label}${m.confirmed ? ' ✓' : ''}</option>`).join('');
$('moment').onchange = (e) => loadMoment(e.target.value);

// ------------------------------------------------------------------ live mode (only when scripts/viewer_server.py answers)
async function checkLive() {
  try { const r = await fetch('/api/health', { cache: 'no-store' }); if (r.ok && (await r.json()).live) $('live').style.display = ''; } catch { /* static host */ }
}
$('liveBtn').onclick = async () => {
  if (!S.drop || S.slot == null) return;
  $('liveBtn').disabled = true; $('liveTxt').textContent = 'Starting GRF…';
  try {
    const r = await (await fetch('/api/lab', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ moment: S.M.id, slot: S.slot, to: S.drop.map((v) => +v.toFixed(1)), seeds: 6 }) })).json();
    if (!r.id) throw new Error(r.error || 'refused');
    for (;;) {
      await new Promise((ok) => setTimeout(ok, 2000));
      const s = await (await fetch(`/api/lab/${r.id}`, { cache: 'no-store' })).json();
      $('liveTxt').textContent = s.line || s.state;
      if (s.state === 'failed') throw new Error(s.line);
      if (s.state === 'done') { S.live = await (await fetch(BASE + s.file, { cache: 'no-store' })).json(); break; }
    }
    S.liveOn = true; S.run = 'typical'; syncButtons(); showMove(); showResult(); drawAll(); S.t = 0; play();
    $('liveTxt').textContent = `Done: your exact spot, ${S.live.seeds} paired runs.`;
  } catch (e) { $('liveTxt').textContent = `Live run failed: ${e.message}`; }
  $('liveBtn').disabled = false;
};

buildBoard();
if (IDX.moments.length) await loadMoment(IDX.moments[0].id);
checkLive();
requestAnimationFrame(loop);
window.__lab = S;
window.__labPick = (xy) => { update(xy); $('liveBtn').disabled = false; showResult(); drawAll(); if (S.move) { S.t = 0; play(); } };   // tests
