// Coach Lab 3D replay (the 2D tactics board is coach_lab.html; it opens this page with ?moment=&slot=&to=x,y&run=&delay=).
// Coach Lab: drag a player at a real moment, watch the team models play it (precomputed by scripts/coach_lab.py).
// Static files only (data/coach_lab/*.json), so it runs from any free static host. Live mode (any spot, GRF on this PC)
// switches on when scripts/viewer_server.py answers /api/health.
import * as THREE from 'three';

const $ = (id) => document.getElementById(id);
const BASE = 'data/coach_lab/';
const IDX = await (await fetch(BASE + 'index.json', { cache: 'no-cache' })).json();
const last = (n) => String(n).split(' ').slice(-1)[0];
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const pct = (v) => v == null ? '–' : `${(v * 100).toFixed(0)}%`;
const sg = (v, d = 2) => v == null ? '–' : `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;
const COL = { att: 0x6aa8ff, def: 0xff6f61, gold: 0xf5be46 };

// ------------------------------------------------------------------ state
const S = { M: null, slot: null, move: null, drag: null, view: 'move', run: 'typical', ghost: true, pc: false, top: false,
            t: 0, playing: false, live: null, liveOn: false, liveDrag: null };

// ------------------------------------------------------------------ scene
const canvas = $('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0a1222);
const cam = new THREE.PerspectiveCamera(38, 1, 0.5, 700);
scene.add(new THREE.HemisphereLight(0xe4ecff, 0x0b1a10, 1.15));
const sun = new THREE.DirectionalLight(0xffffff, 1.3); sun.position.set(-30, 90, 50); scene.add(sun);
const P = (x, y, h = 0) => new THREE.Vector3(x - 52.5, h, -(y - 34));
function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false); cam.aspect = r.width / Math.max(r.height, 1); cam.updateProjectionMatrix(); setCam();
}
function setCam() {
  if (S.top) { cam.position.copy(P(66, 34, 92)); cam.up.set(0, 0, -1); cam.lookAt(P(66, 34, 0)); }
  else { cam.up.set(0, 1, 0); cam.position.copy(P(64, -34, 58)); cam.lookAt(P(72, 34, 0)); }
}
addEventListener('resize', resize);

for (let i = 0; i < 14; i++) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(105 / 14, 68), new THREE.MeshLambertMaterial({ color: i % 2 ? 0x1f6a3e : 0x1b5f37 }));
  m.rotation.x = -Math.PI / 2; m.position.set(-52.5 + (i + 0.5) * 105 / 14, 0, 0); scene.add(m);
}
const surround = new THREE.Mesh(new THREE.PlaneGeometry(150, 110), new THREE.MeshLambertMaterial({ color: 0x163f28 }));
surround.rotation.x = -Math.PI / 2; surround.position.y = -0.02; scene.add(surround);
const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.6 });
const seg = (pts) => scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts.map(([x, y]) => P(x, y, 0.04))), lineMat));
seg([[0, 0], [105, 0], [105, 68], [0, 68], [0, 0]]); seg([[52.5, 0], [52.5, 68]]);
seg([[0, 13.84], [16.5, 13.84], [16.5, 54.16], [0, 54.16]]); seg([[105, 13.84], [88.5, 13.84], [88.5, 54.16], [105, 54.16]]);
seg([[0, 24.84], [5.5, 24.84], [5.5, 43.16], [0, 43.16]]); seg([[105, 24.84], [99.5, 24.84], [99.5, 43.16], [105, 43.16]]);
seg(Array.from({ length: 49 }, (_, i) => [52.5 + 9.15 * Math.cos(i / 48 * 2 * Math.PI), 34 + 9.15 * Math.sin(i / 48 * 2 * Math.PI)]));
const goalBox = new THREE.Mesh(new THREE.BoxGeometry(1.2, 2.44, 7.32), new THREE.MeshStandardMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 }));
goalBox.position.copy(P(105.6, 34, 1.22)); scene.add(goalBox);

function label(text, color = '#f5be46', size = 40) {
  const c = document.createElement('canvas'); const g = c.getContext('2d');
  g.font = `700 ${size}px Segoe UI, Arial`; const w = Math.ceil(g.measureText(text).width) + 24;
  c.width = w; c.height = size + 18; g.font = `700 ${size}px Segoe UI, Arial`;
  g.fillStyle = 'rgba(10,18,34,.82)'; g.beginPath(); g.roundRect(0, 0, w, c.height, 10); g.fill();
  g.fillStyle = color; g.textBaseline = 'middle'; g.fillText(text, 12, c.height / 2 + 2);
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  sp.scale.set(w / c.height * 2.4, 2.4, 1); sp.renderOrder = 10; return sp;
}

// a team of 22 + ball; ghost = see-through copy for "no change"
function makeSet(opacity) {
  const g = new THREE.Group(); scene.add(g);
  const players = [];
  for (let k = 0; k < 22; k++) {
    const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.5, transparent: opacity < 1, opacity, depthWrite: opacity >= 1 });
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 0.85, 1.9, 20), mat); body.position.y = 0.95;
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.55, 16, 12), mat); head.position.y = 2.3;
    const pg = new THREE.Group(); pg.add(body, head);
    const ring = new THREE.Mesh(new THREE.RingGeometry(1.5, 2.1, 40), new THREE.MeshBasicMaterial({ color: COL.gold, side: THREE.DoubleSide, transparent: true, opacity: opacity < 1 ? 0.35 : 0.95 }));
    ring.rotation.x = -Math.PI / 2; ring.position.y = 0.06; ring.visible = false; pg.add(ring);
    g.add(pg); players.push({ pg, mat, ring });
  }
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.55, 18, 14), new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0x666666, transparent: opacity < 1, opacity }));
  g.add(ball);
  return { g, players, ball };
}
const main = makeSet(1), ghost = makeSet(0.28);
let nameLab = null;

// trail of the selected player + coach arrow + move map
const trail = new THREE.InstancedMesh(new THREE.CircleGeometry(0.4, 12), new THREE.MeshBasicMaterial({ color: COL.gold, transparent: true, opacity: 0.9, depthWrite: false }), 200);
scene.add(trail);
const arrow = new THREE.Group(); scene.add(arrow);
const arrowLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({ color: COL.gold, dashSize: 1.2, gapSize: 0.8 }));
const arrowHead = new THREE.Mesh(new THREE.ConeGeometry(1.1, 2.6, 16), new THREE.MeshBasicMaterial({ color: COL.gold }));
const spot = new THREE.Mesh(new THREE.RingGeometry(2.1, 2.6, 48), new THREE.MeshBasicMaterial({ color: COL.gold, side: THREE.DoubleSide }));
spot.rotation.x = -Math.PI / 2;
const freeDot = new THREE.Mesh(new THREE.CircleGeometry(0.9, 24), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.6 }));
freeDot.rotation.x = -Math.PI / 2;
arrow.add(arrowLine, arrowHead, spot, freeDot); arrow.visible = false;
const mapG = new THREE.Group(); scene.add(mapG);

// space control texture (phase 3)
const PCW = 53, PCH = 34;
const pcCanvas = document.createElement('canvas'); pcCanvas.width = PCW; pcCanvas.height = PCH;
const pcTex = new THREE.CanvasTexture(pcCanvas); pcTex.magFilter = THREE.LinearFilter; pcTex.colorSpace = THREE.SRGBColorSpace;
const pcMesh = new THREE.Mesh(new THREE.PlaneGeometry(105, 68), new THREE.MeshBasicMaterial({ map: pcTex, transparent: true, opacity: 0.55, depthWrite: false }));
pcMesh.rotation.x = -Math.PI / 2; pcMesh.position.y = 0.03; pcMesh.visible = false; scene.add(pcMesh);

// ------------------------------------------------------------------ tracks
const fps = () => S.M.fps;
const dur = () => S.M.seconds;
function at(tr, k, t) {
  const arr = k < 0 ? tr.b : tr.p[k];
  const f = clamp(t * fps(), 0, arr.length - 1), i = Math.floor(f), j = Math.min(i + 1, arr.length - 1), u = f - i;
  const a = arr[i], b = arr[j];
  if (a[0] <= -999 || b[0] <= -999) return null;
  return [(a[0] + (b[0] - a[0]) * u) / 10, (a[1] + (b[1] - a[1]) * u) / 10];
}
function source() {                     // {base, move} of the library, or of the live run when it is on
  if (S.liveOn && S.live) return { base: S.live.base, move: S.live.moves[0] };
  const c = S.move?.confirm?.by_delay?.[S.delay];                       // a confirmed move at the timing chosen on the board
  if (c) return { base: S.M.confirm_base, move: { ...c, slot: S.move.slot, to: S.move.to, dir: S.move.dir, dist: S.move.dist } };
  return { base: S.M.base, move: S.move };
}
function seedShown() {
  const { move, base } = source();
  if (!move) return +Object.keys(base.runs)[0];
  return (S.run === 'goal' && move.show.goal != null) ? move.show.goal : move.show.typical;
}
function tracks() {
  const { base, move } = source(), s = String(seedShown());
  const tb = base.runs[s] || Object.values(base.runs)[0];
  const tm = move ? move.runs[s] : null;
  if (S.view === 'real') return { main: S.M.real, ghost: null };
  if (S.view === 'base' || !tm) return { main: tb, ghost: null };
  return { main: tm, ghost: S.ghost ? tb : null };
}
const own = (k) => S.M.own.includes(k);

function poseSet(set, tr, t) {
  set.g.visible = !!tr; if (!tr) return;
  for (let k = 0; k < 22; k++) {
    const p = at(tr, k, t), pl = set.players[k];
    pl.pg.visible = !!p; if (p) pl.pg.position.copy(P(p[0], p[1]));
    pl.mat.color.setHex(k === S.slot ? COL.gold : own(k) ? COL.att : COL.def);
    pl.ring.visible = k === S.slot;
  }
  const b = at(tr, -1, t); set.ball.visible = !!b; if (b) set.ball.position.copy(P(b[0], b[1], 0.55));
}
const dummy = new THREE.Object3D();
function drawTrail(tr, t) {
  let n = 0;
  if (tr && S.slot != null) for (let u = 0; u <= t + 1e-6 && n < 200; u += 0.1) {
    const p = at(tr, S.slot, u); if (!p) continue;
    dummy.position.copy(P(p[0], p[1], 0.1)); dummy.rotation.set(-Math.PI / 2, 0, 0); dummy.updateMatrix(); trail.setMatrixAt(n++, dummy.matrix);
  }
  trail.count = n; trail.instanceMatrix.needsUpdate = true;
}

// ------------------------------------------------------------------ the move: drag, snap, arrow, map
function movesOf(slot) { return S.M.moves.filter((m) => m.slot === slot); }
function snap(slot, xy) {
  const a = S.M.start[slot];
  if (Math.hypot(xy[0] - a[0], xy[1] - a[1]) < 2.5) return null;          // dropped on himself: no change
  let best = null, bd = 1e9;
  for (const m of movesOf(slot)) { const d = Math.hypot(m.to[0] - xy[0], m.to[1] - xy[1]); if (d < bd) { bd = d; best = m; } }
  return best;
}
function setArrow() {
  const to = S.liveOn && S.live ? S.live.moves[0].to : S.move?.to;
  arrow.visible = S.slot != null && (!!to || !!S.drag);
  if (!arrow.visible) return;
  const a = S.M.start[S.slot], b = to || S.drag;
  arrowLine.geometry.setFromPoints([P(a[0], a[1], 0.15), P(b[0], b[1], 0.15)]); arrowLine.computeLineDistances();
  const dir = P(b[0], b[1]).sub(P(a[0], a[1]));
  arrowHead.visible = dir.length() > 1; arrowHead.position.copy(P(b[0], b[1], 0.5));
  if (arrowHead.visible) arrowHead.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  spot.position.copy(P(b[0], b[1], 0.08)); spot.visible = !!to;
  const fd = S.drag || S.liveDrag; freeDot.visible = !!fd; if (fd) freeDot.position.copy(P(fd[0], fd[1], 0.09));
}
function moveColor(m) {                  // green: goal chance up, red: down, by the paired difference (clear or not)
  const d = m.goal.diff ?? 0, th = m.max_threat.diff ?? 0;
  if (m.goal.verdict === 'up' || d > 0.05) return 0x46c878;
  if (m.goal.verdict === 'down' || d < -0.05) return 0xff6f61;
  return th > 0.03 ? 0x9bd8a8 : th < -0.03 ? 0xe8a59e : 0x8a96aa;
}
function drawMap() {
  mapG.clear();
  if (S.slot == null || S.playing && S.t > 0.3) return;
  for (const m of movesOf(S.slot)) {
    const on = m === S.move;
    const d = new THREE.Mesh(new THREE.CircleGeometry(on ? 1.3 : 0.9, 24), new THREE.MeshBasicMaterial({ color: moveColor(m), transparent: true, opacity: on ? 1 : 0.85 }));
    d.rotation.x = -Math.PI / 2; d.position.copy(P(m.to[0], m.to[1], 0.07)); mapG.add(d);
  }
}

// ------------------------------------------------------------------ space control (Spearman 2018 style, in the browser)
// Each player reaches a spot after 0.7 s reaction + distance / 5 m/s from where his velocity takes him; control builds up
// from the moment the ball could get there (15 m/s), the faster players getting more of it.
function spaceControl(pos, vel, ball) {
  const out = new Float32Array(PCW * PCH), K = Math.PI / Math.sqrt(3) / 0.45, LAM = 4.3, DT = 0.08;
  const att = S.M.own;
  const rp = pos.map((p, k) => [p[0] + vel[k][0] * 0.7, p[1] + vel[k][1] * 0.7]);
  const tt = new Float32Array(22);
  for (let j = 0; j < PCH; j++) for (let i = 0; i < PCW; i++) {
    const x = (i + 0.5) * 105 / PCW, y = (j + 0.5) * 68 / PCH;
    let tmin = 1e9;
    for (let k = 0; k < 22; k++) { tt[k] = 0.7 + Math.hypot(x - rp[k][0], y - rp[k][1]) / 5; if (tt[k] < tmin) tmin = tt[k]; }
    let T = Math.max(Math.hypot(x - ball[0], y - ball[1]) / 15, tmin - 1.5), pa = 0, pd = 0;
    for (let s = 0; s < 80 && pa + pd < 0.99; s++, T += DT) {
      const free = 1 - pa - pd; let da = 0, dd = 0;
      for (let k = 0; k < 22; k++) {
        if (tt[k] > T + 3) continue;
        const f = 1 / (1 + Math.exp(-K * (T - tt[k]))) * LAM * DT * free;
        if (att.includes(k)) da += f; else dd += f;
      }
      pa += da; pd += dd;
    }
    out[j * PCW + i] = pa / Math.max(pa + pd, 1e-6);
  }
  return out;
}
function zones(pc, pos) {
  const opp = [...Array(22).keys()].filter((k) => !S.M.own.includes(k));
  const line = Math.max(...opp.map((k) => pos[k][0]).sort((a, b) => b - a).slice(1, 2));   // deepest outfield defender
  let bx = 0, bn = 0, hx = 0, hn = 0;
  for (let j = 0; j < PCH; j++) for (let i = 0; i < PCW; i++) {
    const x = (i + 0.5) * 105 / PCW, y = (j + 0.5) * 68 / PCH, v = pc[j * PCW + i];
    if (x > 88.5 && y > 13.84 && y < 54.16) { bx += v; bn++; }
    if (x > line && x < 105) { hx += v; hn++; }
  }
  return { box: bx / Math.max(bn, 1), behind: hx / Math.max(hn, 1) };
}
let pcBefore = null;
function updateSpace(xy) {
  const M = S.M, pos = M.start.map((p) => p.slice()), vel = M.vel.map((v) => v.slice());
  if (!pcBefore) pcBefore = zones(spaceControl(pos, vel, M.ball), pos);
  let after = null, pc = null;
  if (S.slot != null && xy) { pos[S.slot] = xy; vel[S.slot] = [0, 0]; }
  pc = spaceControl(pos, vel, M.ball); after = zones(pc, pos);
  if (S.pc) {
    const g = pcCanvas.getContext('2d'), img = g.createImageData(PCW, PCH);
    for (let j = 0; j < PCH; j++) for (let i = 0; i < PCW; i++) {
      const v = pc[j * PCW + i], o = ((PCH - 1 - j) * PCW + i) * 4;
      img.data[o] = 255 * (1 - v) * 0.95 + 40 * v; img.data[o + 1] = 110 * (1 - v) + 140 * v; img.data[o + 2] = 90 * (1 - v) + 255 * v;
      img.data[o + 3] = 255 * Math.min(1, Math.abs(v - 0.5) * 2.2);
    }
    g.putImageData(img, 0, 0); pcTex.needsUpdate = true;
  }
  const who = S.slot != null ? last(M.names[S.slot]) : '';
  const bar = (lab, v, col) => `<span>${lab}</span><div class="b" style="width:${(v * 100).toFixed(0)}%;background:${col}"></div><span>${pct(v)}</span>`;
  $('space').innerHTML = `<h4>Fast check · space control (in your browser)</h4>
    <div class="bars">${bar('Box, now', pcBefore.box, '#8a96aa')}${bar(xy ? `Box, ${who} there` : 'Box', after.box, '#6aa8ff')}
    ${bar('Behind line, now', pcBefore.behind, '#8a96aa')}${bar(xy ? 'Behind line, moved' : 'Behind line', after.behind, '#6aa8ff')}</div>
    <div class="note">Share of the space ${M.att_team.split(' ').slice(-1)[0]} would win first (time to reach each spot, Spearman-style pitch control), if ${who || 'the player'} stood on the spot now. Instant, for any drag; the GRF result above is the real test.</div>`;
}

// ------------------------------------------------------------------ panels
function fmtRow(lab, r, p = 2, isPct = false) {
  if (!r || r.move == null) return '';
  const f = (v) => isPct ? pct(v) : v.toFixed(p);
  const cls = r.verdict === 'up' ? 'up' : r.verdict === 'down' ? 'down' : '';
  return `<div class="row"><span>${lab}</span><span>${f(r.no_change ?? 0)} → <b class="${cls}">${f(r.move)}</b> <span class="mut">(${sg(isPct ? r.diff * 100 : r.diff, isPct ? 0 : p)}${isPct ? ' pts' : ''} ± ${isPct ? (r.ci95 * 100).toFixed(0) : r.ci95.toFixed(p)})</span></span></div>`;
}
function showResult() {
  const { move, base } = source();
  if (!move) {
    const b = S.M.base.stats;
    $('result').innerHTML = `<h4>No change · ${S.M.seeds} model runs</h4>
      <div class="row"><span>Goal chance</span><span class="big">${pct(b.goal)}</span></div>
      <div class="row"><span>Shots per run</span><span>${(b.shots ?? 0).toFixed(2)}</span></div>
      <div class="row"><span>Max threat</span><span>${(b.max_threat ?? 0).toFixed(2)}</span></div>
      <div class="note">The models play the real moment as it was. Drag a gold player to give an instruction.</div>`;
    return;
  }
  const goals = move.per_seed.filter((r) => r.goal).length, n = move.per_seed.length;
  const g = move.goal, clear = g.verdict === 'up' ? '<b class="up">clearly more goals</b>' : g.verdict === 'down' ? '<b class="down">clearly fewer goals</b>' : 'within noise for goals';
  const th = move.max_threat, thTxt = th.verdict === 'up' ? '<b class="up">more threat</b>' : th.verdict === 'down' ? '<b class="down">less threat</b>' : 'threat within noise';
  $('result').innerHTML = `<h4>${move.seeds} paired runs · no change → your move${S.liveOn ? ' · LIVE' : ''}</h4>
    <div class="row"><span>Goal chance</span><span><span class="mut">${pct(g.no_change)} →</span> <span class="big ${g.verdict === 'up' ? 'up' : g.verdict === 'down' ? 'down' : ''}">${pct(g.move)}</span></span></div>
    ${fmtRow('xG per run', move.xg, 2)}${fmtRow('Shots per run', move.shots, 2)}${fmtRow('Max threat', move.max_threat, 2)}
    <div class="row"><span>${last(S.M.names[move.slot])} gets the ball</span><span>${pct(move.touched.move)}</span></div>
    <div class="note">Verdict: ${clear}, ${thTxt} (± is the 95% interval of the paired difference over ${move.seeds} seeds). ${goals} of ${n} runs with your move scored.
      ${S.run === 'goal' && move.show.goal == null ? 'No run scored, so the typical one is shown.' : `Shown: seed ${seedShown()} (${S.run === 'goal' && move.show.goal != null ? 'a run that scored' : 'the typical run, median threat'}).`}</div>`;
  $('runs').querySelector('[data-r=goal]').disabled = move.show.goal == null;
}
function showMove() {
  const M = S.M, mv = source().move;
  if (S.slot == null) { $('moveTxt').innerHTML = 'Pick a player, then drag him on the pitch.'; return; }
  const who = last(M.names[S.slot]);
  $('moveTxt').innerHTML = !mv ? `<b class="gold">${who}</b>: no instruction yet. Drag him (gold ring) to a new spot.`
    : `<b class="gold">${who}</b>, go <b>${mv.dist} m ${mv.dir === 'free' ? 'to your spot' : mv.dir}</b> to (${mv.to[0].toFixed(0)}, ${mv.to[1].toFixed(0)}). We play you there.
       <div class="note">${mv.dir === 'free' ? 'Exact spot, played live.' : 'Your drag snapped to the nearest computed move (white dot: where you dropped him). Dots: every computed move, green = more goals, red = fewer.'}</div>`;
}
function hint() {
  const M = S.M, t = S.t;
  const txt = S.view === 'real' ? `Real match, ${M.clock}: what really happened.` : S.view === 'base' ? 'Model, no change: the team models play the real moment.'
    : source().move ? `What-if: ${last(M.names[S.slot])} makes your run; the team models play everything else.${S.ghost ? ' Ghosts: the same seed without your move.' : ''}`
    : 'Drag a gold-ringed player to give the instruction.';
  $('hint').textContent = txt;
  const tr = tracks().main, gs = goalTime();
  $('goal').style.opacity = gs != null && t >= gs - 0.2 ? 1 : 0;
  $('clock').textContent = `${t.toFixed(1)} s · ${clockAt(t)}`;
}
function goalTime() {
  const { move, base } = source(), s = seedShown();
  if (S.view === 'real') return null;
  const rows = S.view === 'move' && move ? move.per_seed : base.per_seed;
  const r = rows.find((x) => x.seed === s);
  if (!r || !r.goal) return null;
  return r.goal_s ?? dur() - 0.5;
}
const CLK0 = () => { const c = S.M.clock.split(':'); return +c[0] * 60 + +c[1]; };
function clockAt(t) { const s = CLK0() + t; return `${Math.floor(s / 60)}:${(s % 60).toFixed(0).padStart(2, '0')}`; }

// ------------------------------------------------------------------ draw
function draw() {
  const { main: tm, ghost: tg } = tracks();
  poseSet(main, tm, S.t); poseSet(ghost, tg, S.t);
  if (nameLab && S.slot != null) { const p = at(tm, S.slot, S.t); if (p) nameLab.position.copy(P(p[0], p[1], 4.4)); }
  drawTrail(S.view === 'real' ? S.M.real : tm, S.t);
  setArrow(); drawMap(); pcMesh.visible = S.pc && S.t < 0.05;
  hint();
  renderer.render(scene, cam);
}

// ------------------------------------------------------------------ input
const ray = new THREE.Raycaster(), ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), hit = new THREE.Vector3();
function pitchXY(ev) {
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2((ev.clientX - r.left) / r.width * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1), cam);
  if (!ray.ray.intersectPlane(ground, hit)) return null;
  return [clamp(hit.x + 52.5, 1, 104), clamp(34 - hit.z, 1, 67)];
}
let dragging = false;
canvas.addEventListener('pointerdown', (ev) => {
  const xy = pitchXY(ev); if (!xy) return;
  const near = S.M.keys.map((k) => [k, Math.hypot(S.M.start[k][0] - xy[0], S.M.start[k][1] - xy[1])]).sort((a, b) => a[1] - b[1])[0];
  if (near[1] > 4 && !(S.slot != null && S.move)) return;
  if (near[1] <= 4 && near[0] !== S.slot) selectPlayer(near[0]);
  dragging = true; canvas.setPointerCapture(ev.pointerId); canvas.style.cursor = 'grabbing';
  stop(); S.t = 0; S.liveOn = false; S.view = 'move'; syncButtons();
  S.drag = xy; S.move = snap(S.slot, xy); updateSpace(xy); showMove(); draw();
});
canvas.addEventListener('pointermove', (ev) => {
  if (!dragging) return; const xy = pitchXY(ev); if (!xy) return;
  S.drag = xy; S.move = snap(S.slot, xy); updateSpace(xy); showMove(); draw();
});
canvas.addEventListener('pointerup', () => {
  if (!dragging) return; dragging = false; canvas.style.cursor = 'grab';
  S.liveDrag = S.drag; S.drag = null;
  $('liveBtn').disabled = !S.liveDrag;
  showMove(); showResult(); draw();
  if (S.move) play();
});

function stop() { S.playing = false; $('play').textContent = '▶ Play'; }
function play() { if (S.t >= dur() - 0.05) S.t = 0; S.playing = true; $('play').textContent = '❚❚ Pause'; }
$('play').onclick = () => (S.playing ? stop() : play());
$('t').oninput = (e) => { stop(); S.t = +e.target.value; draw(); };
let lastT = performance.now();
function loop(now) {
  const dt = (now - lastT) / 1000; lastT = now;
  if (S.playing && S.M) { S.t = Math.min(dur(), S.t + dt); $('t').value = S.t; if (S.t >= dur()) stop(); draw(); }
  requestAnimationFrame(loop);
}

function syncButtons() {
  for (const b of $('views').children) b.classList.toggle('on', b.dataset.v === S.view);
  for (const b of $('runs').children) b.classList.toggle('on', b.dataset.r === S.run);
  $('ghost').classList.toggle('on', S.ghost); $('pc').classList.toggle('on', S.pc); $('cam').classList.toggle('on', S.top);
}
$('views').onclick = (e) => { const v = e.target.dataset.v; if (!v) return; S.view = v; syncButtons(); draw(); };
$('runs').onclick = (e) => { const r = e.target.dataset.r; if (!r || e.target.disabled) return; S.run = r; syncButtons(); showResult(); S.t = 0; play(); };
$('ghost').onclick = () => { S.ghost = !S.ghost; syncButtons(); draw(); };
$('pc').onclick = () => { S.pc = !S.pc; syncButtons(); updateSpace(S.move?.to || null); stop(); S.t = 0; draw(); };
$('cam').onclick = () => { S.top = !S.top; setCam(); syncButtons(); draw(); };

function selectPlayer(k) {
  S.slot = k; S.move = null; S.liveOn = false; S.liveDrag = null;
  if (nameLab) scene.remove(nameLab);
  nameLab = label(last(S.M.names[k])); scene.add(nameLab);
  for (const b of $('players').children) b.classList.toggle('on', +b.dataset.k === k);
  $('liveBtn').disabled = true;
  showMove(); showResult(); updateSpace(null); draw();
}

async function loadMoment(id) {
  stop();
  const it = IDX.moments.find((m) => m.id === id);
  S.M = await (await fetch(BASE + it.file, { cache: 'no-cache' })).json();
  S.move = null; S.live = null; S.liveOn = false; S.t = 0; pcBefore = null; S.view = 'move';
  $('t').max = dur();
  const M = S.M;
  $('players').innerHTML = M.keys.map((k) => `<button data-k="${k}">${last(M.names[k])} <span class="mut">#${M.shirts[k]} ${M.roles[k]}</span></button>`).join('');
  $('players').onclick = (e) => { const b = e.target.closest('button'); if (b) selectPlayer(+b.dataset.k); };
  $('legend').innerHTML = `<i style="background:#6aa8ff"></i>${M.att_team} (ball) <i style="background:#ff6f61"></i>${M.def_team} <i style="background:#f5be46"></i>your player`;
  $('about').innerHTML = `${M.home} v ${M.away}, ${M.clock}. ${last(M.names[M.carrier])} has the ball, ${M.carrier_free_m} m free. ${M.moves.length} computed moves × ${M.seeds} seeds (${M.dists.join(' and ')} m, 8 directions), made ${M.made}. Tracking: DFL open data (Bassek et al. 2025, CC BY 4.0).`;
  syncButtons(); selectPlayer(M.keys[0]);
}
$('moment').innerHTML = IDX.moments.map((m) => `<option value="${m.id}">${m.label}</option>`).join('');
$('moment').onchange = (e) => loadMoment(e.target.value);

// ------------------------------------------------------------------ live mode (phase 4): only when viewer_server.py is reachable
async function checkLive() {
  try {
    const r = await fetch('/api/health', { cache: 'no-store' });
    if (r.ok && (await r.json()).live) $('live').style.display = '';
  } catch { /* static host: no live mode */ }
}
$('liveBtn').onclick = async () => {
  if (!S.liveDrag || S.slot == null) return;
  $('liveBtn').disabled = true; $('liveTxt').textContent = 'Starting GRF…';
  const body = { moment: S.M.id, slot: S.slot, to: S.liveDrag.map((v) => +v.toFixed(1)), seeds: 6 };
  try {
    const r = await (await fetch('/api/lab', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json();
    if (!r.id) throw new Error(r.error || 'refused');
    for (;;) {
      await new Promise((ok) => setTimeout(ok, 2000));
      const s = await (await fetch(`/api/lab/${r.id}`, { cache: 'no-store' })).json();
      $('liveTxt').textContent = s.line || s.state;
      if (s.state === 'failed') throw new Error(s.line);
      if (s.state === 'done') { S.live = await (await fetch(BASE + s.file, { cache: 'no-store' })).json(); break; }
    }
    S.liveOn = true; S.run = 'typical'; S.view = 'move'; syncButtons(); showMove(); showResult(); S.t = 0; play();
    $('liveTxt').textContent = `Done: your exact spot, ${S.live.seeds} paired runs.`;
  } catch (e) { $('liveTxt').textContent = `Live run failed: ${e.message}`; }
  $('liveBtn').disabled = false;
};

resize();
const Q = new URLSearchParams(location.search);
const m0 = IDX.moments.find((m) => m.id === Q.get('moment')) || IDX.moments[0];
if (m0) {
  $('moment').value = m0.id;
  await loadMoment(m0.id);
  if (Q.has('slot') && S.M.keys.includes(+Q.get('slot'))) selectPlayer(+Q.get('slot'));
  if (Q.has('to') && S.slot != null) {
    const xy = Q.get('to').split(',').map(Number);
    S.move = snap(S.slot, xy); S.delay = Q.get('delay'); S.run = Q.get('run') === 'goal' ? 'goal' : 'typical';
    syncButtons(); updateSpace(S.move?.to || null); showMove(); showResult(); draw(); if (S.move) play();
  }
}
checkLive();
requestAnimationFrame(loop);
window.__lab = S;
