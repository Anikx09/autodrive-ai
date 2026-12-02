// ===== AutoDrive AI : 3-lane highway, neural-network lane planner + IDM speed control + traffic signals =====
const $ = id => document.getElementById(id), ctx = $('c').getContext('2d');
const LW = 120, RL = 60, LN = 3, PX = 5, CW = 46, CH = 84, CL = CH / PX, EY = 520, SR = 100, H = 700;
const SB = 20, ST = 1.6, IA = 2, IB = 3, IT = 1.3, IG = 8, AE = 9;      // safety dist, IDM params
const MAXA = 15;                                                         // max car heading (deg) during a lane change
const MV = 70;                                                           // manual max speed in m/s (70 = 252 km/h)
const CAMW = 290, CAMH = 150, HZ = 46, FOC = 150, CAMY = 6;              // dashcam: canvas size, horizon row, focal length, camera height
const SG = { green: 12, yellow: 3, red: 8 }, SGR = 140;                  // signal phase durations (s), detection range (m)
const lc = i => RL + LW * (i + .5), cl = (x, a, b) => Math.max(a, Math.min(b, x)), rnd = (a, b) => a + Math.random() * (b - a);
const lane = e => cl(Math.round((e.x - RL) / LW - .5), 0, LN - 1);
const TH = [
  { n: 'DAY', grass: '#2f7d46', road: '#3b3e45', line: '#e8e8e8', tree: '#1f5a33', tree2: '#2f7d46', dark: 0 },
  { n: 'SUNSET', grass: '#4a6a3a', road: '#3a3340', line: '#ffd9a0', tree: '#2f4a2a', tree2: '#4a6a3a', dark: .3 },
  { n: 'NIGHT', grass: '#0f2a1c', road: '#1b1d26', line: '#aab4c8', tree: '#08170f', tree2: '#12301f', dark: .6 }];
const drops = Array.from({ length: 90 }, () => ({ x: Math.random() * 480, y: Math.random() * 700, v: 14 + Math.random() * 12 }));
const COL = ['#c83c3c', '#e6aa28', '#9650c8', '#3caa78', '#dcdcdc', '#e66e28'], LAB = ['KEEP', 'BRAKE', 'LEFT', 'RIGHT'];

// ---- expert policy (teacher). x = [gap,rel, Lgap,Lrel,Lrear,hasL, Rgap,Rrel,Rrear,hasR, speed]
function expert(x) {
  const cg = x[0] * SR, cr = x[1] * 15, v = x[10] * 40, th = cg < SB + ST * v && cr > -2;
  const sd = (a, b, c, h) => x[h] < .5 ? null : [x[a] * SR, x[b] * 15, x[c] * SR];
  const L = sd(2, 3, 4, 5), R = sd(6, 7, 8, 9);
  if (th) {                                   // obstacle inside safety threshold
    let best = 1, bg = -1;
    [[2, L], [3, R]].forEach(([k, s]) => {
      if (!s) return; const [q, r, rr] = s;
      if (rr >= 22 && q >= 40 && q > cg + 10 && (q >= 80 || r <= cr) && q > bg) { best = k; bg = q; }
    });
    return best;                              // 1 = no free lane -> slow down
  }
  if (!L !== !R) { const k = L ? 2 : 3, [q, r, rr] = L || R; if (q >= 70 && rr >= 28 && r <= 3) return k; }
  return 0;
}
function dataset(n) {
  const X = [], Y = [], gp = () => Math.random() < .35 ? 1 : Math.random();
  for (let i = 0; i < n; i++) {
    const ln = Math.floor(Math.random() * 3), hl = ln > 0 ? 1 : 0, hr = ln < 2 ? 1 : 0;
    const x = [gp(), rnd(-1, 1), hl * gp(), hl * rnd(-1, 1), hl * gp(), hl, hr * gp(), hr * rnd(-1, 1), hr * gp(), hr, rnd(.3, 1)];
    X.push(x); Y.push(expert(x));
  }
  return { X, Y };
}

// ---- neural network: 11 -> 24 (tanh) -> 4 (softmax), trained with SGD
class Net {
  constructor() {
    const r = (n, m) => Array.from({ length: n }, () => Array.from({ length: m }, () => (Math.random() - .5) * 2 / Math.sqrt(n)));
    this.A = r(11, 24); this.a = Array(24).fill(0); this.B = r(24, 4); this.b = Array(4).fill(0);
  }
  f(x) {
    const h = this.a.map((b, j) => Math.tanh(b + x.reduce((s, v, i) => s + v * this.A[i][j], 0)));
    const z = this.b.map((b, k) => b + h.reduce((s, v, j) => s + v * this.B[j][k], 0)), m = Math.max(...z);
    const e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b);
    return { h, p: e.map(v => v / s) };
  }
  train(X, Y, steps, lr) {                    // returns the average training loss (cross-entropy) of this run
    let loss = 0;
    for (let t = 0; t < steps; t++) {
      const i = Math.random() * X.length | 0, x = X[i], { h, p } = this.f(x);
      loss -= Math.log(Math.max(p[Y[i]], 1e-9));
      const d = p.map((v, k) => v - (Y[i] == k ? 1 : 0));
      const dh = h.map((v, j) => (1 - v * v) * d.reduce((s, dk, k) => s + dk * this.B[j][k], 0));
      for (let j = 0; j < 24; j++) {
        for (let k = 0; k < 4; k++) this.B[j][k] -= lr * h[j] * d[k];
        this.a[j] -= lr * dh[j];
        for (let q = 0; q < 11; q++) this.A[q][j] -= lr * x[q] * dh[j];
      }
      for (let k = 0; k < 4; k++) this.b[k] -= lr * d[k];
    }
    return loss / steps;
  }
}

// ---- perception
function scan(e, T, ln) {                     // nearest car ahead + blind-spot threat behind in a lane
  let fg = SR, fr = 0, rg = SR;
  for (const c of T) {
    if (c.l != ln) continue; const d = c.s - e.s;
    if (d >= 0) { const q = Math.max(d - CL, 0); if (q < fg) { fg = q; fr = e.v - c.v; } }
    else rg = Math.min(rg, Math.max(-d - CL - Math.max(0, c.v - e.v) * 2.5, 0));
  }
  return [fg, fr, rg];
}
function feats(e, T) {
  const L = lane(e), n = v => cl(v / SR, 0, 1), r = v => cl(v / 15, -1, 1), [a, b] = scan(e, T, L), f = [n(a), r(b)];
  for (const d of [-1, 1]) {
    const l = L + d;
    if (l >= 0 && l < LN) { const [g1, r1, rr] = scan(e, T, l); f.push(n(g1), r(r1), n(rr), 1); } else f.push(0, 0, 0, 0);
  }
  f.push(cl(e.v / 40, 0, 1)); return f;
}
function safe(e, T, t) {                      // HARD safety rules: blind spot + gaps, can veto the network
  if (t < 0 || t >= LN) return false;
  for (const c of T) {
    if (c.l != t) continue; const d = c.s - e.s;
    if (Math.abs(d) < CL * 1.6 + 8) return false;
    if (d > 0 && d - CL < 20 + Math.max(0, e.v - c.v) * 2) return false;
    if (d < 0 && -d - CL < 12 + Math.max(0, c.v - e.v) * 2.5) return false;
  }
  return true;
}
function ahead(e, T) {                        // forward sensor corridor
  let b = null, bg = 1e9;
  for (const c of T) if (Math.abs(c.x - e.x) < CW + 8 && c.s > e.s) { const q = Math.max(c.s - e.s - CL, 0); if (q < bg) { b = c; bg = q; } }
  return [b, bg];
}

// ---- traffic signals (one signal spans all lanes; red/yellow acts like a stopped virtual car at the stop line)
function newSignal(s, st, t) {
  st = st || ['green', 'yellow', 'red'][Math.random() * 3 | 0];
  return { s, st, t: t ?? rnd(0, SG[st] * .8), pass: 0, lg: 0 };
}
// distance from a car's FRONT (pos) to the stop line if the car has to stop, else Infinity
function stopDist(g, pos, v) {
  const d = g.s - pos;
  if (d < -0.5 || d > SGR) return Infinity;            // already past the line / too far to matter
  if (g.st == 'red') return d;
  if (g.st == 'yellow' && v * v / 12 < d) return d;    // yellow: stop only if it can brake comfortably (<= 6 m/s²)
  return Infinity;
}
function nextSignal(e) {                      // nearest signal the ego must stop for, or null
  let best = null;
  for (const g of S.sig) { const d = stopDist(g, e.s + CL / 2, e.v); if (d < Infinity && (!best || d < best.d)) best = { d, g }; }
  return best;
}
function updateSignals(dt) {
  for (const g of S.sig) {
    g.t += dt;
    if (g.t >= SG[g.st]) {
      g.t = 0; g.st = g.st == 'green' ? 'yellow' : g.st == 'yellow' ? 'red' : 'green';
      const d = g.s - S.e.s;
      if (g.st == 'green' && d > 0 && d < 80 && S.e.v < 3) log('Signal turned green: moving off');
    }
  }
  S.sig = S.sig.filter(g => g.s > S.e.s - 60);
  const last = S.sig[S.sig.length - 1];
  if (!last || last.s < S.e.s + 500) S.sig.push(newSignal((last ? last.s : S.e.s) + rnd(500, 800)));
}

function noisy(f) {                           // simulated sensor error on the side-lane inputs (only when "Sensor noise" is ON)
  if (!sensorNoise) return f;
  return f.map((v, i) => ((i == 2 || i == 4) && f[5]) || ((i == 6 || i == 8) && f[9]) ? cl(v + (Math.random() - .5) * sensorNoise, 0, 1) : v);
}

// ---- ego: state machine + control
function egoStep(dt) {
  const e = S.e, T = S.t; let lat = 0;
  const ns = nextSignal(e), sg = ns ? ns.d + IG - 2 : Infinity;   // +IG-2 so the IDM stops ~2 m before the line
  e.cd = Math.max(0, e.cd - dt); e.p = net.f(noisy(feats(e, T))).p;
  if (ns && !manual && !ns.g.lg) { ns.g.lg = 1; log(`AI: stopping for ${ns.g.st} light`); }
  if (e.dir) {                                // smooth cosine lane change (duration fixed when the manoeuvre starts)
    e.lt += dt; const p = Math.min(e.lt / e.dur, 1), nx = e.x0 + (e.x1 - e.x0) * (1 - Math.cos(Math.PI * p)) / 2;
    lat = dt > 0 ? (nx - e.x) / dt : 0; e.x = nx;           // lateral speed in px/s
    if (p >= 1) { e.x = e.x1; e.dir = 0; e.cd = 2.5; lat = 0; }
  } else {
    const L = lane(e); e.sl = safe(e, T, L - 1); e.sr = safe(e, T, L + 1);
    let t = L;
    if (manual) t = (keys.ArrowLeft || keys.a) ? L - 1 : (keys.ArrowRight || keys.d) ? L + 1 : L;   // YOU steer
    else {                                    // AI: network decision, safety layer can veto
      const d = e.p.indexOf(Math.max(...e.p)), want = (d == 2 || d == 3) && !e.cd && !ns;
      if (!want) e.uw = 0;
      if (want) {                                           // no lane changes while approaching a signal
        t = L + (d == 2 ? -1 : 1);
        if (t < 0 || t >= LN) t = L;                        // no lane there: nothing to do
        else if (!safe(e, T, t)) {                          // the network asked for a lane change that is NOT safe
          if (!e.uw) { e.uw = 1; S.ua++; }                  // count every unsafe request once
          if (safety) { t = L; if (S.time - e.vt > 4) { e.vt = S.time; log('Safety layer vetoed lane change (blind spot)'); } }   // layer ON: blocked
          else { S.ul++; log('Safety layer OFF: unsafe lane change carried out!'); }                                              // layer OFF: allowed
        }
      }
    }
    if (t != L && t >= 0 && t < LN) {
      e.x0 = e.x; e.x1 = lc(t); e.lt = 0; e.dir = t > L ? 1 : -1; S.lc++;
      e.dur = manual ? 2.2 : cl(70 / Math.max(e.v, 8), 2.8, 4.5);   // slower car -> longer, gentler lane change
      log(`${manual ? 'Driver' : 'AI'}: lane change ${t < L ? '◀ left' : 'right ▶'}${manual ? '' : ' (target lane clear)'}`);
    }
  }
  // ---- speed control: Intelligent Driver Model, red light = stopped virtual car at the stop line
  const [c, g0] = ahead(e, T); let gap = g0, lv = c ? c.v : 0, virt = false;
  if (sg < gap) { gap = sg; lv = 0; virt = true; }
  let a = IA * (1 - (e.v / e.cr) ** 4), em = false;
  e.lead = !virt && c && gap < SR ? c : null; e.gap = e.lead ? gap : null;
  if (manual) a = (keys.ArrowUp || keys.w) ? (e.v < MV ? 6 : 0) : (keys.ArrowDown || keys.s) ? -8 : -.4;   // YOU control speed
  else if (e.lead || virt) {
    const dv = e.v - lv, ss = IG + Math.max(0, e.v * IT * (rain ? 1.5 : 1) + e.v * dv / (2 * Math.sqrt(IA * IB)));
    a = IA * (1 - (e.v / e.cr) ** 4 - (ss / Math.max(gap, .5)) ** 2);
    if (!virt && dv > .5 && gap / dv < 1.6 && gap < 30) { a = -AE; em = true; }     // emergency brake
  }
  if (em && !e.pem) log(`Emergency brake! gap ${gap.toFixed(0)} m`); e.pem = em;
  a = cl(a, -AE * (rain ? .75 : 1), manual ? 6 : IA + 1.5); e.v = Math.max(0, e.v + a * dt); e.s += e.v * dt; e.a = a;
  // heading: real screen-space angle from lateral vs forward speed, damped, clamped and low-pass filtered (no more spinning)
  const target = cl(Math.atan2(lat, Math.max(e.v, 3) * PX) * 57.3 * .6, -MAXA, MAXA);
  e.ang += (target - e.ang) * Math.min(1, 6 * dt);
  e.m = e.dir ? (e.dir > 0 ? 'LANE CHANGE ▶' : '◀ LANE CHANGE') : manual ? (a < -.8 ? 'MANUAL BRAKING' : 'MANUAL DRIVING')
      : em ? 'EMERGENCY BRAKE' : virt && e.v < .5 ? 'STOPPED AT SIGNAL' : virt && a < -.5 ? 'SLOWING FOR SIGNAL'
      : a < -.8 ? 'BRAKING' : e.lead && gap < SB + ST * e.v ? 'FOLLOWING' : 'CRUISING';
}

// ---- world: random traffic generator
function spawn(ah, ln, kmh) {
  const e = S.e;
  for (let i = 0; i < 8; i++) {
    const l = ln ?? Math.floor(Math.random() * 3), bh = ah == null && kmh == null && Math.random() < .15;
    const s = bh ? e.s - 75 : e.s + (ah ?? rnd(130, 165)), v = bh ? Math.min(e.v + rnd(3, 9), 38) : (kmh ?? rnd(50, 95)) / 3.6;
    if (S.t.every(c => !(c.l == l && Math.abs(c.s - s) < 55))) {
      S.t.push({ s, l, x: lc(l), v, dv: v, mood: rnd(4, 10), col: COL[Math.random() * 6 | 0], br: false, ahead: !bh }); return;
    }
  }
}
function reset() {
  S = { t: [], tm: 1, dist: 0, ot: 0, co: 0, fl: 0, lcc: 0, ua: 0, ul: 0,
    e: { s: 0, x: lc(1), v: 25, cr: 100 / 3.6, cd: 0, dir: 0, lt: 0, dur: 2.8, x0: 0, x1: 0, p: [1, 0, 0, 0], a: 0, ang: 0, m: 'CRUISING', sl: 0, sr: 0, lead: null, gap: null, vt: -9 },
    time: 0, lc: 0, mg: 1e9, nm: 0, nmf: 0, hist: [], ht: 0, log: [], lv: 0,
    sig: [newSignal(260, 'red', -6)], rl: 0 };               // first light starts RED so you see a stop right away
  log('Simulation started');
  for (let k = 0; k < 5; k++) spawn(40 + k * 22);
}
function step(dt) {
  const e = S.e; S.fl = Math.max(0, S.fl - dt); S.tm -= dt;
  if (S.tm <= 0 && S.t.length < 14) { spawn(); S.tm = rnd(2.5, 5.5) / ((bench ? 3 : +$('dn').value) / 2); }   // density slider (the safety test always uses heavy traffic)
  updateSignals(dt);
  egoStep(dt); S.dist += e.v * dt; S.time += dt; metrics(dt);
  for (const g of S.sig) if (!g.pass && e.s + CL / 2 > g.s) {            // ego crossed a stop line
    g.pass = 1; if (g.st == 'red') { S.rl++; log('Red light violation!'); }
  }
  for (const c of S.t) {                      // dummy cars: keep distance, drift in speed, obey signals
    let lg = 1e9, lv = 0;
    for (const o of [...S.t, e]) if (o !== c && Math.abs(o.x - c.x) <= CW + 10 && o.s > c.s) { const q = o.s - c.s - CL; if (q < lg) { lg = q; lv = o.v; } }
    c.mood -= dt; if (c.mood <= 0) { c.dv = cl(c.dv + rnd(-9, 9), 50 / 3.6, 105 / 3.6); c.mood = rnd(4, 10); }
    let tg = c.dv; if (lg < 35) tg = Math.min(tg, lv - Math.max(0, 18 - lg) * .35);
    for (const g of S.sig) {                  // max speed that still lets the car stop ~2 m before the line (3 m/s²)
      const q = stopDist(g, c.s + CL / 2, c.v);
      if (q < Infinity) tg = Math.min(tg, Math.sqrt(6 * Math.max(q - 2, 0)));
    }
    const d = cl(tg - c.v, -6 * dt, 2 * dt); c.br = d < -.02; c.v = Math.max(0, c.v + d); c.s += c.v * dt;
  }
  S.t = S.t.filter(c => {
    if (c.ahead && c.s < e.s - CL) { c.ahead = false; S.ot++; }
    if (Math.abs(c.x - e.x) < CW - 4 && Math.abs(c.s - e.s) < CL - 2) { S.co++; if (e.dir) S.lcc++; S.fl = 1.5; e.v *= .3; log('COLLISION!'); return false; }
    return c.s - e.s < 230 && c.s - e.s > -130;
  });
}

// ---- metrics, decision log, scenarios
function metrics(dt) {
  const e = S.e;
  if (e.gap != null) { S.mg = Math.min(S.mg, e.gap); if (e.gap < 5 && !S.nmf) { S.nm++; S.nmf = 1; } else if (e.gap > 10) S.nmf = 0; } else S.nmf = 0;
  S.ht += dt; if (S.ht > .25) { S.ht = 0; S.hist.push(e.v * 3.6); if (S.hist.length > 120) S.hist.shift(); }
}
function log(t) { S.log.unshift(`<i>${S.time.toFixed(0)}s</i> ${t}`); S.log.length = Math.min(S.log.length, 5); S.lv++; }
function put(l, ah, kmh) {
  const e = S.e, s = e.s + ah, v = kmh / 3.6;
  S.t = S.t.filter(c => !(c.l == l && Math.abs(c.s - s) < 45));
  S.t.push({ s, l, x: lc(l), v, dv: v, mood: rnd(8, 14), col: COL[Math.random() * 6 | 0], br: false, ahead: ah > 0 });
}
function scenario(k) {
  const e = S.e, L = lane(e);
  if (k == 'stop') { put(L, 80, 15); log('Scenario: stalled car ahead'); }
  else if (k == 'block') { [0, 1, 2].forEach(l => put(l, 70 + l * 8, 45)); log('Scenario: all lanes blocked'); }
  else { put(L > 0 ? L - 1 : L + 1, -55, e.v * 3.6 + 35); log('Scenario: fast car passing'); }
}

// ---- drawing
function car(x, y, col, br, ang, ego) {
  ctx.save(); ctx.translate(x, y); ctx.rotate(ang * Math.PI / 180); ctx.translate(-CW / 2, -CH / 2);
  ctx.shadowColor = ego ? '#38e1ff' : 'rgba(0,0,0,.5)'; ctx.shadowBlur = ego ? 20 : 8;
  ctx.fillStyle = col; ctx.beginPath(); ctx.roundRect(0, 0, CW, CH, 10); ctx.fill(); ctx.shadowBlur = 0;
  ctx.fillStyle = '#19232f'; ctx.fillRect(6, 14, CW - 12, 18); ctx.fillRect(8, CH - 26, CW - 16, 11);
  ctx.fillStyle = '#fff5aa'; ctx.fillRect(4, 2, 9, 5); ctx.fillRect(CW - 13, 2, 9, 5);
  ctx.fillStyle = br ? '#ff2828' : '#781414'; ctx.fillRect(4, CH - 6, 11, 4); ctx.fillRect(CW - 15, CH - 6, 11, 4);
  if (ego) { ctx.fillStyle = '#fff'; ctx.fillRect(CW / 2 - 2, 36, 4, 28); }
  ctx.restore();
}
// ---- sensor rays (lidar-style): cast from the car, stop at the first car they hit
function rayHit(ox, oy, dx, dy, len) {
  let best = len;
  for (const c of S.t) {
    const cy = EY - (c.s - S.e.s) * PX, bx = [c.x - CW / 2, c.x + CW / 2], by = [cy - CH / 2, cy + CH / 2];
    let t0 = 0, t1 = best;
    for (const [o, d, [a, b]] of [[ox, dx, bx], [oy, dy, by]]) {
      if (Math.abs(d) < 1e-9) { if (o < a || o > b) { t0 = 1e9; break; } continue; }
      let u = (a - o) / d, w = (b - o) / d; if (u > w) [u, w] = [w, u];
      t0 = Math.max(t0, u); t1 = Math.min(t1, w); if (t0 > t1) { t0 = 1e9; break; }
    }
    if (t0 < best) best = t0;
  }
  return best;
}
function rays() {
  const e = S.e, f = e.ang * Math.PI / 180;               // rays follow the car's real heading
  const fan = [[-70, 300], [-45, 400], [-25, 500], [-10, 500], [0, 500], [10, 500], [25, 500], [45, 400], [70, 300]];
  const set = [];                                          // [origin y, angle(deg), length]
  fan.forEach(([a, L]) => set.push([EY - CH / 2, a, L]));                  // forward fan
  [-90, 90].forEach(a => set.push([EY, a, 140]));                          // left / right (blind spot)
  [[150, 260], [180, 300], [210, 260]].forEach(([a, L]) => set.push([EY + CH / 2, a, L]));  // rear
  ctx.lineWidth = 1.5;
  for (const [oy, a, L0] of set) {
    const L = L0 * (rain ? .6 : 1);
    const r = (a + f * 57.3) * Math.PI / 180, dx = Math.sin(r), dy = -Math.cos(r), d = rayHit(e.x, oy, dx, dy, L);
    const hit = d < L, col = hit ? `hsl(${Math.round(120 * d / L)},95%,55%)` : 'rgba(120,200,255,.35)';
    ctx.strokeStyle = col; ctx.beginPath(); ctx.moveTo(e.x, oy); ctx.lineTo(e.x + dx * d, oy + dy * d); ctx.stroke();
    if (hit) { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(e.x + dx * d, oy + dy * d, 4, 0, 7); ctx.fill(); }
  }
}
function beam(x, y) {
  const g = ctx.createLinearGradient(0, y, 0, y - 230); g.addColorStop(0, 'rgba(255,240,180,.4)'); g.addColorStop(1, 'rgba(255,240,180,0)');
  ctx.fillStyle = g; ctx.beginPath(); ctx.moveTo(x - 18, y); ctx.lineTo(x + 18, y); ctx.lineTo(x + 70, y - 230); ctx.lineTo(x - 70, y - 230); ctx.fill();
}
function stopLines(e) {                       // white stop line + crosswalk stripes at every signal
  for (const g of S.sig) {
    const y = EY - (g.s - e.s) * PX; if (y < -40 || y > H + 40) continue;
    ctx.fillStyle = '#f2f2f2'; ctx.fillRect(RL, y - 3, LW * LN, 6);
    ctx.fillStyle = 'rgba(255,255,255,.4)';
    for (let x = RL + 8; x < RL + LW * LN - 8; x += 22) ctx.fillRect(x, y - 34, 12, 24);
  }
}
function signalHeads(e) {                     // 3-lamp signal box on both sides of the road
  const lamps = [['red', '#ff3b3b', '#4a1616'], ['yellow', '#ffd23c', '#4a3d12'], ['green', '#3cff7a', '#124a24']];
  for (const g of S.sig) {
    const y = EY - (g.s - e.s) * PX; if (y < -50 || y > H + 50) continue;
    [RL - 32, RL + LW * LN + 12].forEach(x => {
      ctx.fillStyle = '#12151c'; ctx.beginPath(); ctx.roundRect(x, y - 31, 20, 62, 6); ctx.fill();
      lamps.forEach(([n, on, off], i) => {
        const act = g.st == n;
        ctx.fillStyle = act ? on : off; ctx.shadowColor = on; ctx.shadowBlur = act ? 16 : 0;
        ctx.beginPath(); ctx.arc(x + 10, y - 18 + i * 18, 6, 0, 7); ctx.fill();
      });
      ctx.shadowBlur = 0;
    });
  }
}
// ---- dashcam: first-person perspective view (FRONT or REAR) + object detection boxes
function camView() {
  const cx = $('cam').getContext('2d'), e = S.e, K = TH[th], W = CAMW, Hc = CAMH, dir = camMode == 'rear' ? -1 : 1;
  const base = e.s + dir * CL / 2;                                          // camera sits at the nose (front) or the tail (rear)
  const pan = FOC * Math.tan(e.ang * Math.PI / 180) * dir;                  // camera turns with the car's heading
  const D = s => dir * (s - base);                                          // world position -> distance in front of the camera
  const X = (l, d) => W / 2 + l * FOC / d - pan, Y = (d, h = 0) => HZ + (CAMY - h) * FOC / d, lat = px => (px - e.x) / PX;   // rear view is mirrored like a rear-view mirror
  const strip = (a, b, d0, d1) => { cx.beginPath(); cx.moveTo(X(a, d0), Y(d0)); cx.lineTo(X(a, d1), Y(d1)); cx.lineTo(X(b, d1), Y(d1)); cx.lineTo(X(b, d0), Y(d0)); cx.fill(); };
  const SK = [['#5aa8ff', '#cfe9ff'], ['#ff8a4a', '#5a3f6e'], ['#050818', '#141b45']][th], sky = cx.createLinearGradient(0, 0, 0, HZ);
  sky.addColorStop(0, SK[0]); sky.addColorStop(1, SK[1]);
  cx.fillStyle = sky; cx.fillRect(0, 0, W, HZ + 1);
  cx.fillStyle = K.grass; cx.fillRect(0, HZ, W, Hc - HZ);
  const D0 = 4, D1 = 400, rl = lat(RL), rr = lat(RL + LW * LN), L = lane(e);
  cx.fillStyle = K.road; strip(rl, rr, D0, D1);
  cx.fillStyle = 'rgba(60,220,120,.14)'; strip(lat(RL + L * LW), lat(RL + (L + 1) * LW), D0, 140);   // current lane
  cx.strokeStyle = K.line;                                                  // lane lines
  for (let i = 0; i <= LN; i++) {
    const l = lat(RL + i * LW);
    if (i == 0 || i == LN) { cx.lineWidth = 2; cx.beginPath(); cx.moveTo(X(l, D0), Y(D0)); cx.lineTo(X(l, D1), Y(D1)); cx.stroke(); continue; }
    for (let s = Math.floor((base - 260) / 16) * 16; s < base + 260; s += 16) {
      const a = D(s), b = D(s + 8), lo = Math.max(Math.min(a, b), D0), hi = Math.max(a, b); if (hi <= D0 || lo > 250) continue;
      cx.lineWidth = cl(.5 * FOC / lo, .6, 6); cx.beginPath(); cx.moveTo(X(l, lo), Y(lo)); cx.lineTo(X(l, hi), Y(hi)); cx.stroke();
    }
  }
  const marks = [], SCOL = { green: '#3cff7a', yellow: '#ffd23c', red: '#ff3b3b' };
  const LAMP = [['red', '#ff3b3b', '#4a1616'], ['yellow', '#ffd23c', '#4a3d12'], ['green', '#3cff7a', '#124a24']];
  for (const s of S.sig) {                                                  // stop line + signal heads
    const d = D(s.s); if (d < 3 || d > 300) continue;
    cx.fillStyle = '#f2f2f2'; strip(rl, rr, d - .6, d + .6);
    if (dir > 0) { cx.globalAlpha = .55; cx.fillStyle = SCOL[s.st]; strip(rl, rr, d - .6, d + .6); cx.globalAlpha = 1; }
    const sc = FOC / d;
    [RL - 22, RL + LW * LN + 22].forEach((px, k) => {
      const x = X(lat(px), d), bw = 3.2 * sc, by = Y(d, 16), bh = 9 * sc;
      cx.fillStyle = '#222'; cx.fillRect(x - .25 * sc, Y(d, 7), .5 * sc, 7 * sc);
      cx.fillStyle = '#12151c'; cx.fillRect(x - bw / 2, by, bw, bh);
      LAMP.forEach(([n, on, off], j) => { cx.fillStyle = dir < 0 ? '#0d0f14' : s.st == n ? on : off; cx.beginPath(); cx.arc(x, Y(d, 14.5 - j * 3), 1.1 * sc, 0, 7); cx.fill(); });
      if (dir > 0 && k == 0 && d < 250 && x > 0 && x < W)
        marks.push({ x: x - bw / 2 - 2, y: by - 2, w: bw + 4, h: bh + 4, col: SCOL[s.st], t: `SIGNAL ${s.st.toUpperCase()} ${Math.round(cl(.99 - d / 500 - (rain ? .08 : 0) - K.dark * .1, .4, .99) * 100)}%` });
    });
  }
  const vis = S.t.map(c => ({ c, d: dir * (c.s - e.s) - CL })).filter(o => o.d > 2 && o.d < 260).sort((a, b) => b.d - a.d);   // far -> near
  for (const { c, d } of vis) {                                             // cars: tail seen in front cam, nose seen in rear cam
    const sc = FOC / d, w = CW / PX * sc, h = 7 * sc, x0 = X(lat(c.x), d) - w / 2, y1 = Y(d), y0 = y1 - h;
    if (x0 > W || x0 + w < 0) continue;
    cx.fillStyle = 'rgba(0,0,0,.35)'; cx.fillRect(x0 - w * .03, y1 - h * .06, w * 1.06, h * .08);
    cx.fillStyle = c.col; cx.beginPath(); cx.roundRect(x0, y0 + h * .22, w, h * .72, w * .08); cx.fill();
    cx.beginPath(); cx.roundRect(x0 + w * .12, y0, w * .76, h * .5, w * .08); cx.fill();
    cx.fillStyle = '#19232f'; cx.fillRect(x0 + w * .18, y0 + h * .07, w * .64, h * .3);
    if (dir > 0) { cx.fillStyle = c.br ? '#ff2828' : '#781414'; cx.fillRect(x0 + w * .05, y0 + h * .6, w * .22, h * .1); cx.fillRect(x0 + w * .73, y0 + h * .6, w * .22, h * .1); }
    else {                                                                  // headlights + grille
      cx.fillStyle = '#0c0c10'; cx.fillRect(x0 + w * .32, y0 + h * .62, w * .36, h * .1);
      cx.fillStyle = '#fff5aa'; cx.shadowColor = '#fff5aa'; cx.shadowBlur = K.dark ? 10 : 0;
      cx.fillRect(x0 + w * .05, y0 + h * .58, w * .2, h * .12); cx.fillRect(x0 + w * .75, y0 + h * .58, w * .2, h * .12); cx.shadowBlur = 0;
    }
    cx.fillStyle = '#0c0c10'; cx.fillRect(x0 + w * .08, y1 - h * .12, w * .16, h * .12); cx.fillRect(x0 + w * .76, y1 - h * .12, w * .16, h * .12);
    c.cf ??= rnd(-.04, .04);                                                // per-car detector noise
    const conf = cl(.99 - d / 400 - (rain ? .12 : 0) - K.dark * .2 + c.cf, 0, .99), closing = dir < 0 && c.v > e.v + 2;
    if (conf > .55 && d < (rain ? 110 : 170))                               // weather / night can make far cars undetected
      marks.push({ x: x0 - 2, y: y0 - 2, w: w + 4, h: h + 4, col: closing && d < 60 ? '#ff4646' : d > 40 ? '#3cff7a' : d > 20 ? '#ffd23c' : '#ff4646',
        t: `CAR ${d.toFixed(0)}m ${Math.round(conf * 100)}%${closing ? ' ▲' : ''}` });
  }
  if (K.dark) { cx.fillStyle = `rgba(5,8,30,${K.dark * .6})`; cx.fillRect(0, 0, W, Hc); }
  if (rain) {
    cx.fillStyle = 'rgba(40,70,110,.18)'; cx.fillRect(0, 0, W, Hc); cx.strokeStyle = 'rgba(190,210,255,.5)'; cx.lineWidth = 1; cx.beginPath();
    for (const d of drops) { const x = d.x * W / 480, y = d.y * Hc / H; cx.moveTo(x, y); cx.lineTo(x - 2, y + 7); }
    cx.stroke();
  }
  cx.lineWidth = 1.5; cx.font = 'bold 8px monospace';                       // detection boxes drawn on top
  for (const m of marks) {
    cx.strokeStyle = m.col; cx.strokeRect(m.x, m.y, m.w, m.h);
    if (m.w > 14) { const tw = m.t.length * 4.9 + 6, ly = Math.max(0, m.y - 11); cx.fillStyle = m.col; cx.fillRect(m.x, ly, tw, 11); cx.fillStyle = '#04121a'; cx.fillText(m.t, m.x + 3, ly + 8.5); }
  }
  cx.fillStyle = '#fff'; cx.font = 'bold 9px monospace'; cx.fillText(dir > 0 ? '● FRONT CAM' : '● REAR CAM', 6, 12); cx.fillText(`${marks.length} objects`, W - 68, 12);
}
function graph() {                            // live speed chart + cruise setpoint
  const g = $('gr').getContext('2d'), w = 290, h = 70;
  g.clearRect(0, 0, w, h); g.strokeStyle = 'rgba(255,255,255,.1)'; g.lineWidth = 1;
  [5, 35, 65].forEach(y => { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); });
  const Y = v => h - 5 - cl(v / 260, 0, 1) * (h - 10);
  g.setLineDash([4, 4]); g.strokeStyle = 'rgba(255,200,60,.7)'; g.beginPath(); g.moveTo(0, Y(S.e.cr * 3.6)); g.lineTo(w, Y(S.e.cr * 3.6)); g.stroke(); g.setLineDash([]);
  g.strokeStyle = '#38e1ff'; g.lineWidth = 2; g.beginPath();
  S.hist.forEach((v, i) => i ? g.lineTo(i * w / 119, Y(v)) : g.moveTo(0, Y(v))); g.stroke();
}
function draw() {
  const e = S.e;
  const K = TH[th];
  ctx.fillStyle = K.grass; ctx.fillRect(0, 0, 480, H);
  const f0 = Math.floor(e.s / 30) * 30 - 60;                              // roadside trees
  for (let sp = f0; sp < f0 + 360; sp += 30) {
    const y = EY - (sp - e.s) * PX; if (y < -20 || y > H + 20) continue;
    [[28, 14], [RL + LW * LN + 32, 12]].forEach(([x, r]) => {
      ctx.fillStyle = K.tree; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
      ctx.fillStyle = K.tree2; ctx.beginPath(); ctx.arc(x - 3, y - 3, r * .55, 0, 7); ctx.fill();
    });
  }
  ctx.fillStyle = K.road; ctx.fillRect(RL, 0, LW * LN, H);
  ctx.fillStyle = K.line; ctx.fillRect(RL - 4, 0, 4, H); ctx.fillRect(RL + LW * LN, 0, 4, H);
  const off = (e.s * PX) % 80;
  for (let i = 1; i < LN; i++) for (let k = -1; k < 10; k++) ctx.fillRect(RL + i * LW - 2, k * 80 + off, 4, 40);
  stopLines(e);
  if (K.dark) {                               // dusk / night: darken world, then light it with headlight beams
    ctx.fillStyle = `rgba(5,8,30,${K.dark})`; ctx.fillRect(0, 0, 480, H);
    if (th == 1) { ctx.fillStyle = 'rgba(255,120,40,.12)'; ctx.fillRect(0, 0, 480, H); }
    ctx.globalCompositeOperation = 'lighter';
    [e, ...S.t].forEach(c => beam(c.x, c === e ? EY - CH / 2 : EY - (c.s - e.s) * PX - CH / 2));
    ctx.globalCompositeOperation = 'source-over';
  }
  signalHeads(e);
  if (ov) {                                   // sensor overlay: blind-spot zones + safety threshold
    [[-1, e.sl], [1, e.sr]].forEach(([d, ok]) => {
      const l = lane(e) + d;
      if (l >= 0 && l < LN) { ctx.fillStyle = ok ? 'rgba(60,220,120,.16)' : 'rgba(255,70,70,.22)'; ctx.fillRect(RL + l * LW + 6, EY - 130, LW - 12, 260); }
    });
    const sf = (SB + ST * e.v) * PX; ctx.fillStyle = 'rgba(255,200,0,.16)'; ctx.fillRect(e.x - 28, EY - 42 - sf, 56, sf);
  }
  for (const c of S.t) { const y = EY - (c.s - e.s) * PX; if (y > -CH && y < H + CH) car(c.x, y, c.col, c.br, 0); }
  if (ov) rays();
  if (ov && e.lead) {
    const y = EY - (e.lead.s - e.s) * PX + CH / 2; ctx.strokeStyle = e.gap < 25 ? '#ff4646' : '#ffd23c'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(e.x, EY - CH / 2); ctx.lineTo(e.lead.x, y); ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle; ctx.font = '14px monospace'; ctx.fillText(e.gap.toFixed(0) + ' m', e.x + 30, (y + EY - CH / 2) / 2);
  }
  car(e.x, EY, '#2d9cff', e.a < -.5, e.ang, true);
  if (rain) {                                 // rain: tint + falling streaks
    ctx.fillStyle = 'rgba(40,70,110,.18)'; ctx.fillRect(0, 0, 480, H); ctx.strokeStyle = 'rgba(190,210,255,.55)'; ctx.lineWidth = 1; ctx.beginPath();
    for (const d of drops) { ctx.moveTo(d.x, d.y); ctx.lineTo(d.x - 3, d.y + d.v); d.y += d.v * .9; d.x -= 1; if (d.y > H) { d.y = -20; d.x = Math.random() * 480; } }
    ctx.stroke();
  }
  if (S.fl > 0) { ctx.fillStyle = '#ff4646'; ctx.font = 'bold 40px monospace'; ctx.fillText('COLLISION', 120, 200); }
  if (!safety) { ctx.fillStyle = '#ff4646'; ctx.font = 'bold 15px monospace'; ctx.fillText('SAFETY LAYER OFF', 155, 28); }
  if (sensorNoise) { ctx.fillStyle = '#ffb347'; ctx.font = 'bold 13px monospace'; ctx.fillText('SENSOR NOISE ON', 170, 46); }
  if (bench) { ctx.fillStyle = 'rgba(0,0,0,.55)'; ctx.fillRect(0, 260, 480, 80); ctx.fillStyle = '#fff'; ctx.font = 'bold 20px monospace'; ctx.fillText('RUNNING SAFETY TEST...', 100, 308); }
  if (pause) { ctx.fillStyle = '#fff'; ctx.font = 'bold 40px monospace'; ctx.fillText('PAUSED', 160, 300); }
}
function hud() {                              // dashboard: speedometer + telemetry
  const e = S.e, k = e.v * 3.6, C = { CRUISING: '#5adc82', FOLLOWING: '#f0c846', BRAKING: '#ff963c', 'EMERGENCY BRAKE': '#ff4646', 'SLOWING FOR SIGNAL': '#ff963c', 'STOPPED AT SIGNAL': '#ff4646' };
  $('sp').textContent = Math.round(k); $('nd').style.transform = `rotate(${-135 + cl(k / 260, 0, 1) * 270}deg)`;
  $('st').textContent = e.m; $('st').style.color = C[e.m] || '#5aaaff';
  $('gp').textContent = e.gap == null ? 'Clear (>100 m)' : e.gap.toFixed(1) + ' m';
  { const ag = Math.round(e.ang * 10) / 10 || 0; $('an').textContent = (ag > 0 ? '+' : '') + ag.toFixed(1) + '°'; } $('ln').textContent = (lane(e) + 1) + ' / 3';
  $('ld').textContent = e.lead ? Math.round(e.lead.v * 3.6) + ' km/h' : '-'; $('cr').textContent = Math.round(e.cr * 3.6) + ' km/h';
  $('bs').textContent = `L ${e.sl ? 'clear' : 'BLOCKED'} · R ${e.sr ? 'clear' : 'BLOCKED'}`;
  const sg = S.sig.find(g => g.s > e.s + CL / 2), SC = { green: '#5adc82', yellow: '#f0c846', red: '#ff4646' };
  if (sg && sg.s - e.s < 400) {
    $('sg').textContent = `${sg.st.toUpperCase()} ${Math.max(0, Math.ceil(SG[sg.st] - sg.t))}s · ${(sg.s - e.s - CL / 2).toFixed(0)} m`;
    $('sg').style.color = SC[sg.st];
  } else { $('sg').textContent = '-'; $('sg').style.color = ''; }
  document.querySelectorAll('.bar i b').forEach((b, i) => b.style.width = (e.p[i] * 100) + '%');
  $('stats').innerHTML = `Distance <b>${(S.dist / 1000).toFixed(2)}</b> km · Avg <b>${(S.dist / Math.max(S.time, 1) * 3.6).toFixed(0)}</b> km/h<br>` +
    `Overtakes <b>${S.ot}</b> · Lane changes <b>${S.lc}</b><br>Min gap <b>${S.mg > 1e8 ? '-' : S.mg.toFixed(1) + ' m'}</b> · Near misses <b>${S.nm}</b> · Collisions <b>${S.co}</b><br>` +
    `Red-light violations <b>${S.rl}</b><br>Unsafe lane-change requests <b>${S.ua}</b> (${safety ? 'blocked' : '<b style="color:#ff4646">CARRIED OUT</b>'})`;
  graph(); $('bt').textContent = 'Theme: ' + TH[th].n; $('bx').textContent = 'Rain: ' + (rain ? 'ON' : 'OFF'); $('bm').textContent = 'Mode: ' + (manual ? 'MANUAL' : 'AI'); $('bsf').textContent = 'Safety layer: ' + (safety ? 'ON' : 'OFF'); $('bnz').textContent = 'Sensor noise: ' + (sensorNoise ? 'ON' : 'OFF');
  if (S.lv !== lv) { lv = S.lv; $('log').innerHTML = S.log.map(t => `<li>${t}</li>`).join(''); }
}

// ---- main
const net = new Net(); let S, pause = false, ov = true, last = 0, manual = false, th = 0, rain = false, lv = -1, camMode = 'front', EVAL = null, bench = false, safety = true, sensorNoise = 0;
$('bars').innerHTML = LAB.map(n => `<div class="bar"><span>${n}</span><i><b></b></i></div>`).join('');
function setCam(m) { camMode = m; document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('on', b.dataset.cam == m)); }
const keys = {};
addEventListener('keyup', ev => { keys[ev.key.length == 1 ? ev.key.toLowerCase() : ev.key] = false; });
addEventListener('keydown', ev => {
  if (!S) return;                             // FIX: ignore keys while the network is still training
  const k = ev.key.length == 1 ? ev.key.toLowerCase() : ev.key; keys[k] = true;
  if (k == ' ') pause = !pause; else if (k == 'h') ov = !ov; else if (k == 'r') reset();
  else if (k == 'o') spawn(95, lane(S.e), 40);
  else if (k == 'c') setCam(camMode == 'front' ? 'rear' : 'front');   // C = front / rear camera
  else if (k == 'm') manual = !manual;        // M = switch between AI and manual driving
  else if (k == 'n') { sensorNoise = sensorNoise ? 0 : 1; log(sensorNoise ? 'Sensor noise ON: side-sensor readings are unreliable' : 'Sensor noise OFF'); }   // N = noisy side sensors
  else if (k == 'v') { safety = !safety; log(safety ? 'Safety layer ON' : 'Safety layer OFF: lane changes are no longer checked'); }   // V = safety layer on / off
  else if (k == 't') th = (th + 1) % 3;       // T = day / sunset / night
  else if (k == 'x') { rain = !rain; log(rain ? 'Rain: sensor range -40%, longer headway' : 'Rain stopped'); }
  else if (!manual && k == 'ArrowUp') S.e.cr = Math.min(130 / 3.6, S.e.cr + 10 / 3.6);
  else if (!manual && k == 'ArrowDown') S.e.cr = Math.max(50 / 3.6, S.e.cr - 10 / 3.6);
  if (k == ' ' || k.startsWith('Arrow')) ev.preventDefault();
});
addEventListener('click', ev => {             // control buttons
  const b = ev.target.closest && ev.target.closest('button'); if (!b) return;
  if (!S) return;                             // FIX: ignore clicks while the network is still training
  if (b.dataset.cam) { setCam(b.dataset.cam); b.blur(); return; } const a = b.dataset.a; b.blur();
  if (a == 'theme') th = (th + 1) % 3; else if (a == 'rain') { rain = !rain; log(rain ? 'Rain: sensor range -40%, longer headway' : 'Rain stopped'); }
  else if (a == 'manual') manual = !manual;
  else if (a == 'safety') { safety = !safety; log(safety ? 'Safety layer ON' : 'Safety layer OFF: lane changes are no longer checked'); }
  else if (a == 'noise') { sensorNoise = sensorNoise ? 0 : 1; log(sensorNoise ? 'Sensor noise ON: side-sensor readings are unreliable' : 'Sensor noise OFF'); }
  else if (a == 'compare') runCompare();
  else scenario(a);
});
function loop(t) {
  const dt = Math.min((t - last) / 1000 || 0, .05); last = t;
  if (!pause && !bench) step(dt);
  draw(); camView(); hud(); requestAnimationFrame(loop);
}
// ---- model evaluation: accuracy, confusion table and loss curve on data the network has NEVER seen
function evaluate(X, Y) {                     // cm[actual][predicted] = how many samples
  const cm = Array.from({ length: 4 }, () => Array(4).fill(0)); let loss = 0;
  X.forEach((x, i) => { const p = net.f(x).p; cm[Y[i]][p.indexOf(Math.max(...p))]++; loss -= Math.log(Math.max(p[Y[i]], 1e-9)); });
  return { cm, acc: cm.reduce((s, r, k) => s + r[k], 0) / X.length, loss: loss / X.length, n: X.length };
}
function drawLoss() {                         // training loss (cyan) vs test loss (yellow) over training
  const g = $('lo').getContext('2d'), w = 290, h = 80, c = EVAL.curve, n = c.tr.length;
  g.clearRect(0, 0, w, h); g.strokeStyle = 'rgba(255,255,255,.1)'; g.lineWidth = 1;
  [10, 40, 70].forEach(y => { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); });
  const mx = Math.max(...c.tr, ...c.te), Y = v => h - 8 - v / mx * (h - 16);
  [[c.tr, '#38e1ff'], [c.te, '#f5b942']].forEach(([a, col]) => {
    g.strokeStyle = col; g.lineWidth = 2; g.beginPath();
    a.forEach((v, i) => i ? g.lineTo(i * w / (n - 1), Y(v)) : g.moveTo(0, Y(v))); g.stroke();
  });
  g.font = '9px monospace'; g.fillStyle = '#7f8aa6'; g.fillText('loss ' + mx.toFixed(2), 3, 10);
  g.fillStyle = '#38e1ff'; g.fillText('train', w - 70, 10); g.fillStyle = '#f5b942'; g.fillText('test', w - 32, 10);
}
function showEval() {                         // fill the "Model test" card
  const E = EVAL;
  $('acc').innerHTML = `Test accuracy <b>${(E.test.acc * 100).toFixed(1)}%</b> (${E.test.n} unseen samples)<br>` +
    `Training accuracy <b>${(E.train.acc * 100).toFixed(1)}%</b> · Test loss <b>${E.test.loss.toFixed(3)}</b>`;
  let h = '<tr><th></th>' + LAB.map(n => `<th>${n}</th>`).join('') + '<th>Recall</th></tr>';
  E.test.cm.forEach((row, k) => {
    const t = row.reduce((a, b) => a + b, 0);
    h += `<tr><th>${LAB[k]}</th>` + row.map((v, j) => `<td class="${j == k ? 'ok' : v ? 'bad' : ''}">${v}</td>`).join('') + `<td>${t ? Math.round(row[k] / t * 100) + '%' : '-'}</td></tr>`;
  });
  $('cm').innerHTML = h; drawLoss();
}
function trainAsync() {                       // train in small chunks so the page stays alive, then start driving
  const TR = dataset(10000), TE = dataset(3000), TOTAL = 250000, CH = 5000, curve = { tr: [], te: [] }; let done = 0;
  (function chunk() {
    curve.tr.push(net.train(TR.X, TR.Y, CH, .03)); curve.te.push(evaluate(TE.X, TE.Y).loss); done += CH;
    $('msg').textContent = `Training the network… ${Math.round(done / TOTAL * 100)}%`;
    if (done < TOTAL) { setTimeout(chunk, 0); return; }
    EVAL = { train: evaluate(TR.X, TR.Y), test: evaluate(TE.X, TE.Y), curve };
    $('msg').textContent = `Network trained · accuracy on unseen test data ${(EVAL.test.acc * 100).toFixed(1)}%`;
    showEval(); reset(); requestAnimationFrame(loop);
  })();
}
// ---- safety-layer test: the SAME random traffic is driven with the safety layer ON and OFF, with normal and noisy sensors
const BN = 8, BT = 180, BDT = 1 / 30, NOISE = 1;   // drives per column, seconds per drive, simulation time step, size of the sensor error
function mulberry32(a) {                      // small seeded random generator: same seed = same traffic
  return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
function runCompare() {
  if (!S || bench) return;
  const jobs = [], out = { '0on': [], '0off': [], '1on': [], '1off': [] }, MAXS = Math.round(BT / BDT);
  for (const nz of [0, 1]) for (let i = 0; i < BN; i++) jobs.push([i, true, nz], [i, false, nz]);
  let j = 0, B = null, rng = null, n = 0;
  bench = true; $('cmp').disabled = true; $('cmpmsg').textContent = 'Running safety test... 0%';
  (function chunk() {                         // work in small pieces so the page stays alive
    const liveS = S, sm = manual, sr = rain, ss = safety, sn = sensorNoise, rand = Math.random;
    manual = false; rain = false;             // the test always uses the AI in clear weather
    try {
      let budget = 1500;
      while (budget > 0 && j < jobs.length) {
        const [seed, mode, nz] = jobs[j];
        if (!B) { rng = mulberry32(1000 + seed); Math.random = rng; safety = mode; sensorNoise = nz * NOISE; reset(); B = S; n = 0; }   // start a new drive
        Math.random = rng; safety = mode; sensorNoise = nz * NOISE; S = B;
        const k = Math.min(budget, MAXS - n);
        for (let q = 0; q < k; q++) step(BDT);
        n += k; budget -= k; B = S;
        if (n >= MAXS) { out[nz + (mode ? 'on' : 'off')].push({ co: B.co, lcc: B.lcc, nm: B.nm, ua: B.ua, ul: B.ul }); j++; B = null; }
      }
    } finally { S = liveS; manual = sm; rain = sr; safety = ss; sensorNoise = sn; Math.random = rand; }   // always give the live simulation back
    if (j < jobs.length) { $('cmpmsg').textContent = `Running safety test... ${Math.round(j / jobs.length * 100)}%`; setTimeout(chunk, 0); return; }
    bench = false; $('cmp').disabled = false; showCompare(out);
  })();
}
function showCompare(o) {
  const sum = (k, c) => o[c].reduce((s, r) => s + r[k], 0);
  const rows = [['Collisions', 'co'], ['…in a lane change', 'lcc'], ['Near misses', 'nm'], ['Unsafe changes done', 'ul']];
  let h = '<tr><th rowspan="2"></th><th colspan="2">Normal sensors</th><th colspan="2">Noisy sensors</th></tr><tr><th>ON</th><th>OFF</th><th>ON</th><th>OFF</th></tr>';
  for (const [name, k] of rows)
    h += `<tr><th>${name}</th>` + [0, 1].map(z => { const a = sum(k, z + 'on'), b = sum(k, z + 'off'); return `<td class="${a < b ? 'ok' : ''}">${a}</td><td class="${b > a ? 'bad' : ''}">${b}</td>`; }).join('') + '</tr>';
  $('cmt').innerHTML = h;
  const ca = sum('co', '1on'), cb = sum('co', '1off'), c0 = sum('co', '0on'), c1 = sum('co', '0off');
  $('cmpmsg').innerHTML = `${BN} identical ${BT / 60}-minute drives per column in heavy traffic. ON/OFF = safety layer. Lower is better.<br>` +
    (cb > ca ? `<b>With noisy sensors, turning the safety layer OFF caused ${cb - ca} more collisions.</b>` : 'No extra collisions in this run; press the button again (traffic is random).') +
    (c1 > c0 ? ` With normal sensors it also caused ${c1 - c0} more.` : ' With normal sensors the network was already safe.');
}

$('msg').textContent = 'Training the network… 0%';
setTimeout(trainAsync, 50);
