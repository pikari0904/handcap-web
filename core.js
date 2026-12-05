// handcap の計算部分（ブラウザと Node の両方で動く。外部ライブラリなし）
// Python 版 handcap/{handmodel,fit,pipeline}.py を移したもの。座標の決まりは handcap/board.py と同じ。

export const ALGO_VERSION = "0.12.0-web";
export const SHEET = { cols: 15, rows: 10, sq: 17, mk: 12, dict: "DICT_4X4_100", ox: 21, oy: 20, legacy: false };
export const STATIC = ["s1a", "s1b", "s2a", "s2b", "s2p"];
export const DYNAMIC = ["s3s", "s3o"];
export const FINGERS = ["index", "middle", "ring", "little"];
const LM_FINGER = [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const N_SHARED = 27, N_ANG = 20, N_LOCAL = 26;
const UP = [0, 0, -1];
const D2R = Math.PI / 180, R2D = 180 / Math.PI;

// ChArUco の角の番号 → 盤の座標 [mm]
export function cornerObj(id) {
  const n = SHEET.cols - 1;
  return [((id % n) + 1) * SHEET.sq, (Math.floor(id / n) + 1) * SHEET.sq, 0];
}

// ---------- 小さな線形代数 ----------
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scl = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => scl(a, 1 / (norm(a) || 1e-12));
const mv = (M, v) => [M[0] * v[0] + M[1] * v[1] + M[2] * v[2], M[3] * v[0] + M[4] * v[1] + M[5] * v[2], M[6] * v[0] + M[7] * v[1] + M[8] * v[2]];
const mm = (A, B) => { const C = new Array(9); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]; return C; };
const median = (a) => { const s = Float64Array.from(a).filter(Number.isFinite).sort(); const n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN; };

export function rotvecToR(r) {
  const th = Math.hypot(r[0], r[1], r[2]);
  if (th < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const k = [r[0] / th, r[1] / th, r[2] / th], c = Math.cos(th), s = Math.sin(th), v = 1 - c;
  return [c + k[0] * k[0] * v, k[0] * k[1] * v - k[2] * s, k[0] * k[2] * v + k[1] * s,
    k[1] * k[0] * v + k[2] * s, c + k[1] * k[1] * v, k[1] * k[2] * v - k[0] * s,
    k[2] * k[0] * v - k[1] * s, k[2] * k[1] * v + k[0] * s, c + k[2] * k[2] * v];
}
export function RtoRotvec(R) {
  const c = Math.min(1, Math.max(-1, (R[0] + R[4] + R[8] - 1) / 2)), th = Math.acos(c);
  if (th < 1e-9) return [0, 0, 0];
  if (Math.sin(th) < 1e-6) { // 180° 付近
    const d = [Math.sqrt(Math.max(0, (R[0] + 1) / 2)), Math.sqrt(Math.max(0, (R[4] + 1) / 2)), Math.sqrt(Math.max(0, (R[8] + 1) / 2))];
    if (R[1] < 0) d[1] = -d[1]; if (R[2] < 0) d[2] = -d[2];
    return scl(unit(d), th);
  }
  const v = [R[7] - R[5], R[2] - R[6], R[3] - R[1]];
  return scl(v, th / (2 * Math.sin(th)));
}

// ---------- 手のモデル（handmodel.py と同じ） ----------
const mirrorY = (hand) => hand === "right" ? -1 : 1;

// 掌座標系の決め方：手首・人差し指 MCP・小指 MCP の 3 点が z = 0 の面に乗り、y 軸は人差し指 MCP → 小指 MCP の向き。
// これで座標系の向きが一つに決まる（人差し指と小指の MCP の z と、小指の MCP の x は変数にしない）
function unpackShared(s) {
  const mcp = [[s[0], s[1], 0], [s[2], s[3], s[4]], [s[5], s[6], s[7]], [s[0], s[8], 0]];
  const L = [[s[9], s[10], s[11]], [s[12], s[13], s[14]], [s[15], s[16], s[17]], [s[18], s[19], s[20]]];
  return { mcp, L, cmc: [s[21], s[22], s[23]], LT: [s[24], s[25], s[26]] };
}
function packShared(mcp, L, cmc, LT) {
  return [mcp[0][0], mcp[0][1], ...mcp[1], ...mcp[2], mcp[3][1], ...L.flat(), ...cmc, ...LT];
}
function rotAbout(axis, v, th) {
  const c = Math.cos(th), s = Math.sin(th);
  return add(add(scl(v, c), scl(cross(axis, v), s)), scl(axis, dot(axis, v) * (1 - c)));
}
export function fk(s, a) {
  const { mcp, L, cmc, LT } = unpackShared(s);
  const P = new Array(21);
  P[0] = [0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const ab = a[4 * k], u = [Math.cos(ab), Math.sin(ab), 0];
    let phi = 0, p = mcp[k];
    P[LM_FINGER[k][0]] = p;
    for (let j = 0; j < 3; j++) {
      phi += a[4 * k + 1 + j];
      p = add(p, scl([Math.cos(phi) * u[0], Math.cos(phi) * u[1], -Math.sin(phi)], L[k][j]));
      P[LM_FINGER[k][j + 1]] = p;
    }
  }
  const [yaw, pitch, tm, ti] = [a[16], a[17], a[18], a[19]];
  const d0 = [Math.cos(pitch) * Math.cos(yaw), Math.cos(pitch) * Math.sin(yaw), -Math.sin(pitch)];
  const w = unit(cross([0, 0, 1], d0));
  const d1 = rotAbout(w, d0, tm), d2 = rotAbout(w, d1, ti);
  P[1] = cmc; P[2] = add(cmc, scl(d0, LT[0])); P[3] = add(P[2], scl(d1, LT[1])); P[4] = add(P[3], scl(d2, LT[2]));
  return P;
}
export function toWorld(s, pose, a, hand) {
  const R = rotvecToR(pose), my = mirrorY(hand), t = [pose[3], pose[4], pose[5]];
  return fk(s, a).map((p) => add(mv(R, [p[0], my * p[1], p[2]]), t));
}

function palmBasis(X, dorsal, force = false) {
  const W = X[0], I = X[5], Lm = X[17];
  let y = unit(sub(Lm, I)), n;
  if (force) { // 手の甲の向きが撮影の手順から分かっている（1a・1b・2p）
    n = unit(dorsal);
    y = unit(sub(y, scl(n, dot(y, n))));
  } else {
    n = cross(sub(I, W), sub(Lm, W));
    n = unit(sub(n, scl(y, dot(n, y))));
    if (dot(n, dorsal) < 0) n = scl(n, -1);
  }
  const c = [5, 9, 13, 17].reduce((acc, i) => add(acc, scl(X[i], 0.25)), [0, 0, 0]);
  let f = sub(c, W);
  f = unit(sub(sub(f, scl(y, dot(f, y))), scl(n, dot(f, n))));
  return [f, y, n]; // 列ベクトル（世界座標）
}
function anglesFromPoints(P) {
  const ang = new Array(N_ANG).fill(0);
  for (let k = 0; k < 4; k++) {
    const q = LM_FINGER[k].map((i) => P[i]);
    const s = [sub(q[1], q[0]), sub(q[2], q[1]), sub(q[3], q[2])];
    const ab = Math.atan2(s[0][1], s[0][0]), u = [Math.cos(ab), Math.sin(ab), 0];
    const phi = s.map((v) => Math.atan2(-v[2], dot(v, u)));
    ang.splice(4 * k, 4, ab, phi[0], phi[1] - phi[0], phi[2] - phi[1]);
  }
  const t = [1, 2, 3, 4].map((i) => P[i]);
  const d = [sub(t[1], t[0]), sub(t[2], t[1]), sub(t[3], t[2])];
  const d0 = unit(d[0]);
  const bend = (a, b) => Math.acos(Math.min(1, Math.max(-1, dot(a, b) / norm(a) / norm(b))));
  ang.splice(16, 4, Math.atan2(d0[1], d0[0]), Math.asin(Math.min(1, Math.max(-1, -d0[2]))), bend(d[0], d[1]), bend(d[1], d[2]));
  return ang;
}
function initFromPoints(X, dorsal, hand, force = false) {
  const [bx, by, bz] = palmBasis(X, dorsal, force);
  const P = X.map((p) => { const v = sub(p, X[0]); return [dot(v, bx), dot(v, by), dot(v, bz)]; });
  const my = mirrorY(hand);
  const R = [bx[0], my * by[0], bz[0], bx[1], my * by[1], bz[1], bx[2], my * by[2], bz[2]];
  return { P, pose: [...RtoRotvec(R), ...X[0]], ang: anglesFromPoints(P) };
}
function sharedFromPoints(Ps) {
  const med3 = (i) => [0, 1, 2].map((c) => median(Ps.map((P) => P[i][c])));
  const mcp = LM_FINGER.map((f) => med3(f[0]));
  const L = LM_FINGER.map((f) => [0, 1, 2].map((j) => median(Ps.map((P) => norm(sub(P[f[j + 1]], P[f[j]]))))));
  const LT = [0, 1, 2].map((j) => median(Ps.map((P) => norm(sub(P[j + 2], P[j + 1])))));
  return packShared(mcp, L, med3(1), LT);
}

// ---------- カメラ ----------
// 画素 → ゆがみを取り除いた正規化座標（k1, k2, p1, p2, k3）
export function undistort(u, v, K, dist) {
  const [fx, cx, fy, cy] = [K[0], K[2], K[4], K[5]];
  const [k1, k2, p1, p2, k3] = [dist[0] || 0, dist[1] || 0, dist[2] || 0, dist[3] || 0, dist[4] || 0];
  const x0 = (u - cx) / fx, y0 = (v - cy) / fy;
  let x = x0, y = y0;
  for (let i = 0; i < 20; i++) {
    const r2 = x * x + y * y, rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    const dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x), dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
    x = (x0 - dx) / rad; y = (y0 - dy) / rad;
  }
  return [x, y];
}
export function projectPx(X, R, t, K, dist) {
  const c = add(mv(R, X), t), x = c[0] / c[2], y = c[1] / c[2];
  const [k1, k2, p1, p2, k3] = [dist[0] || 0, dist[1] || 0, dist[2] || 0, dist[3] || 0, dist[4] || 0];
  const r2 = x * x + y * y, rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
  const xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
  return [K[0] * xd + K[2], K[4] * yd + K[5]];
}

// ---------- 紙（平面）からカメラの位置を求める（OpenCV の solvePnP の代わり） ----------
// 繰り返しの回数に上限があるので、計算しにくいコマでも必ず終わる。
function smallestEigvecN(M) { // 対称 n×n、ヤコビ法
  const n = M.length, A = M.map((r) => r.slice()), V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 50; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-24) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(A[p][q]) < 1e-300) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
      for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
      for (let k = 0; k < n; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
    }
  }
  let m = 0; for (let i = 1; i < n; i++) if (A[i][i] < A[m][m]) m = i;
  return V.map((r) => r[m]);
}
// obj：紙の座標 [X, Y, 0] の配列、img：画素の座標、cam：{K, dist}。返り値 {R, t, err(px)} か null
// 角の並びの広がり（短い方向 / 長い方向、0 = 一直線）
export function boardSpread(obj) {
  const n = obj.length; if (n < 3) return 0;
  const mx = obj.reduce((a, p) => a + p[0], 0) / n, my = obj.reduce((a, p) => a + p[1], 0) / n;
  let sxx = 0, syy = 0, sxy = 0;
  for (const p of obj) { sxx += (p[0] - mx) ** 2; syy += (p[1] - my) ** 2; sxy += (p[0] - mx) * (p[1] - my); }
  const tr = sxx + syy, dt = Math.sqrt(Math.max(0, (sxx - syy) ** 2 + 4 * sxy * sxy));
  return tr > 0 ? Math.sqrt(Math.max(0, (tr - dt) / 2) / ((tr + dt) / 2)) : 0;
}
export function planarPose(obj, img, cam, minN = 6) {
  const n = obj.length;
  if (n < minN) return null;
  // 角の並びの広がり（一直線に近いと計算できない）
  const mx = obj.reduce((a, p) => a + p[0], 0) / n, my = obj.reduce((a, p) => a + p[1], 0) / n;
  let sxx = 0, syy = 0, sxy = 0;
  for (const p of obj) { sxx += (p[0] - mx) ** 2; syy += (p[1] - my) ** 2; sxy += (p[0] - mx) * (p[1] - my); }
  const tr = sxx + syy, dt = Math.sqrt(Math.max(0, (sxx - syy) ** 2 + 4 * sxy * sxy));
  const l1 = (tr + dt) / 2, l2 = (tr - dt) / 2;
  if (!(l2 > 0) || Math.sqrt(l2 / l1) < 0.2) return null;
  const f = cam.K[0];
  const nrm = img.map(([u, v]) => undistort(u, v, cam.K, cam.dist));
  // 正規化（ハートレー）
  const so = Math.SQRT2 / Math.sqrt(tr / n);
  const ix = nrm.reduce((a, p) => a + p[0], 0) / n, iy = nrm.reduce((a, p) => a + p[1], 0) / n;
  const si = Math.SQRT2 / (nrm.reduce((a, p) => a + Math.hypot(p[0] - ix, p[1] - iy), 0) / n || 1);
  const M = Array.from({ length: 9 }, () => Array(9).fill(0));
  for (let k = 0; k < n; k++) {
    const X = (obj[k][0] - mx) * so, Y = (obj[k][1] - my) * so, x = (nrm[k][0] - ix) * si, y = (nrm[k][1] - iy) * si;
    for (const r of [[-X, -Y, -1, 0, 0, 0, x * X, x * Y, x], [0, 0, 0, -X, -Y, -1, y * X, y * Y, y]])
      for (let a = 0; a < 9; a++) for (let b = 0; b < 9; b++) M[a][b] += r[a] * r[b];
  }
  const h = smallestEigvecN(M);
  // H = Ti⁻¹ · Hn · To
  const Hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]];
  const To = [[so, 0, -so * mx], [0, so, -so * my], [0, 0, 1]], Tii = [[1 / si, 0, ix], [0, 1 / si, iy], [0, 0, 1]];
  const mul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((a, v, k) => a + v * B[k][j], 0)));
  const H = mul(mul(Tii, Hn), To);
  const h1 = [H[0][0], H[1][0], H[2][0]], h2 = [H[0][1], H[1][1], H[2][1]], h3 = [H[0][2], H[1][2], H[2][2]];
  let lam = 2 / (norm(h1) + norm(h2));
  if (h3[2] * lam < 0) lam = -lam;
  const r1 = unit(scl(h1, lam)), r2 = unit(sub(scl(h2, lam), scl(r1, dot(r1, scl(h2, lam))))), r3 = cross(r1, r2);
  const R0 = [r1[0], r2[0], r3[0], r1[1], r2[1], r3[1], r1[2], r2[2], r3[2]];
  const x0 = [...RtoRotvec(R0), ...scl(h3, lam)];
  if (!x0.every(Number.isFinite)) return null;
  const res = (_s, x) => {
    const R = rotvecToR(x.slice(0, 3)), out = new Float64Array(2 * n);
    for (let k = 0; k < n; k++) {
      const c = add(mv(R, obj[k]), [x[3], x[4], x[5]]);
      out[2 * k] = (c[0] / c[2] - nrm[k][0]) * f; out[2 * k + 1] = (c[1] / c[2] - nrm[k][1]) * f;
    }
    return out;
  };
  let r;
  try { r = lm({ nS: 0, s0: [], blocks: [{ n: 6, x0, res }], fs: 1e6, maxIt: 30 }); } catch (_) { return null; }
  const x = Array.from(r.xs[0]);
  if (!x.every(Number.isFinite) || x[5] <= 0) return null;
  const R = rotvecToR(x.slice(0, 3)), t = x.slice(3, 6);
  let e = 0;
  for (let k = 0; k < n; k++) { const q = projectPx(obj[k], R, t, cam.K, cam.dist); e += (q[0] - img[k][0]) ** 2 + (q[1] - img[k][1]) ** 2; }
  return { R, t, err: Math.sqrt(e / n) };
}

// ---------- 三角測量 ----------
function smallestEigvec4(M) { // 対称 4×4、ヤコビ法
  const A = M.map((r) => r.slice()), V = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) off += A[p][q] * A[p][q];
    if (off < 1e-30) break;
    for (let p = 0; p < 4; p++) for (let q = p + 1; q < 4; q++) {
      if (Math.abs(A[p][q]) < 1e-300) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 4; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
      for (let k = 0; k < 4; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
      for (let k = 0; k < 4; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
    }
  }
  let m = 0; for (let i = 1; i < 4; i++) if (A[i][i] < A[m][m]) m = i;
  return [V[0][m], V[1][m], V[2][m], V[3][m]];
}
export function triangulate(seq, f, thr = 12) {
  const F = seq.Rs.length, X = [];
  for (let j = 0; j < 21; j++) {
    let use = []; for (let i = 0; i < F; i++) if (seq.w[i][j] > 0 && Number.isFinite(seq.obs[i][j][0]) && Number.isFinite(seq.obs[i][j][1])) use.push(i);
    let Xj = null;
    for (let it = 0; it < 3 && use.length >= 3; it++) {
      const M = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
      for (const i of use) {
        const R = seq.Rs[i], t = seq.ts[i], P = [[R[0], R[1], R[2], t[0]], [R[3], R[4], R[5], t[1]], [R[6], R[7], R[8], t[2]]];
        const [x, y] = seq.obs[i][j];
        for (const row of [P[2].map((v, k) => x * v - P[0][k]), P[2].map((v, k) => y * v - P[1][k])])
          for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) M[a][b] += row[a] * row[b];
      }
      const h = smallestEigvec4(M);
      Xj = [h[0] / h[3], h[1] / h[3], h[2] / h[3]];
      const nu = [];
      for (let i = 0; i < F; i++) {
        if (!(seq.w[i][j] > 0)) continue;
        const c = add(mv(seq.Rs[i], Xj), seq.ts[i]);
        const e = Math.hypot(c[0] / c[2] - seq.obs[i][j][0], c[1] / c[2] - seq.obs[i][j][1]) * f;
        if (e < thr) nu.push(i);
      }
      if (nu.length === use.length) break;
      use = nu;
    }
    if (!Xj || !Xj.every(Number.isFinite)) throw new Error(`${seq.name || ""}：三角測量できない点があります（${j} 番の点。手が写っているコマが少なすぎます）`);
    X.push(Xj);
  }
  return X;
}

// ---------- 当てはめ（ブロック構造のレーベンバーグ・マーカート法、soft-L1） ----------
function cholSolve(A, b, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = A[i * n + j];
    for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
    if (i === j) { if (s <= 0) return null; L[i * n + i] = Math.sqrt(s); } else L[i * n + j] = s / L[j * n + j];
  }
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
  return x;
}

// blocks: [{n, x0, res(shared, local) → Float64Array, lo?, hi?}]、nS：共通の変数の数
export function lm({ nS, s0, blocks, fs = 3, maxIt = 100 }) {
  let s = Float64Array.from(s0), xs = blocks.map((b) => Float64Array.from(b.x0));
  const nTot = nS + blocks.reduce((a, b) => a + b.n, 0);
  const offs = []; { let o = nS; for (const b of blocks) { offs.push(o); o += b.n; } }
  const rho = (r) => 2 * fs * fs * (Math.sqrt(1 + (r / fs) ** 2) - 1);
  const evalAll = (s, xs) => blocks.map((b, k) => b.res(s, xs[k]));
  const costOf = (R) => R.reduce((a, r) => { let c = 0; for (const v of r) c += rho(v); return a + c; }, 0);
  const finite = (R) => R.every((r) => r.every(Number.isFinite));
  const clamp = (b, x) => { if (b.lo) for (let i = 0; i < b.n; i++) x[i] = Math.min(b.hi[i], Math.max(b.lo[i], x[i])); return x; };
  let R = evalAll(s, xs), cost = costOf(R), lam = 1e-3;
  if (!finite(R)) throw new Error("当てはめの初期値に計算できない値（NaN）が含まれています");
  for (let it = 0; it < maxIt; it++) {
    const N = new Float64Array(nTot * nTot), g = new Float64Array(nTot);
    // 共通の変数のヤコビアン（全ブロック）
    const Js = blocks.map((b, k) => Array.from({ length: nS }, () => null));
    for (let j = 0; j < nS; j++) {
      const h = 1e-5 * (1 + Math.abs(s[j])), sp = Float64Array.from(s); sp[j] += h;
      blocks.forEach((b, k) => { const r2 = b.res(sp, xs[k]); const col = new Float64Array(r2.length); for (let i = 0; i < r2.length; i++) col[i] = (r2[i] - R[k][i]) / h; Js[k][j] = col; });
    }
    blocks.forEach((b, k) => {
      const r = R[k], m = r.length, W = new Float64Array(m);
      for (let i = 0; i < m; i++) W[i] = 1 / Math.sqrt(1 + (r[i] / fs) ** 2);
      const Jl = [];
      for (let j = 0; j < b.n; j++) {
        const h = 1e-5 * (1 + Math.abs(xs[k][j])), xp = Float64Array.from(xs[k]); xp[j] += h;
        const r2 = b.res(s, xp), col = new Float64Array(m);
        for (let i = 0; i < m; i++) col[i] = (r2[i] - r[i]) / h;
        Jl.push(col);
      }
      const cols = [...Js[k], ...Jl], idx = [...Array(nS).keys()].concat(Array.from({ length: b.n }, (_, j) => offs[k] + j));
      for (let a = 0; a < cols.length; a++) {
        const ca = cols[a], ia = idx[a];
        let ga = 0; for (let i = 0; i < m; i++) ga += ca[i] * W[i] * r[i];
        g[ia] += ga;
        for (let c = a; c < cols.length; c++) {
          const cc = cols[c]; let v = 0;
          for (let i = 0; i < m; i++) v += ca[i] * W[i] * cc[i];
          N[ia * nTot + idx[c]] += v; if (c !== a) N[idx[c] * nTot + ia] += v;
        }
      }
    });
    let improved = false;
    for (let tries = 0; tries < 10; tries++) {
      const A = Float64Array.from(N);
      for (let i = 0; i < nTot; i++) A[i * nTot + i] += lam * Math.max(N[i * nTot + i], 1e-9);
      const d = cholSolve(A, g.map((v) => -v), nTot);
      if (!d) { lam *= 10; continue; }
      const s2 = Float64Array.from(s); for (let j = 0; j < nS; j++) s2[j] += d[j];
      const xs2 = blocks.map((b, k) => { const x = Float64Array.from(xs[k]); for (let j = 0; j < b.n; j++) x[j] += d[offs[k] + j]; return clamp(b, x); });
      const R2 = evalAll(s2, xs2), c2 = finite(R2) ? costOf(R2) : Infinity;
      if (c2 < cost) {
        const rel = (cost - c2) / cost;
        s = s2; xs = xs2; R = R2; cost = c2; lam = Math.max(lam / 3, 1e-9); improved = true;
        if (rel < 1e-10) it = maxIt;
        break;
      }
      lam *= 4;
    }
    if (!improved) break;
  }
  return { s, xs, R, cost };
}

function resCapture(Xw, seq, f, frames) {
  const out = new Float64Array(frames.length * 42);
  let o = 0;
  for (const i of frames) {
    const R = seq.Rs[i], t = seq.ts[i], ob = seq.obs[i], w = seq.w[i];
    for (let j = 0; j < 21; j++) {
      const c = add(mv(R, Xw[j]), t);
      out[o++] = (c[0] / c[2] - ob[j][0]) * w[j] * f;
      out[o++] = (c[1] / c[2] - ob[j][1]) * w[j] * f;
    }
  }
  return out;
}
const evenly = (n, k) => n <= k ? [...Array(n).keys()] : Array.from({ length: k }, (_, i) => Math.round(i * (n - 1) / (k - 1)));
const robustErr = (r, w) => { const e = []; for (let i = 0; i < r.length / 2; i++) if (w[i] > 0) e.push(r[2 * i] ** 2 + r[2 * i + 1] ** 2); return Math.sqrt(median(e)); };

export function fitStatic(caps, hand, f, { maxFrames = 40, onProgress } = {}) {
  const Ps = [], init = [];
  for (const c of caps) {
    const X = triangulate(c, f);
    const r = initFromPoints(X, c.dorsal, hand, false);
    if (![...r.pose, ...r.ang].every(Number.isFinite)) throw new Error(`${c.name}：初期値を計算できませんでした`);
    r.ang = r.ang.map((v, i) => Math.min(HI[i] - 1e-3, Math.max(LO[i] + 1e-3, v)));  // 関節の範囲に収める
    // 三角測量の点そのものの再投影誤差（骨格を当てはめる前の、データ自体のずれ）
    const tri = []; c.frames0 = c.Rs.map((_, i) => i);
    c.Rs.forEach((Rm, i) => X.forEach((Xj, j) => { if (!(c.w[i][j] > 0)) return; const q = add(mv(Rm, Xj), c.ts[i]); tri.push(Math.hypot(q[0] / q[2] - c.obs[i][j][0], q[1] / q[2] - c.obs[i][j][1]) * f); }));
    c.tri_err_px = median(tri);
    Ps.push(r.P); init.push([...r.pose, ...r.ang]);
    c.frames = evenly(c.Rs.length, maxFrames);
  }
  const s0 = sharedFromPoints(Ps);
  const lo = [...Array(6).fill(-Infinity), ...LO], hi = [...Array(6).fill(Infinity), ...HI];
  const PRIOR_W = 20;  // 事前の条件 1σ を、手の点の誤差の何 px 分とみなすか
  const blocks = caps.map((c, k) => ({
    n: N_LOCAL, x0: init[k], lo, hi,
    res: (s, x) => {
      const r = resCapture(toWorld(s, x.slice(0, 6), x.slice(6), hand), c, f, c.frames);
      const extra = [];
      if (c.dorsalSigma) { // 手の甲の向き（掌座標系の z 軸 ＝ 回転行列の 3 列目）
        const R = rotvecToR(x.slice(0, 3)), z = [R[2], R[5], R[8]];
        for (let i = 0; i < 3; i++) extra.push((z[i] - c.dorsal[i]) / c.dorsalSigma * PRIOR_W);
      }
      if (c.flatSigma) for (let k2 = 0; k2 < 4; k2++) for (let j = 1; j < 4; j++) extra.push(x[6 + 4 * k2 + j] / c.flatSigma * PRIOR_W / 2);
      if (!extra.length) return r;
      const out = new Float64Array(r.length + extra.length); out.set(r); out.set(extra, r.length); return out;
    },
  }));
  onProgress && onProgress("骨格を当てはめています");
  const r = lm({ nS: N_SHARED, s0, blocks, fs: 3, maxIt: 60 });
  const errs = caps.map((c, k) => robustErr(r.R[k].subarray(0, c.frames.length * 42), c.frames.flatMap((i) => c.w[i])));
  return { shared: Array.from(r.s), poses: r.xs.map((x) => Array.from(x.slice(0, 6))), angs: r.xs.map((x) => Array.from(x.slice(6))), errs };
}

const LO = [...Array(4).fill([-35, -60, -20, -30]).flat(), -180, -90, -60, -60].map((v) => v * D2R);
const HI = [...Array(4).fill([35, 120, 130, 100]).flat(), 180, 90, 100, 110].map((v) => v * D2R);

const ABD_W = 3, WRIST_W_DYN = 0.2;  // 外転の事前条件 1σ を何 px 分とみなすか
export function fitDynamic(seq, shared, hand, f, pose0, ang0, { sigR = 12, sigT = 15, poses } = {}) {
  const F = seq.Rs.length, angs = [], errs = [];
  const sr = sigR * D2R, st = sigT;
  let x = [...pose0, ...ang0.map((v, i) => Math.min(HI[i] - 1e-3, Math.max(LO[i] + 1e-3, v)))];
  const lo = [...Array(6).fill(-Infinity), ...LO], hi = [...Array(6).fill(Infinity), ...HI];
  for (let i = 0; i < F; i++) {
    if (seq.w[i].filter((v) => v > 0).length < 12) { angs.push(null); errs.push(NaN); continue; }
    const res = (_s, v) => {
      const r = resCapture(toWorld(shared, v.slice(0, 6), v.slice(6), hand), seq, f, [i]);
      const out = new Float64Array(r.length + 14); out.set(r);
      // DIP は PIP と連動して曲がる（腱の構造上、PIP を伸ばしたまま DIP だけを大きく曲げることはできない）。
      // DIP が PIP より 25° 以上大きい解は、指先が隠れたコマの見かけの解なので罰する
      for (let k = 0; k < 4; k++) out[r.length + 10 + k] = Math.max(0, v[6 + 4 * k + 3] - v[6 + 4 * k + 2] - 25 * D2R) / (5 * D2R) * ABD_W;
      for (let k = 0; k < 3; k++) out[r.length + k] = (v[k] - pose0[k]) / sr;
      for (let k = 3; k < 6; k++) out[r.length + k] = (v[k] - pose0[k]) / st;
      // 指の開き（外転）は構えの値に緩く寄せる（σ 15°）。真横からの撮影では奥行き方向になり、画像だけでは決まらない
      for (let k = 0; k < 4; k++) out[r.length + 6 + k] = (v[6 + 4 * k] - ang0[4 * k]) / (15 * D2R) * ABD_W;
      return out;
    };
    // 前のコマの解から始めると、一度おかしな解に入ったまま抜け出せないことがある。
    // 構えの関節角から始めた解とも比べ、合い方（事前条件込み）の良い方を採る
    const xRest = [...x.slice(0, 6), ...ang0.map((v, j) => Math.min(HI[j] - 1e-3, Math.max(LO[j] + 1e-3, v)))];
    let r = null, bestC = Infinity;
    for (const x0 of [x, xRest]) {
      const ri = lm({ nS: 0, s0: [], blocks: [{ n: N_LOCAL, x0, res, lo, hi }], fs: 3, maxIt: 40 });
      const c = ri.R[0].reduce((a, v) => a + Math.log1p(v * v / 9), 0);
      if (c < bestC) { bestC = c; r = ri; }
    }
    x = Array.from(r.xs[0]);
    angs.push(x.slice(6));
    if (poses) poses.push(x.slice(0, 6));
    errs.push(robustErr(r.R[0].subarray(0, 42), seq.w[i]));
  }
  return { angs, errs };
}

// ---------- 全体 ----------
const STEP_LABEL = { s1a: "1a", s1b: "1b", s2a: "2a", s2b: "2b", s2p: "2p", s3s: "3s", s3o: "3o" };
function warnings(names, caps, st, restDiff, rest, orient) {
  const w = [];
  for (const [s, o] of Object.entries(orient)) {
    if (o.flipped) w.push(`${STEP_LABEL[s]}：手の向きが手順と逆のようです（${s === "s2p" ? "手の甲が上" : "掌が上"}）。この向きとして計算しましたが、手順どおりに撮り直すと確実です`);
    if (o.mirrored) w.push(`${STEP_LABEL[s]}：手の左右を取り違えたコマを ${o.mirrored} 個除いた`);
  }
  names.forEach((s) => { if (caps[s].outlier_dropped) w.push(`${STEP_LABEL[s]}：ほかと大きく食い違うコマを ${caps[s].outlier_dropped} 個除いた`); });
  names.forEach((s, k) => {
    if (caps[s].tri_err_px > 10) w.push(`${STEP_LABEL[s]}：撮影データのずれが大きい（三角測量の誤差 ${caps[s].tri_err_px.toFixed(1)} px。目安は 5 px 以下）。手を動かさずに撮り直す`);
    if (caps[s].dropped_nan) w.push(`${s}：計算できないコマを ${caps[s].dropped_nan} 個除いた`);
  });
  if (restDiff != null && restDiff > 15) w.push(`構えの2回（2a・2b）の角度の差が ${restDiff.toFixed(0)}° と大きい。どちらかの撮影データがずれている`);
  const atBound = [];
  rest.forEach((v, i) => { if (Math.abs(v - LO[i]) < 0.02 || Math.abs(v - HI[i]) < 0.02) atBound.push(i); });
  if (atBound.length) w.push(`脱力姿勢の ${atBound.length} 個の角度が関節の範囲の端に張り付いている（当てはめがうまくいっていない）`);
  return w;
}
const deg = (a) => a.map((v) => Math.round(v * R2D * 10) / 10);
const r1 = (v) => Math.round(v * 10) / 10;
function medfilt(rows, k = 3) {
  const h = (k - 1) >> 1;
  return rows.map((_, i) => rows[0].map((__, c) => median(rows.slice(Math.max(0, i - h), Math.min(rows.length, i + h + 1)).map((r) => r[c]))));
}

// caps：撮影の名前 → {Rs（行優先 9 要素）, ts, obs（正規化座標 F×21×2）, w（F×21）, frames_total, board_seen}
// ---------- 手の左右の取り違えの検出 ----------
// 画像（正規化座標、y は下向き）で、手首→人差し指の付け根 と 手首→小指の付け根 の外積の符号。
// 右手を手の甲側から見ると +、掌側から見ると −（左手は逆）。カメラは常に手より上から見ている。
const chir = (ob) => Math.sign((ob[5][0] - ob[0][0]) * (ob[17][1] - ob[0][1]) - (ob[5][1] - ob[0][1]) * (ob[17][0] - ob[0][0]));
function keepFrames(q, keep) {
  return { ...q, Rs: keep.map((i) => q.Rs[i]), ts: keep.map((i) => q.ts[i]), obs: keep.map((i) => q.obs[i]), w: keep.map((i) => q.w[i]) };
}
// 手順で決まる手の甲の向き（dorsalUp）から、正しい並び順を決め、合わないコマを除く。
// 大半のコマが合わないときは、手順と逆向きで撮られたとみなす。
function filterMirrored(q, dorsalUp, hand) {
  const handSign = hand === "right" ? 1 : -1;
  const sg = q.obs.map(chir);
  let expect = (dorsalUp ? 1 : -1) * handSign;
  const match = sg.filter((v) => v === expect).length;
  let flipped = false;
  if (match < 0.4 * sg.length) { expect = -expect; flipped = true; }
  const keep = sg.map((v, i) => (v === expect ? i : -1)).filter((i) => i >= 0);
  return { q: { ...keepFrames(q, keep), mirrored_dropped: sg.length - keep.length, orientation_flipped: flipped }, dorsalUp: flipped ? !dorsalUp : dorsalUp };
}
// 動きの撮影の掌の位置と向きを、コマごとに手首と 4 本の MCP（ほぼ一つの面に乗る 5 点）から直接求める。
// 構え（紙の上）の姿勢から当てはめを始めると、台の上の手では別の解に落ちることがあるため（2026-12-05、3o で発生）
function palmPosesDirect(q, shared, hand, f, ang0) {
  const P = toWorld(shared, [0, 0, 0, 0, 0, 0], ang0, hand), idx = [0, 5, 9, 13, 17];
  const obj = idx.map((j) => P[j]), cam = { K: [f, 0, 0, 0, f, 0, 0, 0, 1], dist: [0, 0, 0, 0, 0] };
  const out = [];
  q.Rs.forEach((Rb, i) => {
    if (idx.some((j) => !(q.w[i][j] > 0))) return;
    const p = planarPose(obj, idx.map((j) => [q.obs[i][j][0] * f, q.obs[i][j][1] * f]), cam, 5);
    if (!p || p.err > 15) return;
    // 掌 → カメラ（p）と 紙 → カメラ（Rb, tb）から 掌 → 紙
    const RbT = [Rb[0], Rb[3], Rb[6], Rb[1], Rb[4], Rb[7], Rb[2], Rb[5], Rb[8]];
    const R = [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => RbT[3 * r] * p.R[c] + RbT[3 * r + 1] * p.R[3 + c] + RbT[3 * r + 2] * p.R[6 + c]));
    const t = mv(RbT, sub(p.t, q.ts[i]));
    out.push([...RtoRotvec(R), ...t]);
  });
  return out;
}

// 動きの撮影の左右の取り違え：構えの手の形から、各コマで見えるはずの「手首→人差し指 MCP」「手首→小指 MCP」の
// 並び順を予測して比べる。真横に近い向き（三角形がつぶれて見える）のコマは並び順が当てにならないので除かない
function filterMirroredDyn(q, shared, pose0, ang0, hand) {
  const Xw = toWorld(shared, pose0, ang0, hand);
  const keep = [];
  q.Rs.forEach((R, i) => {
    const pr = [0, 5, 17].map((j) => { const c = add(mv(R, Xw[j]), q.ts[i]); return [c[0] / c[2], c[1] / c[2]]; });
    const a = [pr[1][0] - pr[0][0], pr[1][1] - pr[0][1]], b = [pr[2][0] - pr[0][0], pr[2][1] - pr[0][1]];
    const sinA = (a[0] * b[1] - a[1] * b[0]) / (Math.hypot(...a) * Math.hypot(...b) || 1e-12);
    if (Math.abs(sinA) < 0.25 || chir(q.obs[i]) === Math.sign(sinA)) keep.push(i);
  });
  return { ...keepFrames(q, keep), mirrored_dropped: q.Rs.length - keep.length };
}
// 三角測量の後、ほかのコマと大きく食い違うコマを除く
function pruneFrames(q, f) {
  const X = triangulate(q, f);
  const fe = q.Rs.map((R, i) => median(X.map((Xj, j) => { const c = add(mv(R, Xj), q.ts[i]); return Math.hypot(c[0] / c[2] - q.obs[i][j][0], c[1] / c[2] - q.obs[i][j][1]) * f; })));
  const thr = Math.max(15, 2.5 * median(fe));
  const keep = fe.map((e, i) => (e <= thr ? i : -1)).filter((i) => i >= 0);
  return { ...keepFrames(q, keep), outlier_dropped: q.Rs.length - keep.length, tri_err_before_prune: median(fe) };
}

// 計算できない値（NaN・無限大）を含むコマを除く
function sanitize(q) {
  const ok = (i) => q.Rs[i].every(Number.isFinite) && q.ts[i].every(Number.isFinite) && q.obs[i].every((o) => Number.isFinite(o[0]) && Number.isFinite(o[1]));
  const keep = q.Rs.map((_, i) => i).filter(ok);
  return { ...q, Rs: keep.map((i) => q.Rs[i]), ts: keep.map((i) => q.ts[i]), obs: keep.map((i) => q.obs[i]), w: keep.map((i) => q.w[i]), dropped_nan: q.Rs.length - keep.length };
}

export function solveFromSequences(hand, caps, dyn, cam, { onProgress } = {}) {
  const f = cam.K[0];
  caps = Object.fromEntries(Object.entries(caps).map(([k, q]) => [k, sanitize(q)]));
  dyn = Object.fromEntries(Object.entries(dyn).map(([k, q]) => [k, sanitize(q)]));
  const names = STATIC.filter((s) => caps[s]);
  // 撮影の手順から分かっていること：1a・1b は掌を紙に平らに置く（手の甲が真上）、2p は手の甲を紙に置く（真下）、
  // 2a・2b は紙の上で力を抜いた構え（手首と指先が紙に触れ、掌は浮く）。1a は指をまっすぐ伸ばす。
  const PRIOR = { s1a: [true, 10, 20], s1b: [true, 10, 0], s2a: [true, 25, 0], s2b: [true, 25, 0], s2p: [false, 10, 0] };  // [手の甲が上か, σ(°), 指まっすぐ σ(°)]
  const orient = {};
  for (const s of names) {
    const r = filterMirrored(caps[s], PRIOR[s][0], hand);
    orient[s] = { flipped: r.q.orientation_flipped, mirrored: r.q.mirrored_dropped };
    caps[s] = pruneFrames(Object.assign(r.q, { name: s }), f);
    caps[s].dorsalUp = r.dorsalUp;
  }
  for (const s of names) if (caps[s].Rs.length < 8) throw new Error(`${s}：取り違えや食い違いを除くと、使えるコマが足りません（${caps[s].Rs.length} コマ）。撮り直してください`);
  const list = names.map((s) => Object.assign(caps[s], { name: s, dorsal: caps[s].dorsalUp ? UP : [0, 0, 1], dorsalSigma: PRIOR[s][1] * D2R,
    flatSigma: caps[s].dorsalUp === PRIOR[s][0] ? PRIOR[s][2] * D2R : 0 }));
  for (const s of names) if (caps[s].Rs.length < 8) throw new Error(`${s}：使えるコマが足りません（${caps[s].Rs.length} コマ）`);
  const st = fitStatic(list, hand, f, { onProgress });
  const A = Object.fromEntries(names.map((s, k) => [s, st.angs[k]]));
  const P = Object.fromEntries(names.map((s, k) => [s, st.poses[k]]));
  const restKeys = ["s2a", "s2b"].filter((s) => A[s]);
  const avg = (arrs) => arrs[0].map((_, i) => arrs.reduce((a, x) => a + x[i], 0) / arrs.length);
  const rest = avg(restKeys.map((s) => A[s])), pose0 = avg(restKeys.map((s) => P[s]));
  const restDiff = restKeys.length === 2 ? Math.max(...A.s2a.map((v, i) => Math.abs(v - A.s2b[i]))) * R2D : null;

  const dynA = [], dynQ = {}, dynRaw = {}, dynPose = {};
  for (const s of DYNAMIC) {
    if (!dyn[s]) continue;
    onProgress && onProgress(`${s}：コマごとに関節角を当てはめています`);
    let dq = dyn[s];
    if (dq.Rs.length > 150) dq = { ...keepFrames(dq, evenly(dq.Rs.length, 150)), frames_total: dq.frames_total, board_seen: dq.board_seen };  // 計算を軽くする
    // 手首の点は前腕側にあり、台に載せると手首の曲がりで掌に対して動く。動きの撮影では重みを下げる
    dq = { ...dq, w: dq.w.map((w) => w.map((v, j) => (j === 0 ? v * WRIST_W_DYN : v))) };
    // 台の上の掌の位置と向きの初期値：コマごとに直接求めた値の中央値（求まらなければ構えの値）
    // 5 点がほぼ一つの面に乗るので、裏返った解（手の甲が下）も出る。手の甲が上を向く解だけを使う
    const directAll = palmPosesDirect(dq, st.shared, hand, f, rest);
    const direct = directAll.filter((v) => rotvecToR(v.slice(0, 3))[8] < -0.3);
    const medPose = (L) => (L.length >= 5 ? pose0.map((_, i) => median(L.map((q) => q[i]))) : null);
    const cands = [pose0, medPose(direct), medPose(directAll)];
    // 初期値の候補（構えの姿勢、直接求めた姿勢）から、先頭の当てはめの誤差が小さい方を選ぶ
    const headQ = keepFrames(dq, evenly(dq.Rs.length, Math.min(dq.Rs.length, 12)));
    let poseInit = pose0, bestE = Infinity;
    for (const cand of cands.filter(Boolean)) {
      const r0 = fitDynamic(headQ, st.shared, hand, f, cand, rest, { sigR: 60, sigT: 200 });
      const e0 = median(r0.errs.filter(Number.isFinite));
      if (e0 < bestE) { bestE = e0; poseInit = cand; }
    }
    const fm = filterMirroredDyn(dq, st.shared, poseInit, rest, hand);
    dyn[s] = Object.assign(fm, { frames_total: dyn[s].frames_total, board_seen: dyn[s].board_seen });
    orient[s] = { flipped: false, mirrored: fm.mirrored_dropped };
    // 動きの撮影は台座の上で行うので、掌の位置は構え（紙の上）と違う。最初のコマを緩い条件で当てはめて求め直す
    const head = keepFrames(dyn[s], evenly(dyn[s].Rs.length, Math.min(dyn[s].Rs.length, 12)));
    const ps = [];
    fitDynamic(head, st.shared, hand, f, poseInit, rest, { sigR: 60, sigT: 200, poses: ps });
    const pose0d = ps.length ? pose0.map((_, i) => median(ps.map((q) => q[i]))) : poseInit;
    dynPose[s] = pose0d;
    const r = fitDynamic(dyn[s], st.shared, hand, f, pose0d, rest);
    // 当てはめの誤差が大きいコマ（中央値の 3 倍かつ 8 px 超）は可動域に使わない
    const eMed = median(r.errs.filter(Number.isFinite)), eLim = Math.max(8, 3 * eMed);
    // 親指が指に重なって写るコマでは、その指の点の位置が当てにならない（隠れた指を検出器が推測で置く）。
    // 画像上で親指の先の 3 点が、その指の PIP・DIP・指先の近く（手首〜中指 MCP の長さの 15% 以内）にあれば、その指の角度は可動域に使わない
    const occl = (ob) => {
      const sc = Math.hypot(ob[9][0] - ob[0][0], ob[9][1] - ob[0][1]) * 0.15;
      return [0, 1, 2, 3].map((k) => [2, 3, 4].some((a) => [6, 7, 8].some((b) => {
        const pa = ob[a], pb = ob[b + 4 * k]; return Math.hypot(pa[0] - pb[0], pa[1] - pb[1]) < sc;
      })));
    };
    const good = [];
    r.angs.forEach((a, i) => {
      if (!a || !(r.errs[i] <= eLim)) return;
      const oc = occl(dyn[s].obs[i]), row = Array.from(a);
      oc.forEach((o, k) => { if (o) for (let j = 0; j < 4; j++) row[4 * k + j] = NaN; });
      good.push(row);
    });
    if (good.length) { const m = medfilt(good); m.cap = s; dynA.push(m); }
    dynRaw[s] = r.angs.map((a, i) => (a ? { e: Math.round(r.errs[i] * 10) / 10, a: deg(a) } : null));
    const e = r.errs.filter(Number.isFinite);
    dynQ[s] = { frames_total: dyn[s].frames_total, frames_used: dyn[s].Rs.length, board_seen: r1(dyn[s].board_seen * 1000) / 1000, fit_err_px: e.length ? Math.round(median(e) * 100) / 100 : null };
  }
  const { mcp, L, cmc, LT } = unpackShared(st.shared);
  const all = dynA.length ? dynA.flat() : names.map((s) => A[s]);  // 可動域は範囲の制限がある動きの撮影から
  // 指の開き（外転）は、真横から（3s）では奥行き方向になって決まらないので、3o があれば 3o だけから取る
  const ABD_IDX = new Set([0, 4, 8, 12]), abdSrc = dynA.filter((m) => m.cap === "s3o").flat();
  const src = (i) => (ABD_IDX.has(i) && abdSrc.length ? abdSrc : all);
  const fin = (i) => src(i).map((a) => a[i]).filter(Number.isFinite);
  const lo = all[0].map((_, i) => Math.min(...fin(i))), hi = all[0].map((_, i) => Math.max(...fin(i)));
  const romNotes = [];
  if (dynA.length) {
    const maxMcp = Math.max(...[1, 5, 9, 13].map((i) => hi[i])) * R2D, maxPip = Math.max(...[2, 6, 10, 14].map((i) => hi[i])) * R2D;
    if (maxMcp < 70 || maxPip < 80) romNotes.push(`動きの撮影で、強く握った形が捉えられていない（MCP の最大 ${maxMcp.toFixed(0)}°、PIP の最大 ${maxPip.toFixed(0)}°。握りこぶしでは指が隠れ、手の検出が追いつかないことが多い）。曲げる側の可動域の上限は小さめに出ている可能性がある`);
    const nb = [...ABD_IDX].filter((i) => Math.abs(lo[i] - LO[i]) < 0.02 || Math.abs(hi[i] - HI[i]) < 0.02).length;
    if (nb) romNotes.push(`指の開き（外転）の可動域が ${nb} 本の指で上限・下限（±35°）に達している。当てはめが不安定な可能性がある`);
    // 曲げ伸ばしの関節が、当てはめの範囲の端に達したもの（その値は当てはめの範囲で決まっており、測れていない）
    const JN = ["MCP", "PIP", "DIP"], FN = ["人差し指", "中指", "薬指", "小指"], hit = [];
    for (let k = 0; k < 4; k++) for (let j = 1; j < 4; j++) {
      const i = 4 * k + j;
      if (Math.abs(lo[i] - LO[i]) < 0.02) hit.push(`${FN[k]}の ${JN[j - 1]} の下限`);
      if (Math.abs(hi[i] - HI[i]) < 0.02) hit.push(`${FN[k]}の ${JN[j - 1]} の上限`);
    }
    if (hit.length) romNotes.push(`可動域が当てはめの範囲の端に達している（${hit.join("、")}）。その値は測れておらず、範囲の端の値になっている`);
    // PIP の最大屈曲は一般に 100〜110° 程度。大きく超えるときは知らせる
    const bigPip = [0, 1, 2, 3].filter((k) => hi[4 * k + 2] * R2D > 115).map((k) => `${FN[k]} ${(hi[4 * k + 2] * R2D).toFixed(0)}°`);
    if (bigPip.length) romNotes.push(`PIP の最大屈曲が一般的な値（100〜110°程度）より大きい（${bigPip.join("、")}）。指先が隠れたコマで大きめに出ている可能性がある`);
  }
  const fingers = {};
  FINGERS.forEach((fn, k) => {
    const d = {
      mcp_position_mm: mcp[k].map(r1), segment_lengths_mm: L[k].map(r1),
      rest_deg: Object.fromEntries(["abduction", "mcp", "pip", "dip"].map((j, i) => [j, deg([rest[4 * k + i]])[0]])),
    };
    if (dynA.length) {
      d.rom_deg = Object.fromEntries(["abduction", "mcp", "pip", "dip"].map((j, i) => [j, [r1(lo[4 * k + i] * R2D), r1(hi[4 * k + i] * R2D)]]));
      const flat = dynA.flat();
      const pr = flat.filter((a) => a[4 * k + 2] > 10 * D2R);
      d.dip_pip_ratio = pr.length > 5 ? Math.round(pr.reduce((a, x) => a + x[4 * k + 2] * x[4 * k + 3], 0) / pr.reduce((a, x) => a + x[4 * k + 2] ** 2, 0) * 1000) / 1000 : null;
    }
    fingers[fn] = d;
  });
  const thumb = { cmc_position_mm: cmc.map(r1), segment_lengths_mm: LT.map(r1), rest_deg: Object.fromEntries(["yaw", "pitch", "mcp", "ip"].map((j, i) => [j, deg([rest[16 + i]])[0]])), note: "親指は試作の簡略モデル（中手骨の向き＋MCP・IP の屈曲）" };
  if (dynA.length) thumb.rom_deg = Object.fromEntries(["yaw", "pitch", "mcp", "ip"].map((j, i) => [j, [r1(lo[16 + i] * R2D), r1(hi[16 + i] * R2D)]]));
  return {
    app: "handcap-web", algorithm_version: ALGO_VERSION, sheet: SHEET,
    parameters: { hand, frame: "掌座標系（原点は手首の点、x 指先、y 人差し指→小指、z 手の甲。mm）", fingers, thumb, finger_thickness_mm: null, palm_heel_mm: null },
    quality: {
      warnings: [...warnings(names, caps, st, restDiff, rest, orient), ...romNotes],
      orientation: orient,
      camera: { f_px: r1(f), calib_rms_px: cam.rms != null ? Math.round(cam.rms * 1000) / 1000 : null, calib_frames: cam.frames ?? null },
      static: Object.fromEntries(names.map((s, k) => [s, { frames_total: caps[s].frames_total, frames_used: caps[s].Rs.length, mirrored_dropped: orient[s].mirrored, outlier_dropped: caps[s].outlier_dropped, board_seen: Math.round(caps[s].board_seen * 1000) / 1000, triangulation_err_px: Math.round(caps[s].tri_err_px * 100) / 100, fit_err_px: Math.round(st.errs[k] * 100) / 100 }])),
      dynamic: dynQ,
      rest_repeatability_max_deg: restDiff == null ? null : r1(restDiff),
    },
    intermediate: { camera: { K: cam.K, dist: cam.dist }, shared: st.shared, static_poses: P, static_angles_rad: A, dynamic_angles_deg: dynRaw, dynamic_poses: dynPose },
  };
}
