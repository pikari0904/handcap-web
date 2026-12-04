// handcap ウェブアプリ：撮影 → マーカーと手の点の取り出し → 校正 → 骨格の当てはめ → パラメータ
import * as core from "./core.js";

const MP_VER = "0.10.14";
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}`;
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const MAX_SIDE = 1280;

const STEPS = [
  { id: "s1a", name: "1a 骨格：指を伸ばす", fps: 8, ins: "掌を下にして紙の中央に手を置き、指を軽くそろえて伸ばす。手は動かさず、スマホを 30〜40 cm 離して手の周りを左から右へ半周させる（約20秒）。高さを上げ下げしながら回る。" },
  { id: "s1b", name: "1b 骨格：指で山を作る", fps: 8, ins: "掌と指の付け根は紙につけたまま、指を曲げて指先も紙につける。1a と同じように半周させる。" },
  { id: "s2a", name: "2a 構え（1回目）", fps: 8, ins: "紙の中央に手を置き、力を抜く（手首と指先が紙に触れ、掌は自然に浮く）。手を動かさず、半周させる。" },
  { id: "s2b", name: "2b 構え（2回目）", fps: 8, ins: "一度手を離し、もう一度 2a と同じように置いて、半周させる。" },
  { id: "s2p", name: "2p 掌側", fps: 8, ins: "掌を上に向け、手の甲を紙の中央に置く。前腕と手をまっすぐにして、半周させる。" },
  { id: "s3s", name: "3s 動き：横から", fps: 10, ins: "掌の付け根を牛乳パック（または掌の置き場）の上に載せ、指を紙の上に出す。スマホを手の横の低い位置（見下ろす角度 20〜30°）に構える。紙の図柄が画面に入っていること。握る → 開く → 鉤爪 → テーブル → 指の開閉 → 親指で円、を各2〜3回ゆっくり。いちばん曲げた・伸ばしたところで少し止まる。" },
  { id: "s3o", name: "3o 動き：斜め上から", fps: 10, ins: "同じく、指先側の斜め前から見下ろす（30〜60°）。反対の手で持ち、肘を机につく。3s と同じ動き。" },
];

const S = { hand: "right", data: { right: {}, left: {} }, result: { right: null, left: null } };
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let cv = null, landmarker = null, mpTs = 0, detector = null;

// ---------- 保存（この端末のブラウザの中だけ） ----------
function save() { try { localStorage.setItem("handcap.v1", JSON.stringify({ data: S.data, hand: S.hand })); } catch (_) { } }
function load() { try { const v = JSON.parse(localStorage.getItem("handcap.v1")); if (v) { S.data = v.data; S.hand = v.hand; } } catch (_) { } }

// ---------- ライブラリ ----------
function status(id, text, ok) { const el = $(id); el.textContent = text; el.className = "lib " + (ok === true ? "ok" : ok === false ? "ng" : ""); }

async function loadCV() {
  status("st-cv", "OpenCV：読み込み中…");
  for (let i = 0; i < 600 && !window.cv; i++) await new Promise((r) => setTimeout(r, 100));
  let c = window.cv;
  if (!c) throw new Error("OpenCV.js を読み込めませんでした");
  if (typeof c.then === "function") c = await c;
  if (!c.Mat) await new Promise((r) => { c.onRuntimeInitialized = r; });
  cv = c;
  const dict = cv.getPredefinedDictionary(cv.DICT_4X4_100 ?? 1);
  const board = new cv.aruco_CharucoBoard(new cv.Size(core.SHEET.cols, core.SHEET.rows), core.SHEET.sq, core.SHEET.mk, dict, new cv.Mat());
  board.setLegacyPattern(false);
  try {
    detector = new cv.aruco_CharucoDetector(board, new cv.aruco_CharucoParameters(), new cv.aruco_DetectorParameters(), new cv.aruco_RefineParameters(10, 3, true));
  } catch (_) { detector = new cv.aruco_CharucoDetector(board); }
  // 自己診断：盤の画像を作って検出できるか
  const img = new cv.Mat();
  board.generateImage(new cv.Size(1020, 680), img, 20, 1);
  const n = detectBoard(img)?.ids.length ?? 0;
  img.delete();
  status("st-cv", n > 60 ? `OpenCV：準備完了（自己診断 ${n} 点）` : `OpenCV：検出の自己診断に失敗（${n} 点）`, n > 60);
}

async function loadMP(modelBuffer) {
  status("st-mp", "手の検出：読み込み中…");
  const vision = await import(`${MP_BASE}/vision_bundle.mjs`);
  const fileset = await vision.FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
  const base = modelBuffer ? { modelAssetBuffer: modelBuffer } : { modelAssetPath: MODEL_URL };
  for (const delegate of ["GPU", "CPU"]) {
    try {
      landmarker = await vision.HandLandmarker.createFromOptions(fileset, { baseOptions: { ...base, delegate }, runningMode: "IMAGE", numHands: 1 });
      status("st-mp", `手の検出：準備完了（${delegate}）`, true);
      $("model-pick").hidden = true;
      return;
    } catch (e) { if (delegate === "CPU") throw e; }
  }
}

// ---------- 検出 ----------
function detectBoard(mat) {
  const gray = new cv.Mat();
  if (mat.channels() === 4) cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY); else if (mat.channels() === 3) cv.cvtColor(mat, gray, cv.COLOR_RGB2GRAY); else mat.copyTo(gray);
  const cc = new cv.Mat(), ci = new cv.Mat(), mc = new cv.MatVector(), mi = new cv.Mat();
  try {
    detector.detectBoard(gray, cc, ci, mc, mi);
    if (ci.rows < 8) return null;
    const ids = Array.from(ci.data32S), pts = [];
    for (let i = 0; i < ids.length; i++) pts.push([cc.data32F[2 * i], cc.data32F[2 * i + 1]]);
    return { ids, pts };
  } finally { gray.delete(); cc.delete(); ci.delete(); mc.delete(); mi.delete(); }
}

function once(el, ev, ms = 4000) {
  return new Promise((res, rej) => { const t = setTimeout(() => rej(new Error("timeout")), ms); el.addEventListener(ev, () => { clearTimeout(t); res(); }, { once: true }); });
}

async function extract(file, fps, onProg) {
  const v = document.createElement("video");
  v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = URL.createObjectURL(file);
  v.load();
  await once(v, "loadedmetadata", 15000);
  try { await once(v, "loadeddata", 8000); } catch (_) { }
  const sc = Math.min(1, MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
  const w = Math.round(v.videoWidth * sc), h = Math.round(v.videoHeight * sc);
  const cvs = document.createElement("canvas"); cvs.width = w; cvs.height = h;
  const ctx = cvs.getContext("2d", { willReadFrequently: true });
  const n = Math.min(300, Math.floor(v.duration * fps));
  const frames = [];
  for (let k = 0; k < n; k++) {
    const t = Math.min(v.duration - 0.05, (k + 0.5) / fps);
    v.currentTime = t;
    try { await once(v, "seeked"); } catch (_) { continue; }
    ctx.drawImage(v, 0, 0, w, h);
    const mat = cv.matFromImageData(ctx.getImageData(0, 0, w, h));
    const b = detectBoard(mat);
    mat.delete();
    let hand = null;
    const r = landmarker.detect(cvs);  // コマごとに独立に検出（VIDEO モードの前後のコマでのならしを使わない）
    if (r.landmarks && r.landmarks.length) {
      const hs = r.handedness || r.handednesses;
      hand = [r.landmarks[0].map((p) => [p.x * w, p.y * h]), hs && hs[0] && hs[0][0] ? hs[0][0].score : 1];
    }
    frames.push({ t, board: b ? [b.ids.map(core.cornerObj), b.pts] : null, hand });
    onProg(k + 1, n, frames);
  }
  URL.revokeObjectURL(v.src);
  return { video: file.name, size: [w, h], frames };
}

// ---------- エラーの文言 ----------
// OpenCV.js は内部のエラーを数値（エラー情報の場所）で投げるので、e.message が undefined になる
function errText(e) {
  if (e == null) return "原因不明のエラー";
  if (typeof e === "number") {
    try { const x = cv.exceptionFromPtr(e); return `OpenCV の内部エラー：${x.msg || x.err || e}`; } catch (_) { return `OpenCV の内部エラー（番号 ${e}）`; }
  }
  if (e instanceof Error) return e.message || e.name || String(e);
  if (typeof e === "object" && (e.msg || e.message)) return e.msg || e.message;
  return String(e);
}

// ---------- 校正と姿勢 ----------
function calibrate(raws) {
  const views = [];
  for (const r of raws) for (const fr of r.frames) if (fr.board && fr.board[0].length >= 15) views.push(fr.board);
  if (views.length < 6) throw new Error(`カメラの校正に使えるコマが足りません（${views.length} コマ）`);
  const pick = views.length > 40 ? Array.from({ length: 40 }, (_, i) => views[Math.round(i * (views.length - 1) / 39)]) : views;
  const [w, h] = raws[0].size;
  const op = new cv.MatVector(), ip = new cv.MatVector();
  for (const [obj, img] of pick) {
    op.push_back(cv.matFromArray(obj.length, 1, cv.CV_32FC3, obj.flat()));
    ip.push_back(cv.matFromArray(img.length, 1, cv.CV_32FC2, img.flat()));
  }
  const fx = Math.max(w, h);
  const K = cv.matFromArray(3, 3, cv.CV_64F, [fx, 0, w / 2, 0, fx, h / 2, 0, 0, 1]);
  const dist = cv.Mat.zeros(1, 5, cv.CV_64F);
  const rv = new cv.MatVector(), tv = new cv.MatVector(), s1 = new cv.Mat(), s2 = new cv.Mat(), pe = new cv.Mat();
  const crit = new cv.TermCriteria(3, 60, 1e-7);
  // 内部パラメータの初期値を使う(1)、縦横比を固定(2)、接線方向のゆがみ 0(8)、k3 を固定(128)。失敗したら初期値を使わずにやり直す
  let rms = null, lastErr = null;
  for (const flags of [1 | 2 | 8 | 128, 2 | 8 | 128]) {
    try {
      if (flags !== (1 | 2 | 8 | 128)) { K.data64F.set([fx, 0, w / 2, 0, fx, h / 2, 0, 0, 1]); dist.data64F.fill(0); }
      rms = cv.calibrateCameraExtended(op, ip, new cv.Size(w, h), K, dist, rv, tv, s1, s2, pe, flags, crit);
      if (Number.isFinite(rms) && K.data64F.every(Number.isFinite)) break;
      rms = null;
    } catch (e) { lastErr = e; rms = null; }
  }
  if (rms == null) {
    for (let i = 0; i < op.size(); i++) { op.get(i).delete(); ip.get(i).delete(); }
    [op, ip, K, dist, rv, tv, s1, s2, pe].forEach((m) => m.delete());
    throw new Error(`カメラの校正に失敗しました（${pick.length} コマ、${errText(lastErr)}）`);
  }
  const out = { K: Array.from(K.data64F), dist: Array.from(dist.data64F), rms, frames: pick.length, size: [w, h] };
  for (let i = 0; i < op.size(); i++) { op.get(i).delete(); ip.get(i).delete(); }
  [op, ip, K, dist, rv, tv, s1, s2, pe].forEach((m) => m.delete());
  return out;
}

function pose(board, cam) {
  const [obj, img] = board;
  const o = cv.matFromArray(obj.length, 1, cv.CV_32FC3, obj.flat()), p = cv.matFromArray(img.length, 1, cv.CV_32FC2, img.flat());
  const K = cv.matFromArray(3, 3, cv.CV_64F, cam.K), D = cv.matFromArray(1, 5, cv.CV_64F, cam.dist);
  const rv = new cv.Mat(), tv = new cv.Mat();
  try {
    try { if (!cv.solvePnP(o, p, K, D, rv, tv, false, cv.SOLVEPNP_IPPE ?? 6)) return null; } catch (_) { return null; }
    try { cv.solvePnPRefineLM(o, p, K, D, rv, tv, new cv.TermCriteria(3, 20, 1e-8)); } catch (_) { }
    const R = core.rotvecToR(Array.from(rv.data64F)), t = Array.from(tv.data64F);
    let e = 0; obj.forEach((X, i) => { const q = core.projectPx(X, R, t, cam.K, cam.dist); e += (q[0] - img[i][0]) ** 2 + (q[1] - img[i][1]) ** 2; });
    return { R, t, err: Math.sqrt(e / obj.length) };
  } finally { [o, p, K, D, rv, tv].forEach((m) => m.delete()); }
}

async function sequence(raw, cam, label) {
  const q = { Rs: [], ts: [], obs: [], w: [], frames_total: raw.frames.length, board_seen: raw.frames.filter((f) => f.board).length / Math.max(1, raw.frames.length) };
  let k = 0;
  for (const fr of raw.frames) {
    if (++k % 15 === 0) { msg(`${label}：カメラの位置 ${k} / ${raw.frames.length} コマ…`); await tick(); }
    if (!fr.board || !fr.hand) continue;
    const p = pose(fr.board, cam);
    if (!p || !(p.err <= 3) || !p.R.every(Number.isFinite) || !p.t.every(Number.isFinite)) continue;
    const ob = fr.hand[0].map(([u, v]) => core.undistort(u, v, cam.K, cam.dist));
    if (!ob.every((o) => Number.isFinite(o[0]) && Number.isFinite(o[1]))) continue;
    q.Rs.push(p.R); q.ts.push(p.t);
    q.obs.push(ob);
    q.w.push(Array(21).fill(fr.hand[1] >= 0.5 ? 1 : 0));
  }
  return q;
}

async function compute() {
  const hand = S.hand, d = S.data[hand];
  const missing = core.STATIC.filter((s) => !d[s]);
  if (missing.length) return msg(`先に ${missing.join("、")} を撮影してください`, true);
  const sizes = new Set([...core.STATIC, ...core.DYNAMIC].filter((s) => d[s]).map((s) => d[s].size.join("x")));
  if (sizes.size > 1) return msg("動画の向きか大きさが撮影ごとに違います。すべて同じ向き（縦か横）で撮り直してください", true);
  const btn = $("compute"); btn.disabled = true;
  let stage = "準備";
  try {
    stage = "カメラの校正"; msg("カメラを校正しています…");
    await tick();
    const cam = calibrate(core.STATIC.map((s) => d[s]));
    stage = "各コマのカメラの位置"; msg("各コマのカメラの位置を求めています…"); await tick();
    const caps = {}, dyn = {};
    for (const s of core.STATIC) { stage = `${s} のカメラの位置`; caps[s] = await sequence(d[s], cam, s); }
    for (const s of core.DYNAMIC.filter((s) => d[s])) { stage = `${s} のカメラの位置`; dyn[s] = await sequence(d[s], cam, s); }
    await tick();
    stage = "骨格の当てはめ";
    const res = await solveInWorker(hand, caps, dyn, cam, (m) => { stage = m; });
    S.result[hand] = res;
    msg(`計算が終わりました${res.quality.compute_seconds != null ? `（当てはめ ${res.quality.compute_seconds} 秒）` : ""}`);
    renderResult();
  } catch (e) {
    msg(`計算できませんでした（${stage}の段階）：${errText(e)}。「途中のデータを保存する」で保存したファイルを送ってください`, true);
    console.error(e);
  }
  finally { btn.disabled = false; }
}
const tick = () => new Promise((r) => setTimeout(r, 30));

// 骨格の当てはめを Web Worker で行う。使えないブラウザでは画面と同じ流れで行う（その間は画面が止まる）
let worker = null;
function solveInWorker(hand, caps, dyn, cam, onStage) {
  const t0 = Date.now();
  let w;
  try { w = new Worker(new URL("./worker.js", import.meta.url), { type: "module" }); }
  catch (_) {
    msg("骨格を当てはめています（このブラウザでは計算中に画面が止まります）…");
    return tick().then(() => core.solveFromSequences(hand, caps, dyn, cam));
  }
  worker = w;
  $("cancel").hidden = false;
  const timer = setInterval(() => msg(`${lastStage}…（${Math.round((Date.now() - t0) / 1000)} 秒）`), 1000);
  let lastStage = "骨格を当てはめています";
  return new Promise((resolve, reject) => {
    const end = () => { clearInterval(timer); w.terminate(); worker = null; $("cancel").hidden = true; };
    w.onmessage = (e) => {
      const m = e.data;
      if (m.type === "progress") { lastStage = m.msg; onStage(m.msg); }
      if (m.type === "done") { end(); resolve(m.res); }
      if (m.type === "error") { end(); console.error(m.stack); reject(new Error(m.msg)); }
    };
    w.onerror = (e) => { end(); reject(new Error("計算の処理を起動できませんでした：" + (e.message || "原因不明"))); };
    w.postMessage({ hand, caps, dyn, cam });
    $("cancel").onclick = () => { end(); reject(new Error("中止しました")); };
  });
}

// ---------- 画面 ----------
function msg(t, bad) { const m = $("msg"); m.textContent = t; m.className = bad ? "msg bad" : "msg"; }

function stepSummary(r) {
  if (!r) return "";
  const n = r.frames.length, b = r.frames.filter((f) => f.board).length, h = r.frames.filter((f) => f.hand).length, both = r.frames.filter((f) => f.board && f.hand).length;
  const bad = both < 8 ? "（少なすぎます。撮り直してください）" : b / n < 0.6 ? "（紙が写っていないコマが多い）" : "";
  return `${n} コマ：マーカー ${b}、手 ${h}、両方 ${both} ${bad}`;
}

function renderSteps() {
  const d = S.data[S.hand];
  $("steps").innerHTML = STEPS.map((s) => `
    <section class="step ${d[s.id] ? "done" : ""}" id="card-${s.id}">
      <div class="sh"><h3>${s.name}${s.id.startsWith("s3") ? "（推奨）" : ""}</h3><span class="tag">${d[s.id] ? "済" : "未"}</span></div>
      <p class="ins">${s.ins}</p>
      <div class="row">
        <label class="btn">撮影する<input type="file" accept="video/*" capture="environment" data-step="${s.id}" hidden></label>
        <label class="btn sec">動画を選ぶ<input type="file" accept="video/*" data-step="${s.id}" hidden></label>
      </div>
      <div class="bar" hidden><i></i></div>
      <p class="sum" id="sum-${s.id}">${esc(stepSummary(d[s.id]))}</p>
    </section>`).join("");
  const ok = core.STATIC.every((s) => d[s]);
  $("compute").disabled = !ok || !cv || !landmarker;
  document.querySelectorAll(".hand-btn").forEach((b) => b.setAttribute("aria-pressed", b.dataset.hand === S.hand));
  renderResult();
}

async function onFile(input) {
  const file = input.files && input.files[0];
  if (!file) return;
  const id = input.dataset.step, st = STEPS.find((s) => s.id === id);
  if (!cv || !landmarker) { msg("ライブラリの準備がまだです。上の表示が「準備完了」になるまで待ってください", true); return; }
  const card = $("card-" + id), bar = card.querySelector(".bar"), sum = $("sum-" + id);
  bar.hidden = false;
  card.querySelectorAll("input").forEach((i) => i.disabled = true);
  try {
    const r = await extract(file, st.fps, (k, n, fr) => {
      bar.firstElementChild.style.width = (100 * k / n) + "%";
      sum.textContent = `処理中 ${k} / ${n}：マーカー ${fr.filter((f) => f.board).length}、手 ${fr.filter((f) => f.hand).length}`;
    });
    S.data[S.hand][id] = r; S.result[S.hand] = null;
    save();
  } catch (e) { msg(`${st.name}：動画を読めませんでした（${e.message}）`, true); }
  renderSteps();
}

function renderResult() {
  const res = S.result[S.hand], el = $("result");
  if (!res) { el.hidden = true; return; }
  el.hidden = false;
  const p = res.parameters, q = res.quality;
  const rows = core.FINGERS.map((f) => {
    const x = p.fingers[f], r = x.rest_deg, rom = x.rom_deg;
    return `<tr><td>${{ index: "人差し指", middle: "中指", ring: "薬指", little: "小指" }[f]}</td><td>${x.segment_lengths_mm.join(" / ")}</td><td>${r.mcp} / ${r.pip} / ${r.dip}</td><td>${rom ? `${rom.mcp[0]}〜${rom.mcp[1]}` : "—"}</td></tr>`;
  }).join("");
  const st = Object.entries(q.static).map(([k, v]) => `${k} ${v.triangulation_err_px}／${v.fit_err_px} px`).join("、");
  el.innerHTML = `<h2>${S.hand === "right" ? "右手" : "左手"}の結果</h2>
    <div class="scroll"><table><thead><tr><th>指</th><th>節の長さ mm</th><th>脱力 MCP/PIP/DIP °</th><th>MCP 可動域 °</th></tr></thead><tbody>${rows}</tbody></table></div>
    ${q.warnings && q.warnings.length ? `<div class="warn"><b>確認が必要な点</b><ul>${q.warnings.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div>` : ""}
    <p class="note">三角測量／当てはめの誤差：${esc(st)}。5 px を大きく超える撮影は、手が動いたか検出がずれています。構えの2回の差：${q.rest_repeatability_max_deg ?? "—"}°。カメラの校正 ${q.camera.calib_rms_px} px。</p>
    <div class="row"><button class="btn" id="share">結果を送る・保存する</button><button class="btn sec" id="copy">結果をコピー</button></div>
    <div class="row"><button class="btn sec" id="share-raw">途中のデータも保存する</button></div>`;
}

async function shareJSON(obj, name) {
  const text = JSON.stringify(obj, null, 1);
  const file = new File([text], name, { type: "application/json" });
  try { if (navigator.canShare && navigator.canShare({ files: [file] })) { await navigator.share({ files: [file], title: name }); return; } } catch (e) { if (e.name === "AbortError") return; }
  try { const a = document.createElement("a"); a.href = URL.createObjectURL(file); a.download = name; document.body.appendChild(a); a.click(); a.remove(); } catch (_) { msg("保存できませんでした。「結果をコピー」を使ってください", true); }
}

document.addEventListener("change", (e) => { if (e.target.matches("input[type=file][data-step]")) onFile(e.target); });
document.addEventListener("click", async (e) => {
  const t = e.target.closest("button,[data-hand]");
  if (!t) return;
  if (t.dataset.hand) { S.hand = t.dataset.hand; save(); renderSteps(); }
  if (t.id === "compute") compute();
  const res = S.result[S.hand];
  if (t.id === "share" && res) shareJSON(res, `handcap_params_${S.hand}.json`);
  if (t.id === "share-raw" || t.id === "save-raw") shareJSON({ app: "handcap-web", hand: S.hand, steps: S.data[S.hand] }, `handcap_extract_${S.hand}.json`);
  if (t.id === "copy" && res) { try { await navigator.clipboard.writeText(JSON.stringify(res, null, 1)); t.textContent = "コピーしました"; } catch (_) { t.textContent = "コピーできませんでした"; } }
  if (t.id === "clear") { if (t.dataset.armed) { S.data[S.hand] = {}; S.result[S.hand] = null; save(); renderSteps(); t.textContent = "この手の撮影を消す"; delete t.dataset.armed; } else { t.dataset.armed = 1; t.textContent = "もう一度押すと消します"; } }
});
$("model-file").addEventListener("change", async (e) => {
  const f = e.target.files[0]; if (!f) return;
  try { await loadMP(new Uint8Array(await f.arrayBuffer())); renderSteps(); } catch (err) { status("st-mp", "手の検出：モデルを読み込めませんでした", false); }
});

load();
renderSteps();
loadCV().then(renderSteps).catch((e) => status("st-cv", "OpenCV：" + e.message, false));
loadMP().then(renderSteps).catch(() => { status("st-mp", "手の検出：モデルを自動で取得できませんでした。下からファイルを選んでください", false); $("model-pick").hidden = false; });
