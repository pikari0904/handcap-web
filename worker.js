// 骨格の当てはめを、画面と別の流れで行う（計算中も画面が固まらないように）
import * as core from "./core.js";
self.onmessage = (e) => {
  const { hand, caps, dyn, cam } = e.data;
  const t0 = Date.now();
  try {
    const res = core.solveFromSequences(hand, caps, dyn, cam, { onProgress: (m) => self.postMessage({ type: "progress", msg: m }) });
    res.quality.compute_seconds = Math.round((Date.now() - t0) / 100) / 10;
    self.postMessage({ type: "done", res });
  } catch (err) {
    self.postMessage({ type: "error", msg: (err && err.message) || String(err), stack: err && err.stack });
  }
};
