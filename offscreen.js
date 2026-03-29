/**
 * offscreen.js
 *
 * Runs inside offscreen.html — a normal web page context where WASM
 * and dynamic import() work without restriction.
 *
 * Responsibilities:
 *   - Load model.onnx into an ort.InferenceSession on startup
 *   - Respond to MODEL_STATUS and RELOAD_MODEL messages
 *   - Handle RUN_INFERENCE requests (run inference and return output)
 *
 * ── Required files in /lib/ (onnxruntime-web v1.19+) ─────────────────────
 *
 *   ort.min.js                       – Main ONNX Runtime Web JavaScript API
 *   ort-wasm-simd-threaded.wasm      – Main WASM binary (SIMD + threading enabled)
 *   ort-wasm-simd-threaded.jsep.wasm – Alias for the WASM binary (JSEP/WebNN/WebGPU)
 *   ort-wasm-simd-threaded.jsep.mjs  – Module loader for JSEP/WebNN/WebGPU
 *
 *   cp node_modules/onnxruntime-web/dist/ort.min.js                       lib/
 *   cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm      lib/
 *   cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm lib/
 *   cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs  lib/
 */

const MODEL_URL = chrome.runtime.getURL('model.onnx');

let session     = null;
let modelStatus = 'loading';   // 'loading' | 'ready' | 'error'

// ── Model loading ─────────────────────────────────────────────────────────

async function loadModel() {
  modelStatus = 'loading';
  session     = null;
  try {
    // numThreads=1 disables multi-threading inside the threaded binary.
    // SharedArrayBuffer is unavailable in offscreen documents, so this
    // prevents the "cross-origin isolation" requirement from blocking us.
    ort.env.wasm.numThreads = 1;

    const buffer = await fetch(MODEL_URL).then(r => r.arrayBuffer());

    session = await ort.InferenceSession.create(buffer, {
      executionProviders: ['wasm'],   // CPU only — skip WebGPU/WebNN/JSEP
    });

    modelStatus = 'ready';
    console.log('[ONNX] Model ready | inputs:', session.inputNames, '| outputs:', session.outputNames);
  } catch (err) {
    modelStatus = 'error';
    console.error('[ONNX] Model failed to load:', err);
  }
}

loadModel();

// ── Message handler ───────────────────────────────────────────────────────

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg._target !== 'offscreen') return;

  if (msg.type === 'MODEL_STATUS') {
    sendResponse({ status: modelStatus });
    return false;
  }

  if (msg.type === 'RELOAD_MODEL') {
    loadModel().then(() => sendResponse({ status: modelStatus }));
    return true;
  }

  if (msg.type === 'RUN_INFERENCE') {
    if (modelStatus !== 'ready' || !session) {
      sendResponse({ error: 'Model not ready' });
      return false;
    }

    (async () => {
      try {
        const feeds = {};
        for (const [name, tensor] of Object.entries(msg.feeds)) {
          feeds[name] = new ort.Tensor('float32', Float32Array.from(tensor.data), tensor.shape);
        }
        const results = await session.run(feeds);
        sendResponse({ outputC: Array.from(results.c.data) });
      } catch (err) {
        sendResponse({ error: err.message });
      }
    })();
    return true;
  }

  return false;
});