/**
 * offscreen.js
 *
 * Runs inside offscreen.html — a normal web page context where WASM
 * and dynamic import() work without restriction.
 *
 * Responsibilities:
 *   - Load model_q4.onnx into an ort.InferenceSession on startup
 *   - Respond to MODEL_STATUS and RELOAD_MODEL via long-lived port
 *   - Handle RUN_INFERENCE requests (batched inference, return output)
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

const MODEL_URL = chrome.runtime.getURL('model_q4.onnx');

let session     = null;
let modelStatus = 'loading';   // 'loading' | 'ready' | 'error'
let port        = null;

// ── Tensor helpers ────────────────────────────────────────────────────────

function createTensor({ data, shape, dtype = 'float32' }) {
  if (dtype === 'int64') {
    return new ort.Tensor('int64', BigInt64Array.from(data, (v) => BigInt(v)), shape);
  }
  return new ort.Tensor(dtype, Float32Array.from(data), shape);
}

// ── Batched inference queue ───────────────────────────────────────────────

const pendingRuns = [];
let flushTimer = null;
let runChain = Promise.resolve();

function scheduleBatchFlush() {
  if (flushTimer !== null) return;
  flushTimer = setTimeout(flushBatch, 0);
}

function enqueueInference(feeds) {
  return new Promise((resolve) => {
    pendingRuns.push({ feeds, resolve });
    scheduleBatchFlush();
  });
}

function flushBatch() {
  flushTimer = null;
  const batch = pendingRuns.splice(0);
  if (batch.length === 0) return;

  runChain = runChain
    .then(() => runBatchedInference(batch.map((b) => b.feeds)))
    .then((results) => {
      batch.forEach((item, i) => item.resolve({ logits: results[i] }));
    })
    .catch((err) => {
      batch.forEach((item) => item.resolve({ error: err.message }));
    });
}

async function runBatchedInference(feedsList) {
  const batchSize = feedsList.length;
  const seqLens = feedsList.map((f) => f.input_ids.data.length);
  const maxLen = Math.max(...seqLens);

  const inputIdsData = new Array(batchSize * maxLen);
  const attentionMaskData = new Array(batchSize * maxLen);

  for (let i = 0; i < batchSize; i++) {
    const ids = feedsList[i].input_ids.data;
    const mask = feedsList[i].attention_mask.data;
    const offset = i * maxLen;
    for (let j = 0; j < maxLen; j++) {
      inputIdsData[offset + j] = j < ids.length ? ids[j] : 0;
      attentionMaskData[offset + j] = j < mask.length ? mask[j] : 0;
    }
  }

  const shape = [batchSize, maxLen];
  const feeds = {
    input_ids: createTensor({ data: inputIdsData, shape, dtype: 'int64' }),
    attention_mask: createTensor({ data: attentionMaskData, shape, dtype: 'int64' }),
  };

  const results = await session.run(feeds);
  const logits = results.logits.data;

  const outputs = [];
  for (let i = 0; i < batchSize; i++) {
    outputs.push([logits[i * 2], logits[i * 2 + 1]]);
  }
  return outputs;
}

// ── Model loading ─────────────────────────────────────────────────────────

navigator.gpu.requestAdapter().then((adapter) => {
  console.log('[ONNX] WebGPU adapter:', adapter);
});

function pushModelStatus() {
  if (!port) return;
  port.postMessage({
    type: modelStatus === 'ready' ? 'MODEL_READY' : 'MODEL_ERROR',
    status: modelStatus,
  });
}

async function loadModel() {
  modelStatus = 'loading';
  session     = null;
  try {
    ort.env.wasm.numThreads = 1;

    const buffer = await fetch(MODEL_URL).then((r) => r.arrayBuffer());

    session = await ort.InferenceSession.create(buffer, {
// 2026-06-23: WebNN is unavailable in chrome normally, attempting causes a panic in ort and model loading fails.
      executionProviders: [/*'webnn', 'webgpu', 'webgl', 'wasm'],
    });

    modelStatus = 'ready';
    console.log('[ONNX] Model ready | inputs:', session.inputNames, '| outputs:', session.outputNames);
  } catch (err) {
    modelStatus = 'error';
    console.error('[ONNX] Model failed to load:', err);
  }
  pushModelStatus();
}

// ── Port connection ───────────────────────────────────────────────────────

function connectPort() {
  port = chrome.runtime.connect({ name: 'offscreen' });
  port.onDisconnect.addListener(connectPort);
  port.onMessage.addListener(handlePortMessage);
}

function handlePortMessage(msg) {
  if (msg.type === 'MODEL_STATUS') {
    port.postMessage({ type: 'MODEL_STATUS', id: msg.id, status: modelStatus });
    return;
  }

  if (msg.type === 'RELOAD_MODEL') {
    loadModel().then(() => {
      port.postMessage({ type: 'MODEL_STATUS', id: msg.id, status: modelStatus });
    });
    return;
  }

  if (msg.type === 'RUN_INFERENCE') {
    if (modelStatus !== 'ready' || !session) {
      port.postMessage({ type: 'INFERENCE_ERROR', id: msg.id, error: 'Model not ready' });
      return;
    }

    enqueueInference(msg.feeds).then((result) => {
      if (result.error) {
        port.postMessage({ type: 'INFERENCE_ERROR', id: msg.id, error: result.error });
      } else {
        port.postMessage({ type: 'INFERENCE_RESULT', id: msg.id, logits: result.logits });
      }
    });
  }
}

connectPort();
loadModel();
