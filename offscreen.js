/**
 * offscreen.js
 *
 * Runs inside offscreen.html — a normal web page context where WASM
 * and dynamic import() work without restriction.
 *
 * Responsibilities:
 *   - Load tokenizer.json + tokenizer_config.json via lib/tokenizers.mjs
 *   - Load model_q4.onnx into an ort.InferenceSession on startup
 *   - Tokenize plaintext RUN_INFERENCE payloads from the content script
 *   - Respond to MODEL_STATUS and RELOAD_MODEL via long-lived port
 *
 * ── Required files in /lib/ (onnxruntime-web v1.19+) ─────────────────────
 *
 *   ort.min.js                       – Main ONNX Runtime Web JavaScript API
 *   ort-wasm-simd-threaded.wasm      – Main WASM binary (SIMD + threading enabled)
 *   ort-wasm-simd-threaded.jsep.wasm – Alias for the WASM binary (JSEP/WebNN/WebGPU)
 *   ort-wasm-simd-threaded.jsep.mjs  – Module loader for JSEP/WebNN/WebGPU
 *   tokenizers.mjs                   – Hugging Face–compatible tokenizer runtime
 *
 * ── Tokenizer assets (repo root) ─────────────────────────────────────────
 *
 *   tokenizer.json        – Vocab, merges, pre/post processors
 *   tokenizer_config.json – Special tokens, max length, tokenizer class
 */

const MODEL_URL            = chrome.runtime.getURL('model_q4.onnx');
const TOKENIZER_JSON_URL   = chrome.runtime.getURL('tokenizer.json');
const TOKENIZER_CONFIG_URL = chrome.runtime.getURL('tokenizer_config.json');
const TOKENIZERS_MODULE_URL = chrome.runtime.getURL('lib/tokenizers.mjs');

let session          = null;
let tokenizer        = null;
let modelStatus      = 'loading';   // 'loading' | 'ready' | 'error'
let tokenizerStatus  = 'loading';   // 'loading' | 'ready' | 'error'
let port             = null;

// ── Tokenization ──────────────────────────────────────────────────────────

async function loadTokenizer() {
  tokenizerStatus = 'loading';
  tokenizer       = null;
  try {
    const [{ Tokenizer }, tokenizerJson, configJson] = await Promise.all([
      import(TOKENIZERS_MODULE_URL),
      fetch(TOKENIZER_JSON_URL).then((r) => {
        if (!r.ok) throw new Error(`tokenizer.json: HTTP ${r.status}`);
        return r.json();
      }),
      fetch(TOKENIZER_CONFIG_URL).then((r) => {
        if (!r.ok) throw new Error(`tokenizer_config.json: HTTP ${r.status}`);
        return r.json();
      }),
    ]);

    tokenizer = new Tokenizer(tokenizerJson, configJson);
    tokenizerStatus = 'ready';
    console.log('[Tokenizer] Ready | class:', configJson.tokenizer_class);
  } catch (err) {
    tokenizerStatus = 'error';
    console.error('[Tokenizer] Failed to load:', err);
  }
  pushModelStatus();
}

function tokenizeText(text) {
  if (tokenizerStatus !== 'ready' || !tokenizer) {
    throw new Error('Tokenizer not ready');
  }
  if (typeof text !== 'string' || text.length === 0) {
    throw new Error('text must be a non-empty string');
  }

  const maxLen = tokenizer.config.model_max_length ?? 512;
  const encoded = tokenizer.encode(text, { add_special_tokens: true });

  if (encoded.ids.length > maxLen) {
    encoded.ids = encoded.ids.slice(0, maxLen);
    encoded.attention_mask = encoded.attention_mask.slice(0, maxLen);
  }

  return {
    input_ids: { data: encoded.ids, shape: [1, encoded.ids.length] },
    attention_mask: { data: encoded.attention_mask, shape: [1, encoded.attention_mask.length] },
  };
}

// ── Tensor helpers ────────────────────────────────────────────────────────

function createTensor({ data, shape, dtype = 'float32' }) {
  if (dtype === 'int64') {
    return new ort.Tensor('int64', BigInt64Array.from(data, (v) => BigInt(v)), shape);
  }
  return new ort.Tensor(dtype, Float32Array.from(data), shape);
}

function logitsToClassification([neg, pos]) {
  return pos >= neg ? 1 : 0;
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
      batch.forEach((item, i) => item.resolve({ classification: results[i] }));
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
    outputs.push(logitsToClassification([logits[i * 2], logits[i * 2 + 1]]));
  }
  return outputs;
}

// ── Model loading ─────────────────────────────────────────────────────────

navigator.gpu.requestAdapter().then((adapter) => {
  console.log('[ONNX] WebGPU adapter:', adapter);
});

function pushModelStatus() {
  if (!port) return;

  const ready = modelStatus === 'ready' && tokenizerStatus === 'ready';
  const error = modelStatus === 'error' || tokenizerStatus === 'error';
  const status = ready ? 'ready' : error ? 'error' : 'loading';

  port.postMessage({
    type: ready ? 'MODEL_READY' : error ? 'MODEL_ERROR' : 'MODEL_STATUS',
    status,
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
      executionProviders: [/*'webnn',*/ 'webgpu', 'wasm'],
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
    const ready = modelStatus === 'ready' && tokenizerStatus === 'ready';
    const error = modelStatus === 'error' || tokenizerStatus === 'error';
    const status = ready ? 'ready' : error ? 'error' : 'loading';
    port.postMessage({ type: 'MODEL_STATUS', id: msg.id, status });
    return;
  }

  if (msg.type === 'RELOAD_MODEL') {
    Promise.all([loadTokenizer(), loadModel()]).then(() => {
      const ready = modelStatus === 'ready' && tokenizerStatus === 'ready';
      const error = modelStatus === 'error' || tokenizerStatus === 'error';
      const status = ready ? 'ready' : error ? 'error' : 'loading';
      port.postMessage({ type: 'MODEL_STATUS', id: msg.id, status });
    });
    return;
  }

  if (msg.type === 'RUN_INFERENCE') {
    if (modelStatus !== 'ready' || !session) {
      port.postMessage({ type: 'INFERENCE_ERROR', id: msg.id, error: 'Model not ready' });
      return;
    }
    if (tokenizerStatus !== 'ready' || !tokenizer) {
      port.postMessage({ type: 'INFERENCE_ERROR', id: msg.id, error: 'Tokenizer not ready' });
      return;
    }

    let feeds;
    try {
      if (msg.feeds) {
        feeds = msg.feeds;
      } else if (typeof msg.text === 'string') {
        feeds = tokenizeText(msg.text);
      } else {
        throw new Error('RUN_INFERENCE requires a text or feeds field');
      }
    } catch (err) {
      port.postMessage({ type: 'INFERENCE_ERROR', id: msg.id, error: err.message });
      return;
    }

    enqueueInference(feeds).then((result) => {
      if (result.error) {
        port.postMessage({ type: 'INFERENCE_ERROR', id: msg.id, error: result.error });
      } else {
        port.postMessage({ type: 'INFERENCE_RESULT', id: msg.id, classification: result.classification });
      }
    });
  }
}

connectPort();
loadTokenizer();
loadModel();
