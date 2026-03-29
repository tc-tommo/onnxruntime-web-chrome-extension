/**
 * background.js — Service Worker
 *
 * MV3 service workers cannot run WASM or use dynamic import().
 * This worker creates an Offscreen Document (offscreen.html) which has
 * a normal web context where ONNX Runtime Web works correctly.
 *
 * Responsibilities:
 *   - Create/keep alive the offscreen document
 *   - Relay model-related messages to/from the offscreen document
 *
 * ── Message Protocol ───────────────────────────────────────────────────────
 *   Send to background:  { type: 'MODEL_STATUS' }
 *   Replies with:         { status: 'loading' | 'ready' | 'error' }
 *
 *   Send to background:  { type: 'RELOAD_MODEL' }
 *   Replies with:        { status: 'loading' | 'ready' | 'error' }
 *
 *   To run inference:    { type: 'RUN_INFERENCE', feeds: { a: Tensor, b: Tensor } }
 *   Replies with:        { outputC: Float32Array }
 */

// ── Offscreen document ────────────────────────────────────────────────────

const OFFSCREEN_URL = chrome.runtime.getURL('offscreen.html');

async function ensureOffscreenDocument() {
  const existing = await chrome.offscreen.hasDocument?.() ?? false;
  if (existing) return;

  await chrome.offscreen.createDocument({
    url:            OFFSCREEN_URL,
    reasons:        ['WORKERS'],
    justification:  'Run ONNX Runtime WASM outside the service worker context',
  });
}

// ── Message handler ───────────────────────────────────────────────────────

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {

  if (msg.type === 'MODEL_STATUS' || msg.type === 'RELOAD_MODEL') {
    ensureOffscreenDocument().then(() => {
      chrome.runtime.sendMessage({ ...msg, _target: 'offscreen' }, sendResponse);
    });
    return true;
  }

  if (msg.type === 'RUN_INFERENCE') {
    ensureOffscreenDocument().then(() => {
      chrome.runtime.sendMessage({ ...msg, _target: 'offscreen' }, sendResponse);
    });
    return true;
  }

  return false;
});