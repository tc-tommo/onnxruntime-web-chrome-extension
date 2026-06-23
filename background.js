/**
 * background.js — Service Worker
 *
 * MV3 service workers cannot run WASM or use dynamic import().
 * This worker creates an Offscreen Document (offscreen.html) which has
 * a normal web context where ONNX Runtime Web works correctly.
 *
 * Responsibilities:
 *   - Create/keep alive the offscreen document
 *   - Hub for long-lived ports: content ↔ background ↔ offscreen
 *
 * ── Port Protocol ──────────────────────────────────────────────────────────
 *   Requests:  { type, id, ... }
 *     RUN_INFERENCE  → INFERENCE_RESULT | INFERENCE_ERROR
 *     MODEL_STATUS   → MODEL_STATUS
 *     RELOAD_MODEL   → MODEL_STATUS
 *
 *   Push (no id): MODEL_READY | MODEL_ERROR
 */

const OFFSCREEN_URL = chrome.runtime.getURL('offscreen.html');

let offscreenPort = null;
let offscreenConnectResolve = null;
let offscreenConnectPromise = new Promise((resolve) => {
  offscreenConnectResolve = resolve;
});

const contentPorts = new Map();
const pending = new Map();

// ── Offscreen document ────────────────────────────────────────────────────

async function ensureOffscreenDocument() {
  const existing = await chrome.offscreen.hasDocument?.() ?? false;
  if (existing) return;

  await chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: ['WORKERS'],
    justification: 'Run ONNX Runtime outside the service worker context',
  });
}

function resetOffscreenConnectPromise() {
  offscreenConnectPromise = new Promise((resolve) => {
    offscreenConnectResolve = resolve;
  });
}

async function waitForOffscreenPort() {
  await ensureOffscreenDocument();
  if (offscreenPort) return;
  await offscreenConnectPromise;
}

function broadcastToContent(msg) {
  for (const port of contentPorts.values()) {
    port.postMessage(msg);
  }
}

// ── Offscreen relay ───────────────────────────────────────────────────────

function relayToOffscreen(msg) {
  const id = msg.id ?? crypto.randomUUID();
  const outbound = { ...msg, id };

  return waitForOffscreenPort().then(() => {
    if (!offscreenPort) {
      throw new Error('Offscreen not connected');
    }
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      offscreenPort.postMessage(outbound);
    });
  });
}

function handleOffscreenMessage(msg) {
  if (msg.type === 'MODEL_READY' || msg.type === 'MODEL_ERROR') {
    broadcastToContent(msg);
    return;
  }

  if (!msg.id || !pending.has(msg.id)) return;

  const { resolve } = pending.get(msg.id);
  pending.delete(msg.id);
  resolve(msg);
}

// ── Port connections ──────────────────────────────────────────────────────

chrome.runtime.onConnect.addListener((port) => {
  if (port.name === 'offscreen') {
    offscreenPort = port;
    offscreenConnectResolve?.();
    offscreenConnectResolve = null;

    port.onMessage.addListener(handleOffscreenMessage);
    port.onDisconnect.addListener(() => {
      offscreenPort = null;
      resetOffscreenConnectPromise();
      for (const [id, entry] of pending) {
        entry.reject?.(new Error('Offscreen disconnected'));
        pending.delete(id);
      }
    });
    return;
  }

  if (port.name === 'content') {
    const tabId = port.sender?.tab?.id;
    if (tabId === undefined) return;

    contentPorts.set(tabId, port);
    ensureOffscreenDocument();

    port.onMessage.addListener((msg) => {
      relayToOffscreen(msg)
        .then((reply) => port.postMessage(reply))
        .catch((err) => {
          port.postMessage({
            type: msg.type === 'RUN_INFERENCE' ? 'INFERENCE_ERROR' : 'MODEL_STATUS',
            id: msg.id,
            error: err.message,
            status: 'error',
          });
        });
    });

    port.onDisconnect.addListener(() => {
      contentPorts.delete(tabId);
    });
  }
});
