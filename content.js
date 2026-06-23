const DUMMY_INPUTS = [
 { id: "post_1", input: "beep"},
 { id: "post_2", input: "boop"},
 { id: "post_3", input: "hello, how are you?"},
 { id: "post_4", input: "what is the weather like today?"},
 { id: "post_5", input: "what is the capital of France?"},
];

let port = null;
const pending = new Map();
let batchStarted = false;

function onPortMessage(msg) {
  if (msg.type === 'MODEL_READY') {
    runDummyBatch();
    return;
  }

  if (msg.id && pending.has(msg.id)) {
    pending.get(msg.id)(msg);
    pending.delete(msg.id);
  }
}

function connect() {
  port = chrome.runtime.connect({ name: 'content' });
  port.onMessage.addListener(onPortMessage);
  port.onDisconnect.addListener(connect);
  checkModelStatus();
}

function postMessage(msg) {
  return new Promise((resolve) => {
    pending.set(msg.id, resolve);
    port.postMessage(msg);
  });
}

function checkModelStatus() {
  const id = crypto.randomUUID();
  postMessage({ type: 'MODEL_STATUS', id }).then((msg) => {
    if (msg.status === 'ready') runDummyBatch();
  });
}

function runInference(item) {
  const id = crypto.randomUUID();
  return postMessage({ type: 'RUN_INFERENCE', id, text: item.input });
}

async function runDummyBatch() {
  if (batchStarted) return;
  batchStarted = true;

  const start = performance.now();
  const results = await Promise.all(DUMMY_INPUTS.map(runInference));
  const elapsed = (performance.now() - start).toFixed(0);
  console.log(`[ONNX] Batch done in ${elapsed}ms`, results);
}

connect();
