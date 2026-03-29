const statusEl = document.getElementById('status');
const reloadBtn = document.getElementById('reload');
const runBtn = document.getElementById('run');
const inputA = document.getElementById('inputA');
const inputB = document.getElementById('inputB');
const resultEl = document.getElementById('result');

function updateUI(status) {
  statusEl.textContent = status === 'ready' ? 'Model ready' : status === 'error' ? 'Model error' : 'Loading...';
  statusEl.className = status;
  runBtn.disabled = status !== 'ready';
}

async function checkStatus() {
  updateUI('loading');
  try {
    const res = await chrome.runtime.sendMessage({ type: 'MODEL_STATUS' });
    updateUI(res.status);
  } catch {
    updateUI('error');
  }
}

async function reloadModel() {
  updateUI('loading');
  resultEl.textContent = '';
  try {
    const res = await chrome.runtime.sendMessage({ type: 'RELOAD_MODEL' });
    updateUI(res.status);
  } catch {
    updateUI('error');
  }
}

function parseFloats(str) {
  return Float32Array.from(str.split(',').map(s => parseFloat(s.trim())).filter(n => !isNaN(n)));
}

async function runInference() {
  const dataA = parseFloats(inputA.value);
  const dataB = parseFloats(inputB.value);

  if (dataA.length !== 12) {
    resultEl.textContent = 'Error: Input A must have 12 floats';
    return;
  }
  if (dataB.length !== 12) {
    resultEl.textContent = 'Error: Input B must have 12 floats';
    return;
  }

  runBtn.disabled = true;
  resultEl.textContent = 'Running...';

  try {
    const res = await chrome.runtime.sendMessage({
      type: 'RUN_INFERENCE',
      feeds: {
        a: { data: Array.from(dataA), shape: [3, 4] },
        b: { data: Array.from(dataB), shape: [4, 3] },
      },
    });
    if (res.error) {
      resultEl.textContent = `Error: ${res.error}`;
    } else {
      resultEl.textContent = `Result: ${Array.from(res.outputC).join(', ')}`;
    }
  } catch (e) {
    resultEl.textContent = `Error: ${e.message}`;
  } finally {
    runBtn.disabled = false;
  }
}

reloadBtn.addEventListener('click', reloadModel);
runBtn.addEventListener('click', runInference);
checkStatus();