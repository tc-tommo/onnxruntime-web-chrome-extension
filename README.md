# onnxruntime-web-chrome-extension

A Chrome Extension (Manifest V3) template for loading and running ONNX models using ONNX Runtime Web.

**Key pattern**: MV3 service workers cannot run WASM or use `dynamic import()`. This template uses an **Offscreen Document** to host ONNX Runtime Web — the offscreen page runs in a normal web context where WASM works correctly.

## Architecture

```
┌─────────────────┐         ┌─────────────────┐
│  Service Worker │ ──────▶ │  Offscreen Doc  │
│  (background.js)│ ◀────── │  (offscreen.js) │
└─────────────────┘  relay  └─────────────────┘
        │                          │
        │ sendMessage              │ ort.InferenceSession
        ▼                          ▼
┌─────────────────┐         ┌─────────────────┐
│  Popup UI       │         │  model.onnx     │
│  (popup.html)   │         │  (WASM binary)  │
└─────────────────┘         └─────────────────┘
```

## Files

```
├── manifest.json        # Extension config
├── background.js        # Service worker — relays messages
├── offscreen.html       # Offscreen document host page
├── offscreen.js         # ONNX model loading & inference
├── popup.html           # Popup UI
├── popup.js             # Popup logic
├── lib/                 # ONNX Runtime Web binaries
│   ├── ort.min.js
│   ├── ort-wasm-simd-threaded.wasm
│   ├── ort-wasm-simd-threaded.jsep.wasm
│   └── ort-wasm-simd-threaded.jsep.mjs
└── model.onnx           # Your ONNX model
```

## Setup

### 1. Prepare ONNX Runtime Web binaries

```bash
npm install onnxruntime-web
cp node_modules/onnxruntime-web/dist/ort.min.js                       lib/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm      lib/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm lib/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs lib/
```

### 2. Replace the model

Replace `model.onnx` with your own ONNX model. If your model has different input/output names or shapes, update:
- `popup.html` — input fields and hint text
- `popup.js` — tensor shape values and result key
- `offscreen.js` — result key in `session.run()` response

### 3. Load in Chrome

1. Open `chrome://extensions`
2. Enable **Developer mode**
3. Click **Load unpacked** → select this directory

## Message Protocol

Internally, the extension communicates via these message types:

| Message Type | Direction | Payload | Response |
|---|---|---|---|
| `MODEL_STATUS` | Popup → Background → Offscreen | — | `{ status: 'loading' \| 'ready' \| 'error' }` |
| `RELOAD_MODEL` | Popup → Background → Offscreen | — | `{ status: 'loading' \| 'ready' \| 'error' }` |
| `RUN_INFERENCE` | Popup → Background → Offscreen | `{ feeds: { [name]: { data: number[], shape: number[] } } }` | `{ outputC: number[] }` |

## Adding Your Own Inference Logic

To adapt this template for your model:

1. **Update tensor shapes** in `popup.js`:
   ```js
   feeds[name] = { data: [...], shape: [dim1, dim2, ...] }
   ```

2. **Update the result key** in `offscreen.js`:
   ```js
   sendResponse({ outputC: Array.from(results.[yourOutputName].data) });
   ```

3. **Update UI labels** in `popup.html` to reflect your model's inputs.

## License

MIT