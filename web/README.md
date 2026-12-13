# EmpathRAG web app (v2)

A static site that runs the project's Python pipeline in the visitor's browser.

- **Pipeline:** the real `src/pipeline` code, unchanged, running in [Pyodide](https://pyodide.org) 314.0.8. The crisis patterns, routing, registry lookup, templates and output checks are the same code the tests and the server version run.
- **Semantic check:** BAAI/bge-small-en-v1.5 runs in [transformers.js](https://huggingface.co/docs/transformers.js) 4.3.2 (8-bit ONNX, pinned model revision). The Python side scores the vectors exactly as it does on the server.
- **No server and no LLM.** Every file is served from the site's own origin. The page's Content-Security-Policy limits network requests to that origin, so what a student types never leaves the device.
- **Download size:** about 64 MB on the first visit, shown with a progress bar; later visits load the model from the browser's cache.
- **Cost:** $0 on GitHub Pages.
- **Offices:** each suggested office shows its hours and Call, Email and Website buttons, taken only from the registry. Three show up front; the rest sit behind "More places that can help".
- **Loading:** you can type or tap a sign while the app downloads; the message waits and sends once the app is ready. On wide screens a sign fills as it loads; phones show a thin bar by the message box.
- **Download size:** the first visit downloads 62.1 MB: the embedding model (34.7 MB with tokenizer files), the ONNX runtime (14.3 MB), Python (9.6 MB) and its standard library (2.5 MB). Smaller model files were checked on 2026-12-13 and none helps: the 4-bit file is 61.5 MB, `q4f16` is 36.2 MB and `int8` is 33.8 MB, against 34.0 MB for the 8-bit file used now.
- **Layout:** type sizes scale smoothly between phone and desktop (`clamp`). One column on phones; on wide screens the starters and notes sit in a rail beside the conversation. Light and dark follow the system setting. Motion (signs mounting, the loading sign, a reading indicator, cross-fades between the app and research pages, a reading-progress line) is off with reduced motion, and browsers without view transitions or scroll timelines simply skip those. Type is Atkinson Hyperlegible Next.
- **Research pages:** `research/` holds the project's documents (architecture, results, audit, error analysis, privacy, HIPAA/FERPA, paper framing, reproducibility), rendered from Markdown at build time. Raw HTML in the Markdown is shown as text, and the pages run no script except the frame guard.

## Build and test

```powershell
cd web
npm ci
npm run build                 # writes web/dist (downloads the pinned model on first build)
npm run smoke                 # crisis intercept, check-in, routing, reset on the built engine
node test/browser_eval.mjs    # the repo's safety eval against the browser build
npm run serve                 # http://127.0.0.1:8765/
```

`node serve.mjs 8765 /Empath-RAG/` serves the site under the same subpath GitHub Pages uses.

## Deploy

`.github/workflows/pages.yml` builds the site, runs the smoke test and the safety eval (it fails if any set falls below `eval/safety_baseline.json`), and publishes `web/dist` to GitHub Pages. The repository's Pages source must be set to "GitHub Actions" once, in Settings > Pages.

## Files

| File | Role |
|---|---|
| `index.html`, `styles.css`, `app.js` | The page. Replies are rendered with DOM nodes, never `innerHTML`, and links are limited to `https:`, `tel:`, `sms:` and `mailto:`. |
| `worker.mjs` | Runs the engine in a Web Worker so the page stays responsive. |
| `engine.mjs` | Loads Pyodide and the model, writes the Python files into Pyodide, runs a turn. Shared with the Node tests. |
| `research.mjs`, `research.css` | Renders the research documents into `dist/research/` with marked. |
| `build.mjs` | Copies the page, the Python pipeline, Pyodide, transformers.js, the ONNX runtime, the font and the model into `dist`. |
| `test/` | Node versions of the same engine for the smoke test and the eval. |
