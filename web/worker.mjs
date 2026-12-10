// Runs the pipeline off the main thread so the page stays responsive.
import { loadPyodide } from "./vendor/pyodide/pyodide.mjs";
import { env, pipeline } from "./vendor/transformers/transformers.min.js";
import { createEngine, MODEL_ID } from "./engine.mjs";

const base = new URL("./", import.meta.url);

// Same-origin only: no model or runtime file is fetched from another host.
env.allowRemoteModels = false;
env.allowLocalModels = true;
// A path, not a full URL: transformers.js 4.3.2 skips its local-file check
// for http(s) URLs, which leaves the tokenizer unloaded.
env.localModelPath = new URL("models/", base).pathname;
// The plain (non-WebGPU) ONNX runtime build: 14 MB instead of 27 MB.
env.backends.onnx.wasm.wasmPaths = {
  mjs: new URL("vendor/ort/ort-wasm-simd-threaded.mjs", base).href,
  wasm: new URL("vendor/ort/ort-wasm-simd-threaded.wasm", base).href,
};
env.backends.onnx.wasm.numThreads = 1;

let engine = null;

// Download progress: count the bytes of every response this worker reads
// while starting up, against the total the build recorded. Counting stops
// once the engine is ready.
const realFetch = self.fetch.bind(self);
let counting = true;
let loadedBytes = 0;
let expectedBytes = 0;
let lastReport = 0;

function reportBytes(force = false) {
  const now = Date.now();
  if (!force && now - lastReport < 150) return;
  lastReport = now;
  postMessage({ type: "bytes", loaded: loadedBytes, total: expectedBytes });
}

self.fetch = async (input, init) => {
  const res = await realFetch(input, init);
  if (!counting || !res.ok || !res.body) return res;
  try {
    const counter = new TransformStream({
      transform(chunk, controller) {
        loadedBytes += chunk.byteLength;
        reportBytes();
        controller.enqueue(chunk);
      },
    });
    const counted = new Response(res.body.pipeThrough(counter), {
      status: res.status,
      statusText: res.statusText,
      headers: res.headers,
    });
    Object.defineProperty(counted, "url", { value: res.url });
    return counted;
  } catch {
    return res;
  }
};

// transformers.js keeps its own fetch reference from load time; give it ours.
env.fetch = self.fetch;

async function init() {
  try {
    const sizeRes = await realFetch(new URL("load-size.json", base));
    if (sizeRes.ok) expectedBytes = (await sizeRes.json()).bytes || 0;
  } catch {
    // No total: the page shows stages without a percentage.
  }
  engine = await createEngine({
    loadPyodide,
    pyodideOptions: { indexURL: new URL("vendor/pyodide/", base).href },
    createExtractor: () => pipeline("feature-extraction", MODEL_ID, { dtype: "q8", device: "wasm" }),
    fetchText: async (rel) => {
      const res = await fetch(new URL(rel, base));
      if (!res.ok) throw new Error(`could not load ${rel} (${res.status})`);
      return res.text();
    },
    onProgress: (stage) => postMessage({ type: "progress", stage }),
  });
  counting = false;
  reportBytes(true);
  postMessage({ type: "ready", semantic: engine.semantic, semanticError: engine.semanticError });
}

const queue = [];
let busy = false;

async function drain() {
  if (busy) return;
  busy = true;
  try {
    await ready;
  } catch {
    busy = false;
    return; // "fatal" was already posted
  }
  while (queue.length) {
    const msg = queue.shift();
    try {
      if (msg.type === "turn") {
        const result = await engine.turn(msg.text, msg.sessionId, msg.audienceMode, msg.turnIndex);
        postMessage({ type: "result", id: msg.id, result });
      } else if (msg.type === "reset") {
        engine.reset(msg.sessionId);
      }
    } catch (err) {
      postMessage({ type: "error", id: msg.id, message: String(err && err.message ? err.message : err) });
    }
  }
  busy = false;
}

onmessage = (event) => {
  queue.push(event.data);
  drain();
};

const ready = init();
ready.catch((err) => postMessage({ type: "fatal", message: String(err && err.message ? err.message : err) }));
