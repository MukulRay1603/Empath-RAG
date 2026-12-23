// Build the static v2 site into web/dist.
//
//   cd web && npm ci && npm run build
//
// Everything the page needs is copied into dist and served from the same
// origin: the page, the repo's Python pipeline, Pyodide, transformers.js,
// the ONNX runtime and the embedding model. The page makes no request to any
// other host, so the student's words never leave the device.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildResearch } from "./research.mjs";

const WEB = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(WEB, "..");
const DIST = path.join(WEB, "dist");
const NM = path.join(WEB, "node_modules");

export const MODEL_ID = "Xenova/bge-small-en-v1.5";
// Pinned model revision (Hugging Face commit of Xenova/bge-small-en-v1.5).
const MODEL_REVISION = "ea104dacec62c0de699686887e3f920caeb4f3e3";
const EXEMPLAR_FILES = ["data/curated/risk_exemplars.jsonl", "data/curated/route_exemplars.jsonl"];
const MODEL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx"];

const PY_DIRS = [["src/pipeline", ".py"]];
const PY_FILES = ["data/curated/service_graph.jsonl", "data/curated/risk_model.json", "data/curated/risk_exemplars.jsonl", "data/curated/route_exemplars.jsonl"];

function copy(src, dst) {
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.copyFileSync(src, dst);
}

async function fetchModelFile(rel, dst) {
  const local = process.env.TRANSFORMERS_LOCAL_CACHE && path.join(process.env.TRANSFORMERS_LOCAL_CACHE, MODEL_ID, rel);
  if (local && fs.existsSync(local)) return copy(local, dst);
  const url = `https://huggingface.co/${MODEL_ID}/resolve/${MODEL_REVISION}/${rel}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`model download failed: ${url} ${res.status}`);
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.writeFileSync(dst, Buffer.from(await res.arrayBuffer()));
}

async function main() {
  // Empty dist rather than delete it (Windows refuses while a shell sits in it).
  fs.mkdirSync(DIST, { recursive: true });
  for (const entry of fs.readdirSync(DIST)) fs.rmSync(path.join(DIST, entry), { recursive: true, force: true });

  for (const f of ["index.html", "favicon.svg", "styles.css", "research.css", "app.js", "frame-guard.js", "worker.mjs", "engine.mjs"]) {
    copy(path.join(WEB, f), path.join(DIST, f));
  }
  copy(path.join(REPO, "LICENSE"), path.join(DIST, "LICENSE.txt"));

  // The real Python pipeline, plus a manifest the engine reads.
  const files = [];
  for (const [dir, ext] of PY_DIRS) {
    for (const name of fs.readdirSync(path.join(REPO, dir)).sort()) {
      if (!name.endsWith(ext)) continue;
      const rel = `${dir}/${name}`;
      copy(path.join(REPO, rel), path.join(DIST, "py", rel));
      files.push(rel);
    }
  }
  for (const rel of PY_FILES) {
    copy(path.join(REPO, rel), path.join(DIST, "py", rel));
    files.push(rel);
  }

  const pyo = path.join(NM, "pyodide");
  for (const f of ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]) {
    copy(path.join(pyo, f), path.join(DIST, "vendor", "pyodide", f));
  }
  copy(path.join(NM, "@huggingface", "transformers", "dist", "transformers.min.js"), path.join(DIST, "vendor", "transformers", "transformers.min.js"));
  const ort = path.join(NM, "onnxruntime-web", "dist");
  for (const f of ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
    copy(path.join(ort, f), path.join(DIST, "vendor", "ort", f));
  }
  // Atkinson Hyperlegible Next, variable weight 200-800 (two files, 71 KB).
  const fonts = path.join(NM, "@fontsource-variable", "atkinson-hyperlegible-next");
  for (const style of ["normal", "italic"]) {
    const f = `atkinson-hyperlegible-next-latin-wght-${style}.woff2`;
    copy(path.join(fonts, "files", f), path.join(DIST, "fonts", f));
  }
  copy(path.join(fonts, "LICENSE"), path.join(DIST, "fonts", "OFL.txt"));
  // Overpass, for headings and signs: based on US highway sign lettering (39 KB).
  const signs = path.join(NM, "@fontsource-variable", "overpass");
  copy(path.join(signs, "files", "overpass-latin-wght-normal.woff2"), path.join(DIST, "fonts", "overpass-latin-wght-normal.woff2"));
  copy(path.join(signs, "LICENSE"), path.join(DIST, "fonts", "OFL-overpass.txt"));

  for (const rel of MODEL_FILES) {
    await fetchModelFile(rel, path.join(DIST, "models", MODEL_ID, rel));
  }

  // Embed the example sentences once here, with the shipped model, so the
  // page does not embed 150+ sentences on every load. Messages are still
  // embedded in the browser, with the same model and settings.
  const { env, pipeline } = await import("@huggingface/transformers");
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = path.join(DIST, "models") + path.sep;
  const extractor = await pipeline("feature-extraction", MODEL_ID, { dtype: "q8" });
  const texts = EXEMPLAR_FILES.flatMap((rel) =>
    fs.readFileSync(path.join(REPO, rel), "utf8").split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l).text),
  );
  const vectors = (await extractor(texts, { pooling: "cls", normalize: true })).tolist();
  const vecRel = "data/curated/exemplar_vectors.json";
  fs.writeFileSync(
    path.join(DIST, "py", vecRel),
    JSON.stringify(texts.map((t, i) => [t, vectors[i].map((v) => Math.round(v * 1e5) / 1e5)])),
  );
  files.push(vecRel);
  fs.writeFileSync(path.join(DIST, "py", "manifest.json"), JSON.stringify({ files }, null, 1));

  // Bytes the worker fetches on a first visit, for the page's progress bar.
  // Pyodide and ONNX runtime .mjs files load through import(), not fetch, and
  // are left out; they are under 1.3 MB together.
  let loadBytes = 0;
  const sumDir = (d) => fs.readdirSync(d, { withFileTypes: true }).forEach((e) => {
    const p = path.join(d, e.name);
    if (e.isDirectory()) sumDir(p); else loadBytes += fs.statSync(p).size;
  });
  sumDir(path.join(DIST, "models"));
  sumDir(path.join(DIST, "py"));
  for (const f of ["vendor/pyodide/pyodide.asm.wasm", "vendor/pyodide/python_stdlib.zip", "vendor/pyodide/pyodide-lock.json", "vendor/ort/ort-wasm-simd-threaded.wasm"]) {
    loadBytes += fs.statSync(path.join(DIST, f)).size;
  }
  fs.writeFileSync(path.join(DIST, "load-size.json"), JSON.stringify({ bytes: loadBytes }));
  const nDocs = buildResearch({ repo: REPO, dist: DIST });
  console.log(`research: ${nDocs} documents`);

  let total = 0;
  const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).forEach((e) => {
    const p = path.join(d, e.name);
    if (e.isDirectory()) walk(p); else total += fs.statSync(p).size;
  });
  walk(DIST);
  console.log(`built ${DIST}: ${files.length} Python/data files, ${(total / 1e6).toFixed(1)} MB total`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
