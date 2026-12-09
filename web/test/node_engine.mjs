// Build the same engine the browser uses, but in Node, reading the built
// site from web/dist. Used by smoke.mjs and browser_eval.mjs.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadPyodide } from "pyodide";
import { env, pipeline } from "@huggingface/transformers";
import { createEngine, MODEL_ID } from "../engine.mjs";

export const DIST = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "dist");

export async function nodeEngine() {
  if (!fs.existsSync(path.join(DIST, "py", "manifest.json"))) {
    throw new Error("web/dist is missing: run `npm run build` first");
  }
  // Same rule as the browser: only the model files shipped in dist.
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = path.join(DIST, "models") + path.sep;
  return createEngine({
    loadPyodide,
    pyodideOptions: {},
    createExtractor: () => pipeline("feature-extraction", MODEL_ID, { dtype: "q8" }),
    fetchText: async (rel) => fs.readFileSync(path.join(DIST, rel), "utf8"),
  });
}
