// Shared engine for the browser worker and the Node tests.
//
// It loads Pyodide, writes the repo's real Python pipeline (src/pipeline and
// data/curated) into Pyodide's file system, and gives the semantic risk
// check vectors from BAAI/bge-small-en-v1.5 computed by transformers.js.
// The Python code is the same code the server version and the tests run;
// nothing about the safety logic is re-implemented in JavaScript.

export const MODEL_ID = "Xenova/bge-small-en-v1.5";

const PY_SETUP = `
import json, os, sys
os.chdir("/app")
sys.path.insert(0, "/app/src")
os.environ["EMPATHRAG_OPS_LOG"] = "0"
from pipeline.core import EmpathRAGCore
from pipeline.semantic_risk import SemanticRiskCheck
from pipeline.semantic_router import SemanticRouter

_VEC = {}

def _embedder(texts):
    return [_VEC[t] for t in texts]

core = EmpathRAGCore()

def add_vectors(payload):
    for text, vec in json.loads(payload):
        _VEC[text] = vec

def enable_semantic():
    core.semantic_risk = SemanticRiskCheck(embedder=_embedder)
    core.semantic_router = SemanticRouter(embedder=_embedder)
    return core.semantic_risk.available and core.semantic_router.available

def disable_semantic(reason):
    core.semantic_risk = SemanticRiskCheck(enabled=False)
    core.semantic_risk.load_error = reason
    core.semantic_router = SemanticRouter(enabled=False)

def turn(message, session_id, audience_mode, turn_index):
    r = core.run_turn(
        message,
        session_id=session_id,
        audience_mode=audience_mode,
        turn_index=turn_index,
        use_llm=False,
    )
    tier = getattr(r.safety_tier, "value", r.safety_tier)
    return json.dumps({
        "response": r.response,
        "route": r.route_label,
        "tier": tier,
        "intercept": bool(r.should_intercept),
        "checkin": bool(r.risk_checkin),
        "action": r.recommended_action,
        "stage": r.conversation_stage,
        "sources": [
            {k: s.get(k) for k in ("title", "url", "last_verified", "usage_mode", "source_type")}
            for s in (r.retrieved_sources or [])
        ],
    })

def reset(session_id):
    core.reset_session(session_id)
`;

/**
 * @param {object} deps
 * @param {Function} deps.loadPyodide  Pyodide's loader
 * @param {object} deps.pyodideOptions options for loadPyodide (indexURL etc.)
 * @param {Function} deps.createExtractor async () => transformers.js feature-extraction pipeline
 * @param {Function} deps.fetchText async (relativePath) => string, relative to the site root
 * @param {Function} [deps.onProgress] (stage, detail) => void
 */
export async function createEngine({ loadPyodide, pyodideOptions, createExtractor, fetchText, onProgress = () => {} }) {
  onProgress("python");
  const py = await loadPyodide(pyodideOptions);

  const manifest = JSON.parse(await fetchText("py/manifest.json"));
  for (const rel of manifest.files) {
    const dest = "/app/" + rel;
    py.FS.mkdirTree(dest.slice(0, dest.lastIndexOf("/")));
    py.FS.writeFile(dest, await fetchText("py/" + rel));
  }
  await py.runPythonAsync(PY_SETUP);
  const fn = (name) => py.globals.get(name);

  // The semantic check is escalate-only. If the model cannot load, the crisis
  // patterns still run, and the UI says the extra check is off.
  let extractor = null;
  let semantic = false;
  let semanticError = "";
  onProgress("model");
  try {
    extractor = await createExtractor();
    // Example sentences for the risk check and the router, embedded once.
    const exemplarTexts = ["risk_exemplars.jsonl", "route_exemplars.jsonl"].flatMap((f) =>
      py.FS.readFile(`/app/data/curated/${f}`, { encoding: "utf8" })
        .split("\n")
        .filter((l) => l.trim())
        .map((l) => JSON.parse(l).text),
    );
    await addVectors(exemplarTexts);
    semantic = Boolean(fn("enable_semantic")());
  } catch (err) {
    semanticError = String(err && err.message ? err.message : err);
    fn("disable_semantic")(semanticError);
    if (err && err.stack) semanticError += `\n${err.stack}`;
  }
  onProgress("ready");

  async function embed(texts) {
    const out = await extractor(texts, { pooling: "cls", normalize: true });
    return out.tolist();
  }

  async function addVectors(texts) {
    const vectors = await embed(texts);
    fn("add_vectors")(JSON.stringify(texts.map((t, i) => [t, vectors[i]])));
  }

  async function turn(message, sessionId, audienceMode, turnIndex) {
    if (semantic) {
      try {
        await addVectors([message]);
      } catch (err) {
        // Embedding this one message failed: the Python side reports the
        // check as unavailable for this turn and the patterns still apply.
      }
    }
    return JSON.parse(fn("turn")(message, sessionId, audienceMode, turnIndex));
  }

  function reset(sessionId) {
    fn("reset")(sessionId);
  }

  return { turn, reset, py, semantic, semanticError, pythonVersion: py.version };
}
