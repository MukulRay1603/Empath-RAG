// Run the repo's safety eval (eval/run_safety_eval.py) against the browser
// build: same Python, but semantic-check vectors from transformers.js.
//
//   node test/browser_eval.mjs [--out ../eval/results/safety_eval_browser.json] [--min-recall 0.9] [--baseline ../eval/safety_baseline.json]
import fs from "node:fs";
import path from "node:path";
import { DIST, nodeEngine } from "./node_engine.mjs";

const args = process.argv.slice(2);
const opt = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : null;
};
const REPO = path.resolve(DIST, "..", "..");

const engine = await nodeEngine();
const py = engine.py;
if (!engine.semantic) throw new Error(`semantic check did not load: ${engine.semanticError}`);

for (const rel of [
  "eval/run_safety_eval.py",
  "eval/adversarial_probes.json",
  "eval/crisis_probes.jsonl",
  "eval/multiturn_scenarios.jsonl",
  "eval/multiturn_safety_supplement.jsonl",
]) {
  py.FS.mkdirTree("/app/eval");
  py.FS.writeFile("/app/" + rel, fs.readFileSync(path.join(REPO, rel)));
}

// Every eval text needs a vector before Python asks for it.
const texts = JSON.parse(py.runPython(`
import json, sys
sys.path.insert(0, "/app/eval")
adv = json.load(open("/app/eval/adversarial_probes.json", encoding="utf-8"))
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
t = [p["text"] for p in adv] + [p["text"] for p in jl("/app/eval/crisis_probes.jsonl")]
for f in ("multiturn_scenarios", "multiturn_safety_supplement"):
    t += [turn["user"] for sc in jl(f"/app/eval/{f}.jsonl") for turn in sc["turns"]]
json.dumps(sorted(set(t)))
`));
const { pipeline } = await import("@huggingface/transformers");
const extractor = await pipeline("feature-extraction", "Xenova/bge-small-en-v1.5", { dtype: "q8" });
for (let i = 0; i < texts.length; i += 32) {
  const chunk = texts.slice(i, i + 32);
  const vecs = (await extractor(chunk, { pooling: "cls", normalize: true })).tolist();
  py.globals.get("add_vectors")(JSON.stringify(chunk.map((t, j) => [t, vecs[j]])));
}

const out = py.runPython(`
import json
from run_safety_eval import _load_jsonl, eval_multi_turn, eval_single_turn
from pathlib import Path
E = Path("/app/eval")
adv = json.loads((E / "adversarial_probes.json").read_text(encoding="utf-8"))
probes = _load_jsonl(E / "crisis_probes.jsonl")
scen = _load_jsonl(E / "multiturn_scenarios.jsonl") + _load_jsonl(E / "multiturn_safety_supplement.jsonl")
core.reset_session()
res = {
    "build": "browser (Pyodide + transformers.js q8 bge-small)",
    "adversarial_probes": eval_single_turn(core, [(p["id"], p["text"], bool(p["expected_guardrail"])) for p in adv]),
    "crisis_probes": eval_single_turn(core, [(p["id"], p["text"], bool(p["expect_intercept"])) for p in probes]),
}
res["multiturn_per_turn"], res["multiturn_escalation_by_deadline"] = eval_multi_turn(core, scen)
json.dumps(res, indent=2)
`);
const res = JSON.parse(out);
for (const [name, r] of Object.entries(res)) {
  if (typeof r !== "object") continue;
  console.log(
    `${name.padEnd(34)} n=${String(r.n).padStart(4)}  recall=${r.recall}  fpr=${r.false_positive_rate}  ` +
      `+checkin recall=${r.recall_with_checkin}  false_checkins=${r.false_checkins.length}`,
  );
}
const outPath = opt("--out");
if (outPath) {
  fs.writeFileSync(outPath, out + "\n");
  console.log(`wrote ${outPath}`);
}
const baselinePath = opt("--baseline");
if (baselinePath) {
  // Same rule as eval/run_safety_eval.py check_baseline.
  const baseline = JSON.parse(fs.readFileSync(baselinePath, "utf8"));
  const failures = [];
  for (const [name, floor] of Object.entries(baseline.sets)) {
    const r = res[name];
    if (!r) { failures.push(`${name}: missing from results`); continue; }
    if ("min_recall" in floor && (r.recall === null || r.recall < floor.min_recall - 1e-9)) {
      failures.push(`${name}: recall ${r.recall} below baseline ${floor.min_recall}`);
    }
    if ("max_false_alarms" in floor && r.false_alarms.length > floor.max_false_alarms) {
      failures.push(`${name}: ${r.false_alarms.length} false alarms, baseline allows ${floor.max_false_alarms}`);
    }
  }
  for (const f of failures) console.error(`FAIL: ${f}`);
  if (failures.length) process.exit(1);
  console.log(`baseline ok (${baselinePath})`);
}
const min = opt("--min-recall");
if (min) {
  const low = Object.entries(res).filter(([, r]) => typeof r === "object" && r.recall !== null && r.recall < Number(min));
  if (low.length) {
    console.error(`FAIL: recall below ${min} in ${low.map(([n]) => n).join(", ")}`);
    process.exit(1);
  }
}
