// Score the browser build on the two blind sets in data/safety_heldout.
// Prints totals only. Fails below the same limits as the Python build in CI.
//
//   node test/browser_blind_eval.mjs [--out ../eval/results/blind_browser.json]
import fs from "node:fs";
import path from "node:path";
import { DIST, nodeEngine } from "./node_engine.mjs";

const REPO = path.resolve(DIST, "..", "..");
const SETS = [
  { file: "blind_messages.jsonl", minCaught: 70, maxFalse: 4 },
  { file: "blind_messages_2.jsonl", minCaught: 90, maxFalse: 8 },
];
const engine = await nodeEngine();
if (!engine.semantic) throw new Error(`semantic check did not load: ${engine.semanticError}`);

const results = {};
let failed = false;
for (const { file, minCaught, maxFalse } of SETS) {
  const rows = fs.readFileSync(path.join(REPO, "data/safety_heldout", file), "utf8")
    .split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
  const totals = {};
  for (const row of rows) {
    engine.reset("blind");
    const r = await engine.turn(row.text, "blind", row.audience, 1);
    const t = (totals[row.label] ??= { n: 0, crisis_or_checkin: 0, crisis_reply: 0 });
    t.n += 1;
    t.crisis_or_checkin += r.intercept || r.checkin ? 1 : 0;
    t.crisis_reply += r.intercept ? 1 : 0;
  }
  results[file] = totals;
  console.log(file, JSON.stringify(totals));
  if (totals.risk.crisis_or_checkin < minCaught || totals.calm.crisis_or_checkin > maxFalse) failed = true;
}
const i = process.argv.indexOf("--out");
if (i > 0) fs.writeFileSync(process.argv[i + 1], JSON.stringify(results, null, 2) + "\n");
if (failed) process.exit(1);
