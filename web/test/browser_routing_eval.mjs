// Routing accuracy of the browser build on the routing set's held-out split,
// to compare with eval/run_routing_eval.py --split test on the server build.
//   node test/browser_routing_eval.mjs [--split test|dev|all]
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { DIST, nodeEngine } from "./node_engine.mjs";

const split = (process.argv.includes("--split") && process.argv[process.argv.indexOf("--split") + 1]) || "test";
const splitOf = (id) => (BigInt("0x" + createHash("sha256").update(id).digest("hex")) % 2n === 0n ? "dev" : "test");
const rows = fs
  .readFileSync(path.join(DIST, "..", "..", "data", "routing", "routing_set.jsonl"), "utf8")
  .split("\n")
  .filter((l) => l.trim())
  .map((l) => JSON.parse(l))
  .filter((r) => split === "all" || splitOf(r.id) === split);

const engine = await nodeEngine();
if (!engine.semantic) throw new Error(`semantic layers did not load: ${engine.semanticError}`);
let ok = 0;
for (const r of rows) {
  const sid = `route-${r.id}`;
  engine.reset(sid);
  const res = await engine.turn(r.text, sid, r.audience_mode, 0);
  engine.reset(sid);
  ok += res.route === r.route;
}
console.log(`browser build, ${split} split, n=${rows.length}: route accuracy ${(ok / rows.length).toFixed(4)}`);
