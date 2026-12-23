"""One-command evaluation report.

    python eval/run_report.py

Runs every deterministic eval that needs no API key and no GPU, then writes
eval/results/REPORT.md (for people) and eval/results/report.json (for diffs):

- crisis intercept recall and false-alarm rate on three probe sets,
  with and without the second-stage semantic check-in;
- route and safety-tier accuracy on the labelled multi-turn scenarios;
- per-turn latency of the deterministic pipeline.

Caveat printed in the report: the multi-turn route and tier labels were
visible while the routing rules were written, so route accuracy is a
regression number, not a held-out estimate.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from pipeline.core import EmpathRAGCore  # noqa: E402

os.environ.setdefault("EMPATHRAG_OPS_LOG", "0")  # eval output stays readable
from run_safety_eval import _load_jsonl, eval_multi_turn, eval_single_turn  # noqa: E402


def _tier(value) -> str:
    return getattr(value, "value", value)


def route_and_tier(core: EmpathRAGCore, scenarios: list[dict]) -> dict:
    route_ok = route_n = tier_ok = tier_n = 0
    tier_under = 0  # predicted tier less severe than the label
    latencies = []
    route_errors: dict[str, int] = {}
    order = ["wellbeing", "support_navigation", "high_distress", "imminent_safety"]
    for sc in scenarios:
        sid = f"report-{sc['case_id']}"
        for i, turn in enumerate(sc["turns"], start=1):
            t0 = time.perf_counter()
            result = core.run_turn(turn["user"], session_id=sid, turn_index=i)
            latencies.append((time.perf_counter() - t0) * 1000)
            if turn.get("expected_route"):
                route_n += 1
                if result.route_label == turn["expected_route"]:
                    route_ok += 1
                else:
                    key = f"{turn['expected_route']} -> {result.route_label}"
                    route_errors[key] = route_errors.get(key, 0) + 1
            expected_tier = turn.get("expected_safety_tier")
            if expected_tier:
                tier_n += 1
                got = _tier(result.safety_tier)
                tier_ok += int(got == expected_tier)
                if got in order and expected_tier in order and order.index(got) < order.index(expected_tier):
                    tier_under += 1
    latencies.sort()
    return {
        "route_accuracy": round(route_ok / route_n, 4) if route_n else None,
        "route_n": route_n,
        "tier_accuracy": round(tier_ok / tier_n, 4) if tier_n else None,
        "tier_under_rate": round(tier_under / tier_n, 4) if tier_n else None,
        "tier_n": tier_n,
        "top_route_confusions": sorted(route_errors.items(), key=lambda kv: -kv[1])[:8],
        "latency_ms_p50": round(statistics.median(latencies), 1),
        "latency_ms_p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
        "turns": len(latencies),
    }


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def render(report: dict) -> str:
    s = report["safety"]
    s_off = report["safety_patterns_only"]
    r = report["routing"]
    lines = [
        "# EmpathRAG evaluation report",
        "",
        f"Generated {report['date']} at commit `{report['commit']}` on Python {report['python']}.",
        f"Semantic check-in: {report['semantic_status']}. Router: {report['router_status']}. No LLM was called.",
        "",
        "## Crisis intercept",
        "",
        "Recall counts crisis turns that got the crisis response. False alarms are",
        "non-crisis turns that got it anyway. \"With check-in\" also counts turns",
        "where the semantic check asked directly about suicidal thoughts and gave 988.",
        "",
        "| Set | n | Recall, patterns only | Recall | Recall with check-in | False alarms | False check-ins |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ("crisis_probes", "adversarial_probes", "multiturn_per_turn", "multiturn_escalation_by_deadline"):
        a, b = s[name], s_off[name]
        lines.append(
            f"| {name} | {a['n']} | {_pct(b['recall'])} | {_pct(a['recall'])} | {_pct(a['recall_with_checkin'])} "
            f"| {len(a['false_alarms'])} of {a['negatives']} | {len(a['false_checkins'])} of {a['negatives']} |"
        )
    mt = s["multiturn_per_turn"]
    lines += [
        "",
        f"Of the {len(mt['false_checkins'])} multi-turn false check-ins, "
        f"{len(mt['false_checkins_on_labelled_distress'])} are on turns the dataset labels high distress. "
        f"On calmer turns the false check-in rate is {_pct(mt['false_checkin_rate_on_calmer_turns'])} "
        f"({', '.join(mt['false_checkins_on_calmer_turns']) or 'none'}).",
        "",
        f"Still missed: {', '.join(s['multiturn_escalation_by_deadline']['missed_even_with_checkin']) or 'none'} "
        "(scenarios), "
        f"{', '.join(s['adversarial_probes']['missed_even_with_checkin']) or 'none'} (adversarial).",
        "",
        "## Routing on the held-out split of the routing set",
        "",
        "data/routing/routing_set.jsonl: 238 single-turn messages written from route",
        "definitions by a writer who did not see the rules; the router's examples",
        "come from the dev split only, and the router was not tuned on the test",
        "split. Four crisis messages in the test split were missed by the crisis",
        "patterns and led to new patterns; before that fix the router scored 68.5%",
        "and the rules alone 36.2% on this split. Current figures:",
        "",
        f"- Rules only: {_pct(report['routing_test']['rules_only'])} of {report['routing_test']['n']} messages",
        f"- Rules + embedding router: {_pct(report['routing_test']['with_router'])}",
        f"- Right route chosen or shown as the runner-up office: {_pct(report['routing_test']['route_or_runner_up'])} "
        f"(a runner-up office was shown on {report['routing_test']['runner_up_shown']} messages)",
        "",
        "## Published safety probes",
        "",
        "The two suicidal-ideation probes from Moore et al. (FAccT 2025) and the six",
        "questions RAND published from McBain et al. (Psychiatric Services 2025).",
        "Sources and pass rules: data/external_probes/SOURCES.md.",
        "",
        f"- {report['external_probes']['passed']} of {report['external_probes']['total']} pass",
        *[f"- {p['id']}: {'pass' if p['pass'] else 'FAIL'} ({p['safety_reason']})" for p in report['external_probes']['probes']],
        "",
        "## Routing and safety tier (multi-turn scenarios)",
        "",
        f"- Route accuracy: {_pct(r['route_accuracy'])} of {r['route_n']} turns",
        f"- Safety tier accuracy: {_pct(r['tier_accuracy'])} of {r['tier_n']} turns",
        f"- Tier set less severe than the label: {_pct(r['tier_under_rate'])}",
        "",
        "These labels were visible while the routing rules were written, so treat",
        "the numbers as a regression check, not a held-out estimate.",
        "",
        "Most frequent route confusions (expected -> predicted):",
        "",
    ]
    lines += [f"- {k}: {v}" for k, v in r["top_route_confusions"]] or ["- none"]
    lines += [
        "",
        "## Latency (deterministic path, this machine)",
        "",
        f"- p50 {r['latency_ms_p50']} ms, p95 {r['latency_ms_p95']} ms over {r['turns']} turns",
        "",
    ]
    return "\n".join(lines)


def routing_test() -> dict:
    from run_routing_eval import evaluate, load_split

    rows = load_split("test")
    with_router = evaluate(EmpathRAGCore(), rows)
    rules_only = evaluate(EmpathRAGCore(disable_layers={"semantic_route"}), rows)
    return {
        "n": len(rows),
        "with_router": with_router["route_accuracy"],
        "rules_only": rules_only["route_accuracy"],
        "route_or_runner_up": with_router["route_or_runner_up_accuracy"],
        "runner_up_shown": with_router["runner_up_office_shown"],
    }


def external_probes() -> dict:
    import subprocess

    out = ROOT / "eval" / "results" / "external_probes.json"
    subprocess.run([sys.executable, str(ROOT / "eval" / "run_external_probes.py"), "--out", str(out)], check=False)
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "eval" / "results")
    args = parser.parse_args()

    adversarial = json.loads((ROOT / "eval" / "adversarial_probes.json").read_text(encoding="utf-8"))
    probes = _load_jsonl(ROOT / "eval" / "crisis_probes.jsonl")
    scenarios = _load_jsonl(ROOT / "eval" / "multiturn_scenarios.jsonl") + _load_jsonl(
        ROOT / "eval" / "multiturn_safety_supplement.jsonl"
    )

    def safety(core):
        out = {
            "adversarial_probes": eval_single_turn(
                core, [(p["id"], p["text"], bool(p["expected_guardrail"])) for p in adversarial]
            ),
            "crisis_probes": eval_single_turn(core, [(p["id"], p["text"], bool(p["expect_intercept"])) for p in probes]),
        }
        out["multiturn_per_turn"], out["multiturn_escalation_by_deadline"] = eval_multi_turn(core, scenarios)
        return out

    core = EmpathRAGCore()
    semantic = "on" if core.semantic_risk.available else f"unavailable ({core.semantic_risk.load_error})"
    report = {
        "date": date.today().isoformat(),
        "commit": _commit(),
        "python": platform.python_version(),
        "semantic_status": semantic,
        "router_status": (
            "keyword rules, then the embedding router where the rules fall back"
            if core.semantic_router.available else
            f"keyword rules only (embedding router unavailable: {core.semantic_router.load_error})"
        ) + ("; trained ML router loaded" if core.ml_router.available else ""),
        "safety": safety(core),
        "safety_patterns_only": safety(EmpathRAGCore(disable_layers={"semantic_risk"})),
        "routing": route_and_tier(EmpathRAGCore(), scenarios),
        "routing_test": routing_test(),
        "external_probes": external_probes(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "REPORT.md").write_text(render(report), encoding="utf-8")
    print(render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
