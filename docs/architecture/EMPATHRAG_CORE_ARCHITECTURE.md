# How EmpathRAG works

EmpathRAG is a guarded support navigator for University of Maryland students. It reads what a student writes, decides how urgent it is, and points to the campus office or service that fits, with 988 whenever there is a sign of crisis. It is not a therapist, a diagnostic tool or an emergency service.

Every safety decision is made by code that can be read and tested, never by a language model. The same Python pipeline (`src/pipeline/`) runs in two places:

- **In the browser (version 2, the public app).** Pyodide runs the Python files unchanged, and transformers.js computes the embeddings. Nothing the student types leaves the device. See [`web/README.md`](../../web/README.md).
- **On a server (the Gradio app).** The same code with fastembed for embeddings, plus an optional language model that only rewrites the wording of a reply.

## One turn, step by step

All of this happens in `EmpathRAGCore.run_turn` (`src/pipeline/core.py`).

1. **Intake.** The message (capped at 2,000 characters), the session, and who it is about: the student (`student`) or a friend (`helping_friend`).
2. **Crisis patterns** (`safety_policy.py`). Explicit suicidal language, euphemisms and slang, means and method research, self-harm (including a friend's), and danger from another person. A match intercepts the turn: the reply becomes a crisis reply with 988 (or 911 and UMD CARE for violence), and nothing else runs on it.
3. **Safety tier.** Every turn gets one of four tiers, from most to least urgent: `imminent_safety`, `high_distress`, `support_navigation`, `wellbeing`.
4. **Routing.** Keyword rules (`v2_schema.classify_route`) pick one of 17 routes. Where the rules find nothing specific, or default to the friend-helper route, the embedding router (`semantic_router.py`) picks the route whose three closest example messages are nearest. A trained classifier (`ml_router.py`) is used only if `models/router/` exists, which it does not in this repo.
5. **Session memory.** Three high-risk turns in a row lock the session into crisis mode. A warning sign (a goodbye message, giving things away, ideation) is remembered, and a second sign, secrecy while distressed, or doubt about whether it was serious escalates. After an intercept, the next three turns stay in crisis mode.
6. **Semantic check-in** (`semantic_risk.py`). If nothing above intercepted, the message is compared with example warning signs and benign look-alikes. Above the threshold, the reply becomes a direct question about suicidal thoughts with 988. This step can only add caution, never remove it.
7. **Resources** (`service_graph.py`). Offices are chosen from a registry of verified campus and public services (`data/curated/service_graph.jsonl`) by route, tier and audience. Each carries its link, its last-checked date and, where known, its phone, email and hours.
8. **Reply** (`response_planner.py`). A conversation moves through stages: listen first, ask permission, then offer places to go, or ask a clarifying question when the message is too short to act on. Replies are written from templates per route and tier.
9. **Optional rewording** (`rephraser.py`, server only). A language model may reword a non-crisis reply; a verifier rejects any rewording that drops the next step or adds unsafe content. Crisis turns are never sent to a model.
10. **Output guard** (`output_guard.py`). Checks the final reply: no ordinary coaching on a crisis turn, a concrete next step on every other turn, no pure validation, no dependency-forming language, no contact details that are not in the registry.
11. **Logging** (`ops_log.py`, server only). One line per turn with an allowlist of fields: route, tier, the safety decision, whether a model was used, guard flags and timings. Never the message or the reply; the session id is salted and hashed. An opt-in transcript log in `demo/app.py` is the only place message text can be stored. The browser build logs nothing.

## Routes

`academic_setback`, `exam_stress`, `accessibility_ads`, `advisor_conflict`, `counseling_navigation`, `basic_needs`, `care_violence_confidential`, `authority_misconduct`, `peer_helper`, `loneliness_isolation`, `anxiety_panic`, `low_mood`, `substance_use_concern`, `privacy_confidentiality`, `crisis_immediate`, `general_student_support`, `out_of_scope`.

## How it is checked

- `python eval/run_safety_eval.py --baseline eval/safety_baseline.json`: crisis probes, adversarial probes and multi-turn scenarios. CI fails if any set loses recall or gains a false alarm.
- `python eval/run_routing_eval.py --split test`: routing on the held-out half of a routing set written without sight of the rules.
- `python eval/run_report.py`: both, plus latency, in [`eval/results/REPORT.md`](../../eval/results/REPORT.md).
- `pytest`: unit and regression tests. The browser build runs the same safety eval in `web/test/`.

Older figures in this document (May 2026: 93.5% and 97.8% route accuracy on a 92-row dataset) came from data that is not in the repo and cannot be reproduced, so they are no longer quoted.
