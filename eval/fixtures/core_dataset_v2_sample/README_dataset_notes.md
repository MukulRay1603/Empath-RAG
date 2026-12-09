# Core dataset v2: sample fixture

A tiny, synthetic slice of the core dataset v2 delivery format. It exists only so
`tests/` can check that `eval/ingest_core_dataset_v2.py` validates a delivery
folder (required files, column names, label values) without the full dataset.

- `single_turn_labeled.csv`: 2 labeled single-turn queries
- `multi_turn_scenarios.jsonl`: 1 multi-turn scenario
- `source_target_map.csv`, `risky_ambiguous_cases.csv`, `resource_profile_additions.csv`: minimal rows

All text is synthetic. No real student messages are included.
