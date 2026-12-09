"""Data checks for the resource registry every recommendation comes from."""

import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.service_graph import DEFAULT_SERVICE_GRAPH, load_service_graph  # noqa: E402
from pipeline.v2_schema import SafetyTier, SupportRoute  # noqa: E402

NODES = load_service_graph()


def test_registry_loads_from_any_working_directory(tmp_path):
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        assert len(load_service_graph()) == len(NODES) > 0
    finally:
        os.chdir(cwd)


def test_missing_registry_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_service_graph(tmp_path / "nope.jsonl")


def test_service_ids_are_unique():
    ids = [n.service_id for n in NODES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("node", NODES, ids=[n.service_id for n in NODES])
def test_every_service_has_provenance(node):
    assert node.source_url.startswith("https://"), node.source_url
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", node.last_verified), node.last_verified
    assert node.resource_name.strip()


@pytest.mark.parametrize("node", NODES, ids=[n.service_id for n in NODES])
def test_routes_and_tiers_are_known_labels(node):
    # "international_student" is a cross-cutting tag (the planner tracks
    # international status as a session flag, not a route), so it is allowed.
    routes = {r.value for r in SupportRoute} | {"international_student"}
    tiers = {t.value for t in SafetyTier}
    assert set(node.route_types) <= routes, set(node.route_types) - routes
    assert set(node.safety_tiers) <= tiers, set(node.safety_tiers) - tiers


def test_registry_includes_988():
    assert any("988" in (n.contact or "") for n in NODES)


def test_default_path_is_inside_repo():
    assert DEFAULT_SERVICE_GRAPH.is_relative_to(ROOT)
