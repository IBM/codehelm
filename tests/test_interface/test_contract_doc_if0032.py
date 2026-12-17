"""Checks that interface/contracts/if-0032-contract.md agrees with if-0032-openapi-draft.yaml.

The OpenAPI file is the contract. The doc is a reading aid, so these tests fail when the doc
drifts: endpoint table, the two state diagrams, the error table and the examples it links.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

CONTRACTS = Path(__file__).resolve().parents[2] / "interface" / "contracts"
DOC = CONTRACTS / "if-0032-contract.md"
SPEC = CONTRACTS / "if-0032-openapi-draft.yaml"
EXAMPLES = CONTRACTS / "examples" / "requests.json"


@pytest.fixture(scope="module")
def doc() -> str:
    return DOC.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def spec() -> dict:
    return yaml.safe_load(SPEC.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def examples() -> dict:
    return json.loads(EXAMPLES.read_text(encoding="utf-8"))


def table_rows(doc: str, header_start: str) -> list[list[str]]:
    """Cells of the markdown table whose header row starts with `header_start`."""
    lines = doc.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(header_start):
            rows = []
            for row in lines[i + 2 :]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip().strip("|").split("|")])
            return rows
    raise AssertionError(f"table starting {header_start!r} not found")


def mermaid_blocks(doc: str) -> list[str]:
    return re.findall(r"```mermaid\n(.*?)```", doc, flags=re.S)


def diagram_edges(block: str) -> set[tuple[str, str]]:
    edges = set()
    for line in block.splitlines():
        m = re.match(r"\s*(\[\*\]|[A-Z_]+)\s*-->\s*(\[\*\]|[A-Z_]+)", line)
        if m:
            edges.add((m.group(1), m.group(2)))
    return edges


def diagram_states(block: str) -> set[str]:
    states = set()
    for line in block.splitlines():
        m = re.match(r"\s*(\[\*\]|[A-Z_]+)\s*-->\s*(\[\*\]|[A-Z_]+)", line)
        if m:
            states.update(s for s in m.groups() if s != "[*]")
    return states


# ---------------------------------------------------------------- endpoints


def test_endpoint_table_matches_openapi(doc, spec):
    rows = table_rows(doc, "| Operation | Method and path")
    in_doc = {r[0]: r[1].strip("`") for r in rows}
    in_spec = {}
    for path, item in spec["paths"].items():
        for method, operation in item.items():
            in_spec[operation["operationId"]] = f"{method.upper()} {path}"
    for name, text in in_doc.items():
        base = text.split("?")[0].split(" ", 1)
        assert f"{base[0]} {base[1]}" == in_spec[name], name
    assert set(in_doc) == set(in_spec)


# ---------------------------------------------------------------- state diagrams


def test_status_diagram_matches_enum(doc, spec):
    status = set(spec["components"]["schemas"]["RemediationResult"]["properties"]["status"]["enum"])
    block = next(b for b in mermaid_blocks(doc) if "ACCEPTED" in b and "RUNNING" in b)
    assert diagram_states(block) == status


def test_policy_diagram_matches_enum(doc, spec):
    policy = set(
        spec["components"]["schemas"]["RemediationResult"]["properties"]["policy_state"]["enum"]
    )
    block = next(b for b in mermaid_blocks(doc) if "NOT_EVALUATED" in b)
    assert diagram_states(block) == policy


# The transitions are the plan section 5.5 state machines. Pinned here so an edit to either the
# doc or the plan shows up as a failing test and has to be made on purpose.
STATUS_EDGES = {
    ("[*]", "ACCEPTED"),
    ("ACCEPTED", "RUNNING"),
    ("RUNNING", "NOT_REPRODUCED"),
    ("RUNNING", "REMEDIATED"),
    ("RUNNING", "EXHAUSTED"),
    ("RUNNING", "NO_ADMISSIBLE_REPAIR"),
    ("RUNNING", "ERROR"),
    ("ACCEPTED", "CANCELLED"),
    ("RUNNING", "CANCELLED"),
}
POLICY_EDGES = {
    ("[*]", "NOT_EVALUATED"),
    ("NOT_EVALUATED", "PROPOSE_ADMISSIBLE"),
    ("NOT_EVALUATED", "PENDING_APPROVAL"),
    ("NOT_EVALUATED", "NOT_ADMISSIBLE"),
    ("NOT_EVALUATED", "POLICY_ERROR"),
    ("PROPOSE_ADMISSIBLE", "APPLY_ADMISSIBLE"),
    ("PROPOSE_ADMISSIBLE", "PENDING_APPROVAL"),
    ("PROPOSE_ADMISSIBLE", "NOT_ADMISSIBLE"),
    ("PROPOSE_ADMISSIBLE", "POLICY_ERROR"),
    ("PENDING_APPROVAL", "PROPOSE_ADMISSIBLE"),
    ("NOT_ADMISSIBLE", "PROPOSE_ADMISSIBLE"),
    ("POLICY_ERROR", "NOT_EVALUATED"),
    ("POLICY_ERROR", "PROPOSE_ADMISSIBLE"),
    ("APPLY_ADMISSIBLE", "[*]"),
}


def test_status_transitions_are_the_plan_transitions(doc):
    block = next(b for b in mermaid_blocks(doc) if "ACCEPTED" in b and "RUNNING" in b)
    assert diagram_edges(block) == STATUS_EDGES


def test_policy_transitions_are_the_plan_transitions(doc):
    block = next(b for b in mermaid_blocks(doc) if "NOT_EVALUATED" in b)
    assert diagram_edges(block) == POLICY_EDGES


def test_doc_has_three_diagrams(doc):
    assert len(mermaid_blocks(doc)) == 3
    assert any("sequenceDiagram" in b for b in mermaid_blocks(doc))


# ---------------------------------------------------------------- errors


def test_error_table_matches_enum_and_examples(doc, spec, examples):
    rows = table_rows(doc, "| Code | HTTP | Retryable | Where")
    declared = set(spec["components"]["schemas"]["ErrorEnvelope"]["properties"]["error_code"]["enum"])
    in_doc = {r[0].strip("`"): r for r in rows}
    assert set(in_doc) == declared
    for code, row in in_doc.items():
        example = examples["errors"][code]
        status = example["http_status"]
        assert row[1] == ("none" if status is None else str(status)), code
        assert row[2] == ("yes" if example["body"]["retryable"] else "no"), code
        assert (row[3] == "resource after 202") == (status is None), code


def test_spec_response_codes_cover_the_documented_http_statuses(doc, spec):
    """Every HTTP status in the error table appears on at least one operation."""
    documented = {r[1] for r in table_rows(doc, "| Code | HTTP | Retryable | Where") if r[1] != "none"}
    declared = set()
    for item in spec["paths"].values():
        for operation in item.values():
            declared.update(str(c) for c in operation["responses"])
    assert documented <= declared | {"401", "403", "404", "500"}, sorted(documented - declared)
    assert documented <= declared, sorted(documented - declared)


# ---------------------------------------------------------------- statements that must stay true


def test_doc_states_the_decided_rules(doc):
    assert "Results carry **references and digests only**, never code" in doc
    assert "never `APPLICABLE`" in doc or "only with `validation_level` other than `STATIC`" in doc
    assert "DEC-017" in doc and "DEC-018" in doc and "DEC-015" in doc
    assert "Not agreed by MOD-04" in doc


def test_doc_links_resolve():
    text = DOC.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#]+)\)", text):
        assert (CONTRACTS / target).exists(), target
