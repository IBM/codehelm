"""Contract tests for the IF-0032 / SC-0032 draft (interface/contracts/if-0032-openapi-draft.yaml).

Offline. Checks that the OpenAPI file is valid, that every valid example validates, that every
invalid example fails the rule it claims to break, and that every enum value in the draft has
an example. T03 reuses the loader for the Pydantic models.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator
from openapi_spec_validator import validate

CONTRACTS = Path(__file__).resolve().parents[2] / "interface" / "contracts"
SPEC_PATH = CONTRACTS / "if-0032-openapi-draft.yaml"
EXAMPLES_PATH = CONTRACTS / "examples" / "requests.json"


@pytest.fixture(scope="module")
def spec() -> dict:
    return yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def examples() -> dict:
    return json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))


def validator_for(spec: dict, name: str) -> Draft202012Validator:
    """Validator for components/schemas/<name>; $refs resolve against the spec root."""
    schema = {"$ref": f"#/components/schemas/{name}", "components": spec["components"]}
    return Draft202012Validator(schema)


def apply_patch(body: dict, patch: dict) -> dict:
    out = copy.deepcopy(body)

    def parent_of(path: str):
        keys = path.split(".")
        node = out
        for key in keys[:-1]:
            node = node[key]
        return node, keys[-1]

    for path, value in patch.get("set", {}).items():
        node, key = parent_of(path)
        node[key] = value
    for path in patch.get("remove", []):
        node, key = parent_of(path)
        del node[key]
    return out


def sha256_of(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the OpenAPI file itself


def test_openapi_file_is_valid(spec):
    validate(spec)


def test_version_label_is_draft(spec):
    assert spec["info"]["version"] == "v1.0-draft"
    assert spec["components"]["schemas"]["RemediationRequest"]["properties"]["schema_version"][
        "const"
    ] == "v1.0-draft"


def test_probes_are_unauthenticated_and_everything_else_is_not(spec):
    assert spec["security"] == [{"DevelopmentBearer": []}]
    assert spec["paths"]["/health"]["get"]["security"] == []
    assert spec["paths"]["/ready"]["get"]["security"] == []
    for path, item in spec["paths"].items():
        if path in ("/health", "/ready"):
            continue
        for method, operation in item.items():
            assert "security" not in operation, f"{method} {path} overrides global security"


def test_request_has_no_field_that_could_skip_policy(spec):
    props = spec["components"]["schemas"]["RemediationRequest"]["properties"]
    assert spec["components"]["schemas"]["RemediationRequest"]["additionalProperties"] is False
    assert not [p for p in props if "policy" in p or "skip" in p or "bypass" in p]


# ---------------------------------------------------------------- valid examples validate


def test_valid_requests_validate(spec, examples):
    validator = validator_for(spec, "RemediationRequest")
    assert examples["valid_requests"]
    for name, item in examples["valid_requests"].items():
        errors = list(validator.iter_errors(item["body"]))
        assert not errors, f"{name}: {[e.message for e in errors]}"


def test_valid_results_validate(spec, examples):
    validator = validator_for(spec, "RemediationResult")
    for name, item in examples["valid_results"].items():
        errors = list(validator.iter_errors(item["body"]))
        assert not errors, f"{name}: {[e.message for e in errors]}"


def test_valid_lists_validate(spec, examples):
    validator = validator_for(spec, "RemediationList")
    for name, item in examples["valid_lists"].items():
        errors = list(validator.iter_errors(item["body"]))
        assert not errors, f"{name}: {[e.message for e in errors]}"


def test_valid_authorization_requests_validate(spec, examples):
    validator = validator_for(spec, "AuthorizationRequest")
    for name, item in examples["authorization_requests"]["valid"].items():
        errors = list(validator.iter_errors(item["body"]))
        assert not errors, f"{name}: {[e.message for e in errors]}"


def test_error_examples_validate(spec, examples):
    validator = validator_for(spec, "ErrorEnvelope")
    for code, item in examples["errors"].items():
        assert item["body"]["error_code"] == code
        errors = list(validator.iter_errors(item["body"]))
        assert not errors, f"{code}: {[e.message for e in errors]}"


# ---------------------------------------------------------------- invalid examples fail


def test_invalid_requests_fail(spec, examples):
    validator = validator_for(spec, "RemediationRequest")
    base = examples["valid_requests"][examples["invalid_requests_base"]]["body"]
    assert examples["invalid_requests"]
    for name, item in examples["invalid_requests"].items():
        body = apply_patch(base, item["patch"])
        assert list(validator.iter_errors(body)), f"{name} should fail: {item['violates']}"


def test_invalid_gate_fail_requests_fail(spec, examples):
    validator = validator_for(spec, "RemediationRequest")
    base = examples["valid_requests"]["gate_fail"]["body"]
    for name, item in examples["invalid_gate_fail_requests"].items():
        body = apply_patch(base, item["patch"])
        assert list(validator.iter_errors(body)), f"{name} should fail: {item['violates']}"


def test_invalid_results_fail(spec, examples):
    validator = validator_for(spec, "RemediationResult")
    for name, item in examples["invalid_results"].items():
        base = examples["valid_results"][item["base"]]["body"]
        body = apply_patch(base, item["patch"])
        assert list(validator.iter_errors(body)), f"{name} should fail: {item['violates']}"


def test_invalid_authorization_requests_fail(spec, examples):
    validator = validator_for(spec, "AuthorizationRequest")
    for name, item in examples["authorization_requests"]["invalid"].items():
        assert list(validator.iter_errors(item["body"])), f"{name} should fail: {item['violates']}"


# ---------------------------------------------------------------- coverage and consistency


def test_every_status_and_policy_state_has_an_example(spec, examples):
    result_props = spec["components"]["schemas"]["RemediationResult"]["properties"]
    bodies = [i["body"] for i in examples["valid_results"].values()]
    for field in ("status", "policy_state", "patch_disposition"):
        declared = set(result_props[field]["enum"])
        seen = {b[field] for b in bodies}
        assert declared <= seen, f"{field}: no example for {sorted(declared - seen)}"


def test_validation_levels_have_examples_except_reserved_external(spec, examples):
    seen = {i["body"].get("validation_level") for i in examples["valid_results"].values()}
    assert {"STATIC", "TESTED_LOCAL"} <= seen
    # TESTED_EXTERNAL (case 3) is reserved, not built in v1: no example required.


def test_every_trigger_type_is_allowed_by_the_schema(spec):
    declared = set(spec["components"]["schemas"]["Trigger"]["properties"]["type"]["enum"])
    assert declared == {
        "MOD02_FINDING",
        "MOD06_FINDING",
        "TEST_FAILURE",
        "QUALITY_CHECK",
        "OPERATIONAL_ALERT",
        "GATE_FAIL",
    }


def test_every_error_code_has_an_example(spec, examples):
    declared = set(spec["components"]["schemas"]["ErrorEnvelope"]["properties"]["error_code"]["enum"])
    assert declared == set(examples["errors"]), sorted(declared ^ set(examples["errors"]))


def test_retryable_flags_match_the_plan(examples):
    retryable = {c for c, i in examples["errors"].items() if i["body"]["retryable"]}
    assert retryable == {"CAPACITY_EXCEEDED", "INTERNAL_ERROR", "EVIDENCE_UNAVAILABLE"}


def test_operate_example_uses_execution_stage_code(examples):
    body = examples["valid_requests"]["operate_triggered_mod06_finding"]["body"]
    assert body["trigger"]["origin_stage"] == "OPERATE"
    assert body["context"]["lifecycle_stage"] == "CODE"


def test_unresolved_follows_the_plan_definition(examples):
    """unresolved is false only for CANCELLED and for REMEDIATED + APPLY_ADMISSIBLE."""
    for name, item in examples["valid_results"].items():
        body = item["body"]
        resolved = body["status"] == "CANCELLED" or (
            body["status"] == "REMEDIATED" and body["policy_state"] == "APPLY_ADMISSIBLE"
        )
        assert body["unresolved"] is (not resolved), name


def test_only_applicable_results_carry_apply_ref(examples):
    for name, item in examples["valid_results"].items():
        body = item["body"]
        assert ("apply_ref" in body) == (body["patch_disposition"] == "APPLICABLE"), name


def test_static_results_are_never_applicable(examples):
    for name, item in examples["valid_results"].items():
        body = item["body"]
        if body.get("validation_level") == "STATIC":
            assert body["patch_disposition"] != "APPLICABLE", name


def test_no_example_result_contains_code(examples):
    """Results carry digests and references only, never candidate or patch bodies."""
    forbidden = {"content", "code", "original_code", "final_code", "diff", "patch"}
    for name, item in examples["valid_results"].items():
        assert not (forbidden & set(item["body"])), name


def test_inline_candidate_digest_matches_its_content(examples):
    for name, item in examples["valid_requests"].items():
        candidate = item["body"]["candidate"]
        if "content" in candidate:
            assert candidate["digest"] == sha256_of(candidate["content"]), name


def test_result_digests_agree_with_attempts(examples):
    for name, item in examples["valid_results"].items():
        body = item["body"]
        attempts = body.get("attempts") or []
        digests = body.get("digests") or {}
        if attempts and "original" in digests:
            assert attempts[0]["candidate_digest"] == digests["original"], name
        if body["status"] == "REMEDIATED" and attempts and "repaired" in digests:
            assert attempts[-1]["candidate_digest"] == digests["repaired"], name
            assert attempts[-1]["passed"] is True, name


def test_remediated_results_have_a_policy_outcome_when_evaluated(examples):
    for name, item in examples["valid_results"].items():
        body = item["body"]
        if body["policy_state"] != "NOT_EVALUATED":
            assert body.get("policy_outcomes"), name


def test_remediated_sessions_always_keep_a_patch_ref(examples):
    """DEC-017: REMEDIATED is never NONE and always has patch_ref, whatever the policy state."""
    seen_states = set()
    for name, item in examples["valid_results"].items():
        body = item["body"]
        if body["status"] != "REMEDIATED":
            assert body["patch_disposition"] == "NONE", name
            assert "patch_ref" not in body, name
            continue
        seen_states.add(body["policy_state"])
        assert body["patch_disposition"] in ("REVIEW_ONLY", "APPLICABLE"), name
        assert body["patch_ref"], name
    assert {"PENDING_APPROVAL", "NOT_ADMISSIBLE", "POLICY_ERROR"} <= seen_states
