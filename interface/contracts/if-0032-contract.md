# IF-0032 / SC-0032 Remediation Workflow: contract notes (v1.0-draft)

Status: **DRAFT proposed by MOD-07** (contract owner, ICD §2 and §3.1). Not agreed by MOD-04. Machine-readable contract: [`if-0032-openapi-draft.yaml`](if-0032-openapi-draft.yaml). Examples: [`examples/requests.json`](examples/requests.json). Design source: `MOD7_MOD4_integration_plan.md` §5 (repository root, two levels up).

If this file and the OpenAPI file disagree, the OpenAPI file wins and this file is wrong. `tests/test_interface/test_contract_doc_if0032.py` checks the endpoint table, the two state lists and the error table against the OpenAPI file.

Endpoint paths, transport and authentication are not consortium-frozen (ICD §1). HTTP Bearer is a development adapter only.

## 1. Scope in one paragraph

MOD-04 asks MOD-07 to repair **one Python source file** (v1). MOD-07 validates, repairs and revalidates it, registers the report and the before/after patch in MOD-13, and asks MOD-12 whether the repair may be applied automatically. MOD-07 never modifies a running workload and never promotes a candidate. MOD-04 re-introduces an applicable patch as a new revision through its own build, test and gate sequence. MOD-07 works at CODE and TEST only. An OPERATE or MONITOR event can only trigger a request. It does not make MOD-07 act at runtime.

## 2. Endpoints

| Operation | Method and path | Success |
|---|---|---|
| submitRemediation | `POST /api/v1/remediations` | 202 (new), 200 (same id, same body) |
| listRemediations | `GET /api/v1/remediations?run_id=…&unresolved=true` | 200 |
| getRemediation | `GET /api/v1/remediations/{remediation_id}` | 200 |
| authorizeRemediation | `POST /api/v1/remediations/{remediation_id}/authorizations` | 202 (new), 200 (same id, same body) |
| cancelRemediation | `POST /api/v1/remediations/{remediation_id}/cancel` | 200 |
| health | `GET /health` | 200, unauthenticated probe |
| ready | `GET /ready` | 200 or 503, unauthenticated probe |

The long-running work is asynchronous: submit returns 202 with the resource, and MOD-04 polls `GET`. All connections start from MOD-04's side. MOD-07 needs no inbound endpoint into MOD-04's cluster. An optional completion event can be added later without changing this contract.

## 3. The two status axes

`status` is the technical outcome of the repair. `policy_state` is the MOD-12 outcome. They are separate on purpose: a hard policy FAIL and "needs an external approval" mean different things to MOD-04.

`patch_disposition` follows both (DEC-015, DEC-017):

- `APPLICABLE`: only in `APPLY_ADMISSIBLE`, only with `validation_level` other than `STATIC`. Only here is `apply_ref` present.
- `REVIEW_ONLY`: every other state of a `REMEDIATED` session. A `patch_ref` is present. The repair is a proposal for a developer to review.
- `NONE`: no repair exists. No `patch_ref`, no `apply_ref`.

Results carry **references and digests only**, never code. A non-admissible repair is returned as a reference.

### 3.1 `status` states

```mermaid
stateDiagram-v2
    [*] --> ACCEPTED
    ACCEPTED --> RUNNING
    RUNNING --> NOT_REPRODUCED: initial candidate passes the profile
    RUNNING --> REMEDIATED: validators pass after repair
    RUNNING --> EXHAUSTED: iteration limit
    RUNNING --> NO_ADMISSIBLE_REPAIR: empty repair
    RUNNING --> ERROR: technical failure (incl. evidence registration)
    ACCEPTED --> CANCELLED
    RUNNING --> CANCELLED
```

`NOT_REPRODUCED` means every validator in the profile passed on the original candidate. It does **not** mean the triggering finding is resolved, because the profile may not test it. With `validation_level = STATIC` it says very little. The session stays unresolved.

Clients must tolerate new `status` values (for example a state for externally run tests, reserved case 3).

### 3.2 `policy_state` states

```mermaid
stateDiagram-v2
    [*] --> NOT_EVALUATED
    NOT_EVALUATED --> PROPOSE_ADMISSIBLE: PROPOSE = PASS/EXCEPTION
    NOT_EVALUATED --> PENDING_APPROVAL: PROPOSE = FAIL with approval required_actions (to confirm)
    NOT_EVALUATED --> NOT_ADMISSIBLE: PROPOSE = FAIL (no approval path)
    NOT_EVALUATED --> POLICY_ERROR: error, fail-closed
    PROPOSE_ADMISSIBLE --> APPLY_ADMISSIBLE: authorization, APPLY = PASS/EXCEPTION
    PROPOSE_ADMISSIBLE --> PENDING_APPROVAL: APPLY = FAIL with approval required_actions (to confirm)
    PROPOSE_ADMISSIBLE --> NOT_ADMISSIBLE: APPLY = FAIL
    PROPOSE_ADMISSIBLE --> POLICY_ERROR: APPLY error, fail-closed
    PENDING_APPROVAL --> PROPOSE_ADMISSIBLE: authorization with new evidence, re-evaluated
    NOT_ADMISSIBLE --> PROPOSE_ADMISSIBLE: authorization with new exception evidence, re-evaluated
    POLICY_ERROR --> NOT_EVALUATED: retry after a failed PROPOSE
    POLICY_ERROR --> PROPOSE_ADMISSIBLE: retry after a failed APPLY
    APPLY_ADMISSIBLE --> [*]
```

Rules:

- `policy_state` leaves `NOT_EVALUATED` only when `status = REMEDIATED` and the evidence registration succeeded.
- A re-evaluation after new evidence always uses a new MOD-12 request id. An unchanged body replays.
- `NOT_ADMISSIBLE` is not a dead end technically, but MOD-07 re-evaluates only when MOD-04 sends new evidence through `authorizations`. MOD-07 never loops on its own.
- Every transition is persisted before the next external call.
- **Open (T04):** who triggers the `POLICY_ERROR` retries, and whether an authorization is accepted in `POLICY_ERROR` or in `NOT_EVALUATED` before the first PROPOSE finishes. The 409 `REMEDIATION_STATE_CONFLICT` rule today says only: refused when `status` is not `REMEDIATED`, or `policy_state` is already `APPLY_ADMISSIBLE`.
- "FAIL with approval required_actions" depends on MOD-12 (Q-M12-12). The `required_actions` value in the examples is illustrative.

### 3.3 `unresolved`

`unresolved` is true for every session except `CANCELLED` and a session with `patch_disposition = APPLICABLE` (a `REMEDIATED` session in `APPLY_ADMISSIBLE`). So `NOT_REPRODUCED`, `EXHAUSTED`, `NO_ADMISSIBLE_REPAIR`, `ERROR`, a `REMEDIATED` session short of `APPLY_ADMISSIBLE` and every non-terminal state are unresolved. This is a proposal (Q-M4-5): MOD-04 decides which of these stop the line.

## 4. Sequence

```mermaid
sequenceDiagram
    participant M4 as MOD-04 (Argo step)
    participant S as MOD-07 service
    participant M13 as MOD-13
    participant V as Validators (sandbox) + Repair
    participant M12 as MOD-12 IF-0003
    participant Dev as Developer tooling (MOD-01)

    M4->>S: POST /remediations (SC-0032, remediation_id, run_id, refs)
    S-->>M4: 202 ACCEPTED
    S->>M13: IF-0071 resolve finding + evidence
    S->>S: resolve candidate, verify digest
    loop validate-repair-revalidate
        S->>V: validate / repair
    end
    S->>M13: IF-0070 register report + before/after patch (always)
    alt registration failed
        S->>S: status ERROR (retryable), no MOD-12 call
    else policy applies (default)
        S->>M12: PROPOSE (run_id, evidence_refs)
        M12-->>S: decision + AR-0039 (registered by MOD-12)
        S->>M13: IF-0070 register remediation-state record (refs AR-0039)
    end
    M4->>S: GET /remediations/{id} (poll)
    S-->>M4: status REMEDIATED, policy PROPOSE_ADMISSIBLE, patch REVIEW_ONLY, patch_ref
    Dev->>M13: IF-0071 resolve patch_ref for review
    M4->>S: POST /remediations/{id}/authorizations (authorization_id, approval ref)
    S->>M12: APPLY (new evidence set incl. PROPOSE AR-0039 + approval, new request_id)
    M12-->>S: decision + AR-0039
    S->>M13: IF-0070 register remediation-state record
    M4->>S: GET /remediations/{id}
    S-->>M4: policy APPLY_ADMISSIBLE, patch APPLICABLE, apply_ref
    M4->>M4: re-introduce candidate (new revision), run build/test/lifecycle gates via MOD-12
```

The EVIDX is not on this path. MOD-07 passes `evidence_refs` to MOD-12. If MOD-12 or MOD-13 require an EVIDX, MOD-04 creates it (IF-0072) and passes its id in the `authorizations` call.

## 5. Validation cases

`validation_profile` is a name that selects how a repaired candidate is checked. The tests belong to the end user and are not authored by MOD-07.

| Case | Tests | Where they run | `validation_level` | v1 |
|---|---|---|---|---|
| 1 | None supplied | MOD-07: syntax and static validators only | `STATIC` | Built (fallback) |
| 2 | Supplied by the end user as a versioned reference with a digest | MOD-07 sandbox | `TESTED_LOCAL` | Built |
| 3 | Held and run in another module | Another module | `TESTED_EXTERNAL` | Not built, design kept open |

A `STATIC` result is never `APPLICABLE`. Whether case 2 tests are registered behind the profile name or sent per request is open (DEC-016, Q-M4-4). The schema has no `test_ref` field today.

## 6. Errors

Envelope: `{error_code, message, remediation_id, run_id, retryable}`. `message` never contains tokens or candidate code. A technical error never becomes an approval.

Request-only checks fail with 4xx at submit. Codes that need a fetch (candidate, digest, evidence) surface **after 202** as `status = ERROR` with an `error` envelope on the resource (DEC-018).

| Code | HTTP | Retryable | Where |
|---|---|---|---|
| `AUTHENTICATION_REQUIRED` | 401 | no | request |
| `AUTHENTICATION_INVALID` | 401 | no | request |
| `REMEDIATION_FORBIDDEN` | 403 | no | request |
| `REQUEST_VALIDATION_ERROR` | 422 | no | request |
| `REMEDIATION_ID_CONFLICT` | 409 | no | request |
| `AUTHORIZATION_ID_CONFLICT` | 409 | no | request |
| `CANDIDATE_UNSUPPORTED` | 422 | no | request |
| `CANDIDATE_UNRESOLVABLE` | none | no | resource after 202 |
| `CANDIDATE_DIGEST_MISMATCH` | none | no | resource after 202 |
| `EVIDENCE_UNAVAILABLE` | none | yes | resource after 202 |
| `VALIDATOR_PROFILE_UNKNOWN` | 422 | no | request |
| `CONTEXT_NOT_ALLOWED` | 422 | no | request |
| `CAPACITY_EXCEEDED` | 429 | yes | request |
| `INTERNAL_ERROR` | 500 | yes | request |
| `REMEDIATION_NOT_FOUND` | 404 | no | request |
| `REMEDIATION_STATE_CONFLICT` | 409 | no | request |

`REMEDIATION_NOT_FOUND` and `REMEDIATION_STATE_CONFLICT` were chosen by MOD-07 (DEC-018) and are not yet seen by MOD-04.

## 7. Idempotency

- **Submit:** same `remediation_id` and same canonical body gives the same resource (202, then 200). Canonical body is the request JSON in RFC 8785 (JCS) form, hashed with SHA-256. Same id with a different body gives 409 `REMEDIATION_ID_CONFLICT`. The `remediation_id` format is open (Q-M4-10).
- **Authorizations:** same `authorization_id` and body gives the same outcome and no second MOD-12 call. A different body gives 409 `AUTHORIZATION_ID_CONFLICT`.

## 8. Security and limits

- Authenticated service identity on every route except `/health` and `/ready`. Only the MOD-04 identity (or an authorised development workflow) may create sessions or call `authorizations`. Others get 403. Token provisioning and scopes are to be agreed (Q-M4-1).
- Request values are checked, not trusted. A value that would weaken validation or policy (a profile with fewer validators, a loosened limit, an unknown assurance profile) is rejected. `constraints` can only tighten the deployment limits.
- No request field may disable or bypass the MOD-12 evaluation.
- `source_ref.uri` is resolved only through an allow-list of schemes and hosts. `path` is one relative `.py` file with no `..`.
- MOD-07's outbound credentials (MOD-12, MOD-13, model) are separate from inbound ones and are never visible to candidate execution.

## 9. Evidence-creating and transient

| Item | Kind | Notes |
|---|---|---|
| Remediation report (attempt metadata, validation outcomes, digests) | **Evidence** | Registered in MOD-13 (IF-0070) before any MOD-12 call. Digests only, no code bodies in the report. |
| Before/after patch | **Evidence** | Registered in MOD-13. Resolved by developer tooling through `patch_ref`. Sensitive by default. |
| Remediation-state records | **Evidence** | A new linked record for every status or policy-state change, referencing the previous one and the AR-0039 reference. MOD-07 does not re-register the decision itself. |
| AR-0039 policy decision | **Evidence, registered by MOD-12** | MOD-07 only references it. |
| The session resource (`GET`) | Transient | Kept while `unresolved` and for a deployment-set period afterwards (default to be agreed). |
| Candidate source and intermediate attempts | Transient | Held in the sandbox working directory for the session. Only digests appear in results and logs. |
| Tokens and candidate code | Never logged | |

Persisted findings are never silently modified.

## 10. Versioning

`/api/v1` and `schema_version: v1.0-draft` until consortium freeze (ICD §6). Additive-only changes within a major version. Clients tolerate unknown response fields and unknown enum values. Requests are strict: unknown fields are rejected.

## 11. Provisional values

These depend on open questions and are marked PROVISIONAL in the OpenAPI file: `requested_action` values, `context.lifecycle_stage` values (only `TEST` has a MOD-12 rule today), `context.assurance_profile` values, the `remediation_id` format, how tests reach MOD-07, and the `authorizations` fields. See `tracking/QUESTIONS.md`.
