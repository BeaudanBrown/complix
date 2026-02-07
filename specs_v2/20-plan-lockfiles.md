# Locked plan artifacts (world/tasks) and regen semantics

This section defines the plan artifacts and their “lockfile semantics”.

## Artifacts

Proposed files:

- `.complix/plan/plan.lock.json` — metadata and hashes
- `.complix/plan/world.json` — authoritative architecture + API surface
- `.complix/plan/tasks.json` — list of leaf implementation tasks (optional if derivable)

The key principle: **leaf chunks treat `world.json` as authoritative context**.

## `plan.lock.json`

Stores:

- `version`: schema version for plan format
- `generated_at`: timestamp
- `planner_model`: optional, for audit
- `plan_inputs_hash`: hash of upstream planning inputs (goals/constraints)
- `world_hash`: hash of `world.json`

### Staleness detection

On `build` (without regen):

- Recompute `plan_inputs_hash` from upstream planning inputs.
- If it differs from the locked value:
  - default: **warn** and continue using locked plan
  - optional: `--plan-strict` to error

Rationale: you want stable outputs by default, but a gentle reminder when the plan no longer matches the source goals.

## `world.json` (authoritative “world definition”)

The world should capture what leaf chunks need to be consistent:

### Minimum fields

- `language`: e.g., rust / ts / python
- `project_structure`:
  - modules/files, purpose, ownership
- `api_surface`:
  - types (names + fields)
  - functions (name + signature + owner module)
  - constants/config keys
- `allowed_dependencies`:
  - crates/packages allowed
  - optional version constraints
- `invariants`:
  - determinism rules (hashing algorithms, canonical formatting)
  - IO boundaries

### Notes

- The plan may include “intent/behavior notes” for each symbol.
- Names/signatures are **frozen** unless `--regen-plan` is invoked.

## `tasks.json` (leaf task list)

Each task is a small, cacheable unit. Typical task types:

- implement one function
- implement one module (small)
- generate one config file

Example task record:

```json
{
  "task_id": "rust::src/parser.rs::parse_cplx",
  "kind": "impl_function",
  "owner_file": "src/parser.rs",
  "symbol": "parse_cplx",
  "signature": "fn parse_cplx(input: &str) -> Result<Vec<Chunk>>",
  "depends_on": ["Chunk", "ChunkKind"]
}
```

## Regen triggers

### Manual regen

Introduce an explicit command/flag:

- `complix build --regen-plan`
  - regenerates `world.json` and `tasks.json`
  - regenerates `specs/generated/tasks.cplx`

### No automatic regen by default

Automatic regen undermines determinism and predictability. The plan is a lockfile.
