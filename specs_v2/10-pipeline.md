# Complix v2 pipeline: from `.cplx` to final outputs

This describes the expected end-to-end flow.

## Inputs

- `specs/`: human-written `.cplx` sources (“root specs”).
- `specs/generated/`: machine-generated `.cplx` sources emitted from a locked plan.
- `.complix/plan/*`: locked plan artifacts (authoritative “world”).
- `.complix/run/*`: cache / run store for chunk outputs.

## Outputs

- Generated project files under `out/` (or other configured output dir): source code, configs, docs, etc.

## Phases

### Phase A — Parse and build DAG

1. Scan `specs/` recursively for `.cplx`.
2. Parse chunks from fenced blocks whose info string begins with `cplx`.
3. Build dependency edges from interpolations like `{{chunk:<id>}}`.
4. Validate DAG topology (no cycles) and references.

### Phase B — Plan acquisition (locked)

Complix distinguishes between:

- **Planning chunks**: produce the plan artifacts.
- **Implementation chunks**: consume a locked plan.

Default behavior:

- If `.complix/plan/world.json` exists and is not being regenerated, use it.

Regeneration behavior:

- With an explicit flag (e.g. `--regen-plan`), run the planning chunks and overwrite the plan artifacts.

### Phase C — Generate `.cplx` tasks (spec emission)

From `world.json` (and optionally `tasks.json`), Complix produces:

- `specs/generated/tasks.cplx` containing leaf chunks.

This is “meta chunk programming” without introducing new chunk kinds: the system simply produces more source specs.

### Phase D — Execute build graph

1. Compute content hashes for each node (chunk content + config + upstream hashes).
2. Identify dirty nodes.
3. Evaluate dirty nodes in topological order:
   - literal: pass-through
   - stitch: interpolate dependency outputs
   - prompt: call LLM, then store output
4. Materialize nodes with `target=` into the output directory.
5. Persist run store.

### Phase E — Validation (deterministic, inside Complix)

Even if full compilation/typechecking is out-of-loop initially, Complix should perform deterministic checks that prevent plan drift:

- leaf outputs must not introduce unknown public symbols
- leaf outputs must not change locked signatures/types
- leaf outputs must not reference symbols not declared in the plan

These validations should fail fast with actionable diagnostics.

## Incremental builds

- Leaf granularity is key: if each function is its own chunk, only that function’s chunk is dirty.
- The plan is a separate “locked” layer: leaf chunks are stable across runs until you regenerate the plan.
