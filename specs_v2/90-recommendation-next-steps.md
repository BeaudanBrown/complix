# Recommendation and next steps for this repo

This note relates the v2 design to the current repository state.

## Current state (observed symptoms)

The generated Rust output currently shows typical early-stage drift:

- parser expects a different fence format than the specs define
- prompt config types/signatures do not match desired behavior
- hashing is nondeterministic (DefaultHasher)
- CLI flags requested by specs are missing

These failures are exactly what locked planning + strict leaves are meant to prevent.

## Implementation approach options

### Option 1 — Adapt existing specs (recommended)

Pros:

- preserves history and intent already captured in `specs/`
- incremental: you can introduce plan locking and spec generation without throwing away work

Cons:

- you’ll need to restructure some existing `.cplx` chunks around the new plan layer

### Option 2 — Generate a new v2 spec set and deprecate v1

Pros:

- clean slate; less baggage

Cons:

- higher risk of reintroducing early mistakes; more churn

### Option 3 — Implement features directly in Rust first, then dogfood

Pros:

- fastest path to a working compiler/build core
- once stable, you can use Complix to re-implement itself (“dogfooding”)

Cons:

- delays validation of the v2 `.cplx` workflow

## Suggested path

Start by adapting existing specs:

1. Add plan lock artifacts and `--regen-plan` behavior.
2. Implement plan generation (world/tasks) as a small, explicit set of chunks.
3. Add spec emission to `specs/generated/`.
4. Move function-level generation to leaf chunks driven by the emitted tasks.

Once that loop works, add deeper validators and (later) optional exec/template features.
