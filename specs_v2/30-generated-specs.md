# Generated specs (`specs/generated/`) and meta chunk programming

Rather than adding a `foreach/expand` chunk kind immediately, Complix can implement “meta chunk programming” by **generating `.cplx` sources**.

## Directory

- `specs/generated/` is treated as source.
- Generated specs are overwritten during `--regen-plan`.

## Contents

Generated specs should contain:

- one chunk per leaf task
- stable chunk IDs derived from task IDs
- minimal, consistent prompting format

Example (conceptual):

```text
```cplx id=leaf_rust_src_parser_parse_chunk kind=prompt target=src/parser.rs
LOCKED WORLD:
{{chunk:world_json}}

TASK:
Implement function parse_chunk in src/parser.rs.
Signature: fn parse_chunk(...) -> ...

RULES:
- implement only this function
- do not add new public symbols
- do not change types/signatures from LOCKED WORLD
```
```

## Referencing the locked world from generated specs

Two common approaches:

1. A literal chunk in root specs that loads/embeds `world.json` content (as text) into the DAG, e.g. `world_json`.
2. A Complix-native “file include” feature (optional later).

For MVP, (1) can be implemented by having Complix expose the locked world as a synthetic chunk (e.g. `chunk:__world`).

## Stable IDs

Use deterministic chunk IDs:

- `leaf::<owner_file>::<symbol>` with sanitization
- or a hash-based suffix for long names

The goal is stable caching across runs *as long as the plan is unchanged*.

## Why generated `.cplx` is a good MVP

- No new execution semantics (no dynamic DAG expansion in memory).
- All debug tooling stays the same (chunks are first-class, inspectable).
- Leaf tasks become independently cacheable and repairable.
