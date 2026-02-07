# Validation & repair: deterministic gates

Even without running full language toolchains inside Complix, you can enforce key invariants.

## MVP validators (language-agnostic)

1. **Chunk output well-formedness**
   - output exists
   - not empty (unless allowed)
   - no unexpected markdown fences when code expected

2. **Target file presence**
   - for chunks with `target=...`, ensure output will be written

3. **Plan adherence (symbol presence)**
   - scan leaf output for references to symbols not in locked world (heuristic)
   - scan for declared symbol name/signature being modified (heuristic)

Heuristics are acceptable for MVP but should be made stronger over time.

## Stronger validators (language-aware, later)

- Parse AST and extract exported/public API surface.
- Compare against locked world for exact match.
- Detect unknown imports/dependencies.

## Repair strategy

Avoid “rewrite the whole file” prompts.

Preferred pattern:

1. validator produces structured diagnostics
2. a repair prompt is created for the smallest failing unit
3. apply targeted patch

Strict freezing simplifies repair: most failures become “fix the implementation” rather than “rethink the API”.
