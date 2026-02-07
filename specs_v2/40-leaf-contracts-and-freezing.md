# Leaf chunks: strict freezing rules

Leaf chunks are where you want maximal determinism and minimal creativity.

## Inputs a leaf chunk receives

At minimum:

- the locked `world.json` (or a narrowed slice relevant to the leaf)
- the current state of the target file (if incremental edits)
- the specific task definition: symbol name + signature + location

## Rules

Leaf chunks MUST:

1. Implement only the assigned unit (e.g., one function).
2. Use only:
   - types defined in the locked world
   - functions defined in the locked world
   - allowed libraries/crates defined in the locked world
3. Not introduce new public API surface.
4. Not change any locked signature, type field name, or file ownership.

## What if a leaf needs something missing?

In strict mode, it should not “invent” new helpers. Instead it should fail in a controlled way.

MVP behavior:

- leaf emits a structured “missing dependency” report (e.g., JSON diagnostics) rather than code.
- build fails with a message instructing the user to `--regen-plan`.

Rationale: strict freezing keeps the day-to-day build coherent. Design changes are explicit.

## Narrowing context

To keep leaf prompts small and cheap:

- include only the module slice of `world.json` relevant to the file
- include only the symbol’s signature and related type defs

This enables small models at leaves.
