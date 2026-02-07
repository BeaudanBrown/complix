# Complix v2: locked planning + generated specs (overview)

This folder describes a proposed “v2” foundation for Complix.

The goal is to make LLM-assisted generation scale to complex outputs (code or structured text) while avoiding nondeterministic drift in names/types/APIs.

## Core idea

Use a **cascading pipeline**:

1. **High-level goals** (human-written)
2. **Planning** (LLM) → produces a structured “world description” (architecture, API surface)
3. **Freeze / lock** the world description (manual regen)
4. **Emit generated `.cplx` specs** from the locked plan (one leaf chunk per small task)
5. **Leaf chunks implement tiny units** (e.g., one function), strictly constrained to the locked plan
6. **Deterministic validation** catches drift; optional targeted repair loops

In practice, this behaves like a compiler/build system with explicit “design regeneration” moments.

## Why this approach

LLMs are nondeterministic. Real projects require stable identifiers (function names, types, file paths). The solution is not to “avoid naming”; it’s to:

- allow creativity in a dedicated planning phase,
- then **freeze** the chosen structure so downstream work is consistent and cheap.

This provides:

- **determinism by default** (stable APIs until you regenerate),
- **small-model friendliness** at the leaves,
- **scalability** (tasks can be very granular and cached independently),
- **generalization** beyond code (world = schema, tasks = sections).

## Terminology

- **Plan / World**: a structured description of the architecture and allowed symbols.
- **Lockfile semantics**: the plan is reused until explicit regeneration.
- **Generated specs**: `.cplx` created from the plan, typically under `specs/generated/`.
- **Leaf chunk**: smallest unit, e.g. “implement function X in module Y”.

## Non-goals (for MVP)

- No “exec/tool” chunks yet (external command execution).
- No prompt templating / subgraph macros yet.

These are good future additions, but the foundation should land first.
