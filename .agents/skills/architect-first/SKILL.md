---
name: architect-first
description: >-
  Use before implementing a new LocalOps AI module or non-trivial change (ETL,
  DuckDB schema, analytical tools, RBAC permissions, or inference architectures)
  to design typed contracts and single-owner module boundaries first.
---

# Architect First

Before writing implementation code for a new module or cross-cutting change:

1. **Trace boundaries:** List every module the change touches (`data/`, `src/database.py`, `src/permissions.py`, `src/tools.py`, `src/validation.py`, `src/architectures/*`, `experiments/`).
2. **Sketch two shapes:** Compare two concrete designs using Python types, `Enum`/`Literal`, Pydantic models, and function signatures.
3. **Pick the cleaner shape** where:
   - Each piece of state or policy has **one owner** (e.g., `permissions.py` owns RBAC; `database.py` owns read-only DuckDB connections; `tools.py` owns deterministic math).
   - Constraints are enforced by **types, schemas, and tests** rather than prompt prose or comments.
   - Callers need to know the minimum possible surface area.
4. **Redesign instead of patching** if workarounds start repeating across modules.
