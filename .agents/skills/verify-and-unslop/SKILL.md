---
name: verify-and-unslop
description: >-
  Use before finishing any code change, bug fix, or research report section in
  LocalOps AI to verify behavior with focused pytest tests and strip unnecessary
  code or writing fluff.
---

# Verify and Unslop

## 1. Verify with Evidence
- **Bug fixes:** Write the smallest focused `pytest` test that reproduces the bug first, confirm it fails for the right reason, apply the minimal fix, and confirm it passes.
- **New modules:** Test intended behavior — numerical accuracy against independent SQL, RBAC isolation (Manager cannot read other locations), and Pydantic rejection of invalid inputs — not private implementation details.
- **Guardrails:** Never weaken assertions to match broken code. Prefer no test over a brittle mock-heavy test.
- **Run command:** Execute `.venv/bin/pytest` and report the exact pass/fail output before marking work done.

## 2. Unslop Code & Writing
- **Code:** Remove dead wrappers, unused imports, redundant helper layers, and comments that merely restate the code.
- **Docs & report (`README.md`, `research/report.md`):** Cut filler transitions, hype, and AI clichés; keep claims tied directly to measured results, units, and known limitations.
