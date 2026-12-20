# VESPER Production Readiness

This directory holds the production-readiness program artifacts for VESPER,
organized per the `CLAUDE.md` file and folder organization rules.

## Structure

```
production-readiness/
  README.md                      # Master plan (single, kept current)
  defect-register.md             # Prioritized defect register
  architecture-map.md            # Current architecture map
  acceptance-matrix.md           # Measurable acceptance criteria
  phases/
    phase-1/                     # Critical correctness & runtime stability
    phase-2/                     # Model configuration, adapters, routing
    phase-3/                     # Voice pipeline & hybrid TTS
    phase-4/                     # Direct conversation & agent execution
    phase-5/                     # Browser, desktop, filesystem control
    phase-6/                     # Memory & experience reliability
    phase-7/                     # Security, identity, operational hardening
    phase-8/                     # Full acceptance, performance, release
  decisions/                     # Architecture decisions
  diagrams/                      # Diagrams
  benchmarks/                    # Benchmark results
```

## Rules

- Phase reports and phase-specific technical documentation go in the corresponding `phases/phase-N/` folder.
- Architecture decisions go in `decisions/`.
- Diagrams go in `diagrams/`.
- Benchmark reports/results go in `benchmarks/`.
- Keep one master plan (`README.md`) and update it; do not create multiple competing plans.
- Do not scatter generated `.md`, `.txt`, `.json`, `.csv`, screenshots, logs, or reports across the repository root.
- Do not place application source code, tests, configuration, or runtime modules inside this documentation folder.

## Current Status

See `MEMORY.md` index for session memory:
- `phase-0-baseline.md` — Phase 0 baseline audit findings (test baseline, failing tests, root causes)
- `phase-1-complete.md` — Phase 1 critical correctness and runtime stability — complete

Phase 1 documentation:
- `phases/phase-1/README.md` — Phase 1 acceptance criteria, test results, source/test changes, database migration, remaining known issues

Source files are NOT stored here; they live in `app/`, `llm/`, and `tests/`.
