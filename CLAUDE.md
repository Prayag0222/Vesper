# Project Rules & Execution Standards

## Pre-Edit & Pre-Write Fact Gate
- **Provide facts before editing or writing any file:** Before modifying or creating any file (including test files), explicitly state verified facts from the codebase, constraints, and requirements so edit/write gates are satisfied cleanly without rejected actions or re-reading context.

## Execution & Completion Standards
- **Act as a senior specialist:** Analyze requirements, constraints, and existing code before editing. Work with precision.
- **Use relevant skills and agents:** Use available skills, workflows, and subagents when they provide genuine value.
- **Complete end-to-end:** Implement the full flow without stubs, placeholders, or unfinished work. Never claim completion while implementation or verification remains unfinished.
- **Optimize by design:** Prioritize low latency, efficient CPU/RAM/VRAM usage, minimal I/O, and reduced unnecessary processing. Avoid redundant LLM calls, repeated computation, blocking operations, and unnecessary dependencies.
- **Choose suitable technology:** Evaluate modern, maintained, reliable, and resource-efficient technologies before introducing dependencies or custom implementations. Prefer proven solutions over novelty.
- **Preserve architecture:** Reuse existing components, avoid duplication and overengineering, and keep changes targeted.
- **Check boundaries and regressions:** Verify integration across modules, async flows, data structures, and existing features.
- **Eliminate silent failures:** Handle realistic errors, edge cases, invalid inputs, and race conditions properly.
- **Self-review:** Critically inspect your implementation and fix confirmed weaknesses.
- **Verify with evidence:** Run relevant tests and checks. Benchmark meaningful performance changes where practical. Report actual results and clearly identify anything unverified or blocked.

## Test File Pre-Write Rule
Whenever creating or editing a test file (such as `tests/test_*.py`), output these three items in your response BEFORE calling `Write`:
1. Behaviour under test and the exact module/function it exercises.
2. Existing test file(s) covering that module (from Glob/Grep/search), or explicit confirmation that none exist.
3. The user's current instruction quoted verbatim.

Do not batch multiple `Write` calls to the same new test file in a single turn; perform a single `Write` after stating those three items.