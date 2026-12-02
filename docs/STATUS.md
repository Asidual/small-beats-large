# Status

Last updated: 2026-12-02

## Where we are

- Milestone: **0–1 (spike, test set, evaluation harness)** — plan written, execution starting.
- Design approved: `docs/superpowers/specs/2026-12-02-small-beats-large-router-design.md`.
- Plan: `docs/superpowers/plans/2026-12-02-m0-m1-spike-testset-harness.md` (15 tasks).

## Done

- 2026-12-02 — Design approved (task: router for ai-act-navigator; labels + query rewrite;
  mixed test set; open-weight generator; zero-cost approach; verdict rule; cut order).
- 2026-12-02 — Plan for milestones 0–1 written.
- 2026-12-02 — `CLAUDE.md`, this file, setup guide and asset inventory added.
- 2026-12-02 — Task 2: Python package `sbl`, CLI `uv run sbl --version`, tests and lint (branch `m0-m1-harness`).
- 2026-12-02 — Task 3: router schema `schema/router.v1.json`, labelling rules in code, `docs/labelling-guide.md`.
- 2026-12-02 — Task 4: `Item` model, UTF-8-safe JSONL/YAML I/O, stage manifests.

## Next

1. Plan tasks 2–5: scaffold, schema and labelling guide, I/O and manifests, endpoint client.
2. Task 1 (spike): needs the author's OK for downloads (llama.cpp Vulkan build, small GGUF models).
3. Task 6–7: collect public Q&A, pre-fill labels → the author starts labelling (~10 h).

## Waiting on the author

- OK for each download (listed when needed).
- Labelling, after task 7.
- A free-tier API account for the "frontier" row (task 15).

## Decisions so far

See the design document, sections 2.1 (labelling rules), 7 (configurations), 8.1 (verdict rule),
9 (cost policy) and 12 (milestones and cut order). Later decisions go in `docs/decisions/`.
