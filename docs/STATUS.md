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
- 2026-12-02 — Task 5: client for OpenAI-compatible endpoints (streaming timing, retries, quota stop), `configs/endpoints.yaml`, `.env.example`.
- 2026-12-02 — Task 6: `sbl sources faq` collected 547 candidate questions (285 distinct questions, 262 with both IT and EN versions; 416 in scope, 131 near-miss out of scope) from 12 Commission/EDPB pages → `data/sources/faq/`; attribution in `data/sources/ATTRIBUTION.md`.
- 2026-12-02 — Spike (partial): llama.cpp b12921 Vulkan sees ~48 GB of GPU-usable memory; Qwen3.5-2B Q4_K_M ~109 tok/s generation (provisional: GPU shared with another session); schema-constrained JSON works.

## Next

1. Task 1 (spike): needs the author's OK for downloads (llama.cpp Vulkan build, small GGUF models).
2. Task 7–8: pre-fill labels, test set check → the author starts labelling (~10 h).

## Waiting on the author

- OK for each download (listed when needed).
- Labelling, after task 7.
- A free-tier API account for the "frontier" row (task 15).

## Decisions so far

See the design document, sections 2.1 (labelling rules), 7 (configurations), 8.1 (verdict rule),
9 (cost policy) and 12 (milestones and cut order). Later decisions go in `docs/decisions/`.
