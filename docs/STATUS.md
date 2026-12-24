# Status

Last updated: 2026-12-24

## Where we are

- Milestone: **0–1 (spike, test set, evaluation harness)** — in progress on branch `m0-m1-harness`: the code of
  tasks 1–13 is done; task 14 and the author's labelling come next. No results yet.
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
- 2026-12-02 — Spike, inference part (`docs/spike-2026-12.md`): on an idle GPU Qwen3.5-2B Q4_K_M generates 128 tok/s, Qwen3.5-35B-A3B 56 tok/s using ~21.5 GB; schema-constrained JSON works.
- 2026-12-02 — Spike, training part: LoRA on Qwen3.5-2B trains on the local GPU (AMD Windows
  PyTorch ROCm 7.2.1): 0.65 s per step, 443 tok/s, 5.4 GB peak, loss 2.07 → 0.0003 on 32 toy
  examples (shows it trains, not that it generalises). Task 1 done.
- 2026-12-02 — All large local files moved from `E:\sbl` to `.sbl/` inside the repository
  (git-ignored), at the author's request.
- 2026-12-02 — Task 7 (code): `sbl prefill` samples ~210 public questions (one language version
  per translation pair, ~15% near-miss out of scope) and pre-fills labels with a local model;
  author files `data/labelling/author_items.yaml` and `docs/labelling-howto.md`.
- 2026-12-02 — Task 7 (run): 210 public questions pre-filled with Qwen3.5-35B-A3B Q4_K_M (local,
  3.5 min, 0 parse failures, 1 row breaking a labelling rule) → `data/labelling/public_review.yaml`.
  Pre-fill labels: 160 qa, 50 out_of_scope, 0 assessment (public FAQs ask general questions;
  assessment items come from the author). Languages 116 EN / 94 IT: some Italian FAQ pages keep
  questions in English. These are unreviewed model labels, not gold labels.
- 2026-12-02 — Stage manifests now record portable paths (repo-relative or `$SBL_HOME/...`).
- 2026-12-02 — Task 8: `sbl testset check` (every problem with item id and rule) and
  `sbl testset build` (test set, 40-item stratified public dev set, `cells.md`, manifests;
  contested items never in dev; translation pairs never split).
- 2026-12-02 — Task 9: freeze guard (`sbl testset freeze` writes `data/testset/FROZEN` once;
  generation, training and the final run stop unless the frozen files are unchanged and
  committed; `build` refuses to overwrite a frozen set) and canary `data/testset/CANARY`.
- 2026-12-02 — Task 10 (part 1): `sbl sources legal` → 574 provisions in
  `data/sources/legal/provisions.jsonl` (AI Act 113 articles + 13 annexes, GDPR 99, NIS2 46 + 2 annexes, each EN + IT; Law 132/2025
  28 articles, text in force). EUR-Lex serves a bot challenge to scripts, so EU acts come from the
  Publications Office (Cellar); the fetcher now refuses to cache challenge pages.
- 2026-12-02 — Task 10 (part 2): `sbl generate pilot` (code and tests). Cells planned in the
  `TARGET_MIX` proportions; one call writes a batch of messages in one language, each anchored
  to a provision; a message is kept only if its labels match the cell, follow the rules and its
  language is right. Refuses to run unless the test set is frozen and committed, and refuses any
  prompt containing a test or dev text. Prompt: `prompts/generate.v1.md`.
  Smoke check with Qwen3.5-35B-A3B as a stand-in generator (50 messages, not a real run, nothing
  saved): 40 kept, 6 in the wrong language (all requested in Italian), 4 with labels other than
  requested; about 2.2 s per message. Italian is the weak point; to tune in milestone 2.
- 2026-12-02 — Task 11: `sbl dedup` drops synthetic candidates that are near-duplicates of test
  or dev items (character 5-gram Jaccard ≥ 0.5, or embedding cosine ≥ 0.90 when an embedding
  endpoint is given) and writes a report with every flagged pair. Thresholds are starting
  points, to be checked on the pilot. The embedding model is not downloaded yet.
- 2026-12-02 — Task 12: `sbl devset build` picks, from the deduplicated pilot, 10 few-shot
  examples covering every intent, both languages, every act and a multi-hop question, and a
  60-item synthetic dev set stratified by language and intent; files are written once
  (`data/devset/dev_synth.v1.jsonl`, `prompts/fewshot.v1.jsonl`). Real build waits for the pilot.
- 2026-12-02 — Task 13: `sbl eval run --config configs/eval/<name>.yaml --split dev` asks one
  configuration every item and appends one prediction per item (raw text, parsed labels or none,
  latency, time to first token, tokens), so a stopped run resumes. Server errors stop the run
  instead of being scored as wrong answers. Warm-up calls are not recorded. The manifest records
  the configuration, the model file the server loaded and any other inference process running
  (latency next to one is not clean). `--split test` needs `--final` and a frozen, committed test
  set. Prompts: `prompts/router_fewshot.v1.md` (+ labelling guide + few-shot examples) and
  `prompts/router_short.v1.md`; configurations in `configs/eval/`. No real run yet (dev set not built).

## Next

1. Task 14 (metrics with bootstrap intervals, latency, memory and cost).
2. Author labelling (~10 h, see `docs/labelling-howto.md`), then `sbl testset build` and
   `sbl testset freeze`, committed with the author's OK.
3. Real pilot generation (needs the frozen test set and the choice of generator model), then task 15.

## Waiting on the author

- OK for each further download (listed when needed).
- Labelling: `data/labelling/public_review.yaml` (210 rows) and `author_items.yaml` (~130).
- A free-tier API account for the "frontier" row (task 15).

## Decisions so far

See the design document, sections 2.1 (labelling rules), 7 (configurations), 8.1 (verdict rule),
9 (cost policy) and 12 (milestones and cut order). Later decisions go in `docs/decisions/`.
