# Small beats large: a fine-tuned query router for EU-regulation questions — design

Status: approved · 2026-12-02
Repository: `Asidual/small-beats-large` (public).
Related: `Asidual/ai-act-navigator` (design: `RagDash/docs/superpowers/specs/2026-12-02-ai-regulation-assistant-design.md`), whose local "cheap tier" this model is meant to become.

## 1. Intent and why

This is flagship C of a public AI-engineering portfolio. The portfolio's common thread: pick the
smallest model that passes the evaluation, put it where it is needed (on the device or in the
cloud), and prove it with numbers.

The project answers one question with a public, re-runnable pipeline: **on one narrow task, does
a fine-tuned 1–2B open model beat a larger general model, at a fraction of the latency, memory
and cost — and when is fine-tuning not worth it?**

Why it matters for the author: fine-tuning is a well-paid niche, but a fine-tune shown without a
baseline reads as poor judgement. Interviews ask "when would you fine-tune instead of prompting
or using a bigger model?". This project answers with measured numbers. It also makes public,
rebuilt from scratch on public data, a skill the author has so far shown only in private work.

A result of "fine-tuning does not pay here" is an acceptable outcome, as long as the numbers
support it.

Success (the author's definition of done):

1. this design document approved;
2. a pipeline the author can re-run, stage by stage;
3. a table with real numbers in the README;
4. the model published on Hugging Face with its model card.

## 2. The task: query router for ai-act-navigator

Input: one user message, in Italian or English, addressed to an assistant on EU and Italian AI
and data regulation.

Output: one JSON object (schema versioned in the repo, e.g. `schema/router.v1.json`):

```json
{
  "intent": "qa | assessment | out_of_scope",
  "acts": ["ai_act", "gdpr", "nis2", "it_ai_law"],
  "complexity": "simple | multi_hop",
  "search_query": "..."
}
```

- `intent`: a question about the texts (`qa`); the description of an AI system to classify under
  the AI Act (`assessment`); anything outside the covered acts (`out_of_scope`), including
  neighbouring EU law (DSA, Data Act, DMA), other legal fields, and non-legal requests.
- `acts`: zero or more of the four covered acts; empty when `out_of_scope`.
- `complexity`: `simple` goes to the cheap tier, `multi_hop` (cross-references, exceptions,
  comparisons across acts) goes to the strong tier. For `out_of_scope`, `simple`.
- `search_query`: the message rewritten for retrieval over the legal corpus, in the same language
  as the message (the navigator indexes both languages). It must keep the meaning, add the right
  legal terms, and must not invent article numbers. Empty string when `out_of_scope`.

Answering the question is out of scope: that needs retrieval, which lives in the navigator.

### 2.1 Labelling rules (builder's call, recorded here)

- `acts` lists every covered act that a correct answer must cite at least one provision of, not
  only the acts the message names. "Can my chatbot keep users' chat logs?" → `[gdpr]`; "Must my
  chatbot tell users it is an AI, and can it keep their logs?" → `[ai_act, gdpr]`.
- `assessment` always includes `ai_act`; other acts are added when the description shows a
  trigger (personal data processed → `gdpr`; essential or important entity, or security of
  network and information systems → `nis2`; use in Italy in a field the Italian law regulates,
  e.g. the workplace → `it_ai_law`). `assessment` is always `multi_hop`, since the navigator sends
  the assessment verdict to the strong tier anyway.
- A message that mixes a covered act with an uncovered one is `qa` with the covered acts only;
  `out_of_scope` only when no covered act is needed.
- `multi_hop` when a correct answer needs more than one provision linked by a cross-reference, an
  exception or derogation, a comparison across acts, or a condition that depends on another
  provision; otherwise `simple`.
- The costly routing error is a `multi_hop` message sent to the cheap tier (risk of a wrong cited
  answer, the navigator's first anti-goal); a `simple` one sent to the strong tier only costs
  money. So `multi_hop` recall is reported alongside accuracy and macro-F1.
- Items whose gold labels the author finds genuinely arguable are marked `contested` and reported
  separately, not scored as right or wrong.
- The labelling guide with these rules and worked examples is a file in the repository, used for
  the pre-fill prompt, the generator prompts and the judge rubric.

The navigator design is still a draft; this schema is defined here and the navigator adopts it.

## 3. Goals, non-goals, anti-goals

Goals

- G1. A fixed, committed test set, written before any training data, never used in prompts or
  training.
- G2. A re-runnable pipeline: test set → synthetic data → blind-judge filter → SFT (→ DPO only if
  it helps) → GGUF → evaluation → publication.
- G3. A comparison of the configurations in section 7 on quality, latency p50/p95, memory and cost
  per 1,000 requests, with confidence intervals.
- G4. A write-up that separates the gain from choosing a smaller base model from the gain from
  fine-tuning, checks regressions on general ability, and states plainly when fine-tuning is worth
  it and when not.
- G5. Model, adapter, GGUF and model card on Hugging Face; dataset and test set too where licences
  allow (section 5).
- G6. Zero monetary cost by default (section 9).

Non-goals

- Answering regulatory questions, retrieval, or anything the navigator does after routing.
- A general-purpose model; claims hold for this task and this test set only.
- Beating a frontier model in general.

Anti-goals (failure even if it "works")

- Any overlap between test items and training data or generation prompts.
- Numbers in the README that cannot be reproduced from the repository.
- Any code, data, prompts or details from the author's employer or past clients, in the files or
  in the git history.
- Spending money without a written plan with prices read from the providers' pages and the
  author's explicit yes.
- Choosing hyperparameters, prompts or "keep DPO or not" by looking at test results.

## 4. Constraints

- Hardware: AMD Ryzen AI Max PRO 390 with Radeon 8050S (Strix Halo family, gfx1151), 64 GB unified
  memory (16 GB reserved to the GPU by default; how much more the GPU can use under Vulkan/ROCm is
  to be measured). 12 cores. Disk: ~90 GB free on E:, ~33 GB on C: → models and data on E:.
  Windows 11 with WSL2 (Ubuntu) and Docker Desktop; Ollama, Python 3.13 and uv installed.
- Models that fit locally: open models up to ~30B (quantized). Not DeepSeek V4, Mistral Large 3 or
  gpt-oss-120b.
- Budget: zero by default; any cost follows section 9.
- Time: about 3 weeks at 10–12 hours/week (~30–36 h), including the author's labelling time.
- Languages: the author talks Italian; everything in the repository is in English.
- Commits and pushes only with the author's agreement.
- Every number in the README says what it shows and what it does not.

## 5. Data and licences

### 5.1 Test set (written first, committed before any training data exists)

About 300 items, balanced Italian/English, each with full gold labels (all four fields):

- **~170 from official public Q&A**, reworded only where needed to read like a user message:
  - European Commission: AI Act Service Desk FAQ, "Navigating the AI Act", GPAI Q&A, NIS2 FAQ.
    CC BY 4.0 (Decision 2011/833/EU). Attribution "© European Union, <year>", source URL, note
    that items were modified, no implied endorsement.
  - EDPB SME data protection guide FAQ. Reuse allowed for any purpose with source acknowledged
    and meaning not distorted (EDPB copyright notice; not a CC licence — stated in the dataset
    card).
  - Out-of-scope items from other Commission FAQ pages under the same CC BY 4.0 policy, chosen to
    be near misses (DSA, Data Act, DMA, consumer law).
- **~130 written by the author**, covering what the public Q&A lacks: system descriptions
  (`assessment`), the Italian AI law (Law 132/2025, which has no official Q&A), NIS2 in Italian,
  and messages written the way real users write (short, informal, with typos, mixed language).

Excluded sources: Garante privacy FAQ (its site terms forbid using content to train AI models and
forbid altering text), ACN NIS FAQ (all rights reserved), law-firm FAQs.

Labelling: gold labels for the public-Q&A items are pre-filled by a local model that is not among
the compared configurations; the author reviews and corrects every item. The author writes labels
for their own items directly. Each item records its source URL, language, and whether it was
reworded.

Gold `search_query` rewrites are not required (builder's call): the judge scores rewrites without
a reference, against the rubric (section 6, stage 3). Items may carry an optional list of relevant
provisions, filled only where the author knows it, used by the invented-article check. This keeps
the author's labelling to roughly 10 hours: ~5 h writing ~130 items with labels, ~2.5 h reviewing
~210 pre-filled items (test and dev), ~2 h of judge-validation labels.

A **dev set** (~100 items) is kept separate from the test set for prompt and hyperparameter
choices: ~40 public-Q&A items not used in the test set plus ~60 held-out filtered synthetic
examples. The dev set's synthetic part is not human-reviewed; this is stated.

Contamination guards:
- the test file is committed (with a hash in a manifest) before the generation stage first runs;
- generation prompts are seeded from the binding legal texts (EUR-Lex, Normattiva) and topic
  lists, never from the FAQ pages used for test or dev;
- an automated near-duplicate check (n-gram and embedding similarity) between training data and
  test/dev, with flagged pairs removed from training and the count reported;
- a canary string in the published test set.
Limitation stated in the README: the FAQ pages may be in the pretraining data of any model.

### 5.2 Training data (synthetic)

- A few thousand examples (target 3,000–5,000 after filtering; the builder sizes it from the
  learning curve on the dev set), Italian/English balanced, covering all intents, acts and both
  complexity levels, with deliberate hard cases (near-miss acts, multi-act questions, assessment
  descriptions with missing facts, injection-like text inside the user message).
- Generator: an open-weight model whose terms allow using outputs to train other models. Two
  zero-cost candidates, chosen by a pilot (section 6, stage 2):
  - a local ~20–30B open model (e.g. Qwen3-30B-A3B, gpt-oss-20b, Mistral Small) under Apache-2.0;
  - DeepSeek (MIT weights; its API terms explicitly allow distillation) through a free API tier
    such as OpenRouter's, if available at build time.
- Not used as generators: Claude (Anthropic's usage policy forbids training models on outputs
  without authorisation), GPT and Gemini (terms forbid "competing" models without defining it,
  which makes publication ambiguous), Llama and Gemma (licence obligations reach models trained on
  their outputs).
- The dataset card names the generator and its terms, and notes that copyright in AI outputs is
  unsettled.

## 6. Pipeline (approach A, decided)

Thin project code where the judgement lives (generation, judge, router evaluation, latency/cost
measurement, reporting); standard tools elsewhere (TRL/PEFT for training, lm-evaluation-harness for
general ability, llama.cpp for GGUF and serving). Each stage is one command, reads a config file,
and writes versioned outputs (JSONL plus a manifest with input hashes, model ids and versions,
prompts, token counts, wall time, cost). Stages can be re-run independently.

1. **testset** — build the test and dev sets from sources and labels; validate against the
   schema; write the manifest.
2. **generate** — synthetic examples with the chosen generator. Pilot first: 100 examples from
   each candidate generator, filtered by the judge; the generator with the higher pass rate (and
   acceptable throughput) is used. Pilot results go in the README. The pilot runs right after the
   test set is committed and also supplies the few-shot examples for configurations 1–3 and the
   synthetic part of the dev set (builder's call), so model and prompt choices can start in
   week 1 without touching the test set.
3. **judge** — one blind judge model, from a different model family than the generator, scoring an
   example (labels + rewrite) as correct or not against a written rubric. It sees no information
   about where an item came from. Validated against ~80–100 labels written by the author on a mix
   of synthetic examples and model outputs; agreement reported as Cohen's kappa with a target of
   ≥ 0.6. If the target is missed, the rubric or judge model changes and validation repeats on
   fresh items. The same validated judge filters training data and scores rewrites in evaluation.
4. **dedup** — near-duplicate check against test and dev (5.1).
5. **train-sft** — LoRA (QLoRA if memory requires) on the small base model; hyperparameters chosen
   on the dev set only. Also trains the encoder baseline (section 7) on the same filtered data.
6. **train-dpo** (conditional) — preference pairs built from SFT outputs on held-out synthetic
   prompts, ranked by the judge and by deterministic checks (e.g. invented article numbers). Kept
   only if it improves the dev set by a margin decided before running it; otherwise reported as
   tried and dropped.
7. **export** — merge, convert to GGUF (at least Q8_0 and Q4_K_M), smoke-test with llama.cpp.
8. **eval** — all configurations on the test set; quality, latency, memory, cost (section 8);
   general-ability regression.
9. **report** — results table and plots for the README and model card.
10. **publish** — model, adapter, GGUF, model card, and datasets where allowed, to Hugging Face.

Where it runs: everything on the author's machine by default (section 9).

## 7. Configurations compared

| # | Configuration | Role in the argument |
|---|---|---|
| 1 | Frontier model, few-shot | Quality ceiling, API cost and latency |
| 2 | Larger open model, same family as the small one, few-shot, no fine-tuning | What a bigger general open model gives |
| 3 | Small base model, same few-shot prompt, no fine-tuning | Effect of choosing a small model |
| 4 | Small model after fine-tuning, short prompt | Effect of fine-tuning |
| 5 | Encoder classifier (~100–300M, multilingual), labels only | Answers "why not an encoder?" for the label fields; no rewrite |

- Configurations 1–3 share one few-shot prompt (examples drawn from synthetic data, never from
  test or dev). Configuration 4 uses a short prompt; the token saving is part of the result.
- Using the same family for 2 and 3 makes the "choice of base model" effect about size, not
  family.
- Small base model: chosen by the builder among 1–2B open models under Apache-2.0 or MIT available
  at build time (e.g. Qwen3-1.7B, SmolLM, Granite), by a quick dev-set check of configuration 3.
- Configuration 1 at zero cost: a frontier model through a free API tier (e.g. Gemini free tier,
  or DeepSeek through a free tier). Using a free tier for evaluation is allowed by those terms; it
  only sends the test prompts. A closed paid frontier model (Claude or GPT) is an optional extra
  row under section 9.
- Structured output: each configuration uses JSON-schema-constrained decoding where it supports it
  (llama.cpp grammars, API structured output); the rate of invalid JSON without constraints is also
  reported.

Decomposition reported in the write-up:
- **choice of base model** = configuration 2 → 3 (what is gained in latency, memory, cost; what is
  lost in quality);
- **fine-tuning** = configuration 3 → 4 (what quality is recovered or exceeded; prompt-token
  saving);
- and 4 vs 1 and 4 vs 5 as the practical verdict.

## 8. Metrics and measurement

Quality (per field, per language, per source group: public Q&A vs author-written):
- `intent`, `complexity`: accuracy and macro-F1;
- `acts`: exact set match and micro/macro-F1;
- `search_query`: judge pass rate (validated judge), plus a deterministic count of article numbers
  not supported by the gold annotation (gold items may list the relevant provisions; empty
  otherwise);
- whole-object exact match on the label fields;
- JSON validity rate (with and without constrained decoding);
- 95% bootstrap confidence intervals for every headline number; with ~300 items, differences
  inside the intervals are reported as ties.

Latency and memory (local configurations on the author's machine with llama.cpp; settings fixed
and recorded; warm-up excluded; batch size 1; prompts in test order):
- end-to-end latency p50/p95 and time to first token;
- peak memory of the server process / GPU memory;
- GGUF Q8_0 and Q4_K_M for the small model, with the quality delta from quantization.
API configurations: latency measured from the author's connection, labelled as such.

Cost per 1,000 requests:
- API rows: tokens × list price on the date read (with the price page URL). Free-tier rows report
  the list-price equivalent, not zero.
- Local rows: electricity at the measured or stated power draw and a stated €/kWh, hardware
  excluded; plus a "rented-GPU equivalent" from a public hourly price and the measured throughput
  (no money spent).

General ability: lm-evaluation-harness on a small set of standard tasks that run locally in
reasonable time (builder's choice, e.g. subsets of MMLU, an instruction-following task, and one
Italian task), small base vs fine-tuned.

### 8.1 Verdict rule (decided by the author before any test run)

Headline metrics: (a) label exact match on `intent` + `acts` + `complexity` together; (b) rewrite
pass rate from the validated judge. Differences are paired, with 95% bootstrap intervals.

- **Small beats large** if configuration 4 is not worse than configuration 2 by more than 3 points
  on both headline metrics (lower bound of the interval of the difference ≥ −3), with p95 latency
  and peak memory at most one third of configuration 2's.
- **Fine-tuning is worth it** if configuration 4 improves on configuration 3 by at least 5 points
  on label exact match with an interval that excludes zero, stays within 5 points of
  configuration 1, and loses no more than 2 points on the general-ability tasks.
- **Fine-tuning is not worth it** if configuration 3 with the few-shot prompt, or the encoder
  (configuration 5) on the label fields, comes within 2 points of configuration 4. In the encoder
  case the write-up says the LLM is justified only by the rewrite, if at all.
- With ~300 items, about 5 points is the smallest paired difference the test can tell apart from
  noise, which is why the thresholds sit there.

Rule: all choices are made on the dev set. Prompts and settings are frozen before the test set is
run, and the test set is run once, at the end, for all configurations together. A re-run is
allowed only to fix a bug unrelated to quality (e.g. a crash), and is logged in the README.

## 9. Cost policy and where each cost could arise

Default: zero monetary cost. Everything runs locally or on free tiers.

| Item | Default (free) | Possible cost | Rough size, to be checked on price pages |
|---|---|---|---|
| Data generation | Local open model; or DeepSeek on a free API tier | None planned | — |
| Judge | Local open model | None | — |
| Training | On the author's machine (ROCm on Windows or WSL) | Free fallback: Kaggle GPU quota. Paid fallback: rented GPU (e.g. Vast.ai) | a few euros |
| Configuration 1 | Free API tier | Optional paid closed frontier row | ~1–2 € one-off |
| Electricity | — | Author's bill | < 1 € for the project |
| Hosting/publication | Hugging Face, GitHub (free) | None | — |

Before any paid item: a short written plan (what, why, provider, price read from the provider's
page with the date, expected total, hard cap) and the author's explicit yes. Accounts (Hugging
Face, and if needed OpenRouter, Kaggle) are created by the author.

## 10. Risks and how they are handled

- **Local training on gfx1151 may not work** (PyTorch/ROCm support on Windows or WSL). First
  milestone is a spike that runs a tiny LoRA job locally; fallback is Kaggle.
- **Local generator quality too low.** The pilot and the judge pass rate show it; the free
  DeepSeek tier is the second option; the README reports what was used.
- **Free tiers change or disappear.** The pipeline talks to any OpenAI-compatible endpoint; the
  provider is a config value.
- **Judge does not reach agreement.** Iterate rubric/model; if still below target, report the
  agreement honestly and use the judge only where it is validated.
- **Too few public-Q&A items in some cells** (e.g. NIS2 in Italian). The author's items fill
  them; per-cell counts are reported.

## 11. README (portfolio template)

Problem, demo, architecture, decisions and trade-offs, local vs cloud, evaluation, where it breaks,
cost and latency, how to run it, use of coding agents, next steps. The results table is the four
configurations of the original plan plus the encoder row. Each number says what it shows and what
it does not.

## 12. Milestones (about 3 weeks)

0. **Spike (~2–3 h):** local LoRA training works on the machine (or not, then Kaggle); llama.cpp
   Vulkan runs and reports memory; how much memory the GPU can actually use.
1. **Test set and harness (week 1):** labelling guide, schema, test and dev sets with labels
   (most of the author's labelling time here), test set committed; generator pilot; evaluation
   harness; configurations 1–3 measured on the dev set (provisional numbers, used to pick the
   small base model and freeze the few-shot prompt).
2. **Data (week 2):** generator pilot, judge validation on the author's labels, generation,
   filtering, dedup.
3. **Training and evaluation (weeks 2–3):** SFT, encoder baseline, optional DPO, GGUF export,
   final test-set run of all configurations, general-ability regression.
4. **Publication (week 3):** README with the table, model card, Hugging Face uploads.

The date is fixed (decided by the author). If time runs short, cut in this order: (1) DPO, (2) the
second generator in the pilot, (3) the Q8_0 vs Q4_K_M comparison (keep Q4_K_M), (4) the encoder
baseline. Never cut: test-set size, the general-ability check, the README table.

## 13. Left to the builder

- Exact models (generator candidates, judge, small and larger open model, encoder), chosen with
  the checks above and recorded in the README.
- Prompt wording, rubric wording, LoRA hyperparameters, dataset size within the target.
- Repository layout, CLI shape (a Python CLI via uv is expected, since `make` is not standard on
  Windows), experiment tracking (manifests and CSV at minimum), test layout.
- Which lm-evaluation-harness tasks.
- Labelling tool for the author (a simple local CLI or HTML page).
