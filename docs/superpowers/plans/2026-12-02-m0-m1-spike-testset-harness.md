# Milestones 0–1: spike, test set and evaluation harness — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove what runs locally (spike), build and freeze the test set, generate the pilot batch, and measure configurations 1–3 on the dev set with a working evaluation harness.

**Architecture:** A Python package `sbl` with one CLI (`uv run sbl <stage> ...`). Each stage reads config files, writes versioned outputs (JSONL plus `manifest.json`), and can be re-run alone. All models are reached through OpenAI-compatible endpoints: `llama-server` (llama.cpp, Vulkan) on the author's machine, or a free API tier.

**Tech Stack:** Python 3.12 (managed by uv), pydantic 2, typer, openai SDK, httpx, PyYAML, beautifulsoup4 + lxml, numpy, scikit-learn, psutil, pytest, respx, ruff. llama.cpp Vulkan build for Windows.

**Spec:** `docs/superpowers/specs/2026-12-02-small-beats-large-router-design.md`

Later plans (written when this one is done, because they depend on its results): M2 data (judge validation, generator choice, generation, filtering), M3 training and final evaluation, M4 publication.

## Global Constraints

- Everything in the repository is in English.
- Follow `CLAUDE.md`. Commit locally at the end of each task with Conventional Commits types from `CLAUDE.md` (`feat`, `fix`, `test`, `refactor`, `docs`, `build`, `chore`, `data`, `results`, `exp`); never push without the author's OK.
- Part of every task's "done": update `docs/STATUS.md`; record any download, install, env var or account in `docs/setup/assets.md` and, if setup steps change, `docs/setup/README.md`.
- No code, data, prompts or details from the author's employer or past clients.
- Zero monetary cost: only local models and free API tiers. Any paid item needs a written plan with prices read from the provider's page and the author's yes (spec §9).
- Every download (binaries, model weights) is announced to the author with file name, source and size, and waits for their OK.
- Models, caches and large files live on `E:\sbl` (C: has ~33 GB free). Path set by `SBL_HOME`, default `E:\sbl`.
- Files are written UTF-8 without BOM, LF line endings. Do not rewrite files with Windows PowerShell `Set-Content`/`Get-Content`; use Python or the Bash tool.
- Test and dev items never appear in generation prompts or few-shot examples.
- Schema values, verbatim: `intent ∈ {qa, assessment, out_of_scope}`, `acts ⊆ {ai_act, gdpr, nis2, it_ai_law}`, `complexity ∈ {simple, multi_hop}`, `search_query: str`.
- Excluded sources: Garante privacy FAQ, ACN NIS FAQ, law-firm FAQs.
- All model/prompt choices on the dev set; the test set is not scored in this plan.

## Review Focus

1. Model output that is not clean JSON (prose around it, code fences, truncated, extra keys) → parsed tolerantly or counted invalid and wrong on every field; never a crash. Tests in Task 3, Task 13 and Task 14.
2. A free tier returns 429 or runs out of daily quota mid-run → the run stops with `QuotaExhausted`, keeps the predictions written so far, and a re-run skips them. Tests in Task 5, Task 10 and Task 13.
3. Italian text with accents (`è`, `perché`, `«»`) survives every write/read on Windows without BOM or mojibake. Test in Task 4.
4. The test set is edited, or not committed, after freezing → generation refuses to run. Test in Task 9.
5. A gold label that breaks the labelling rules (e.g. `out_of_scope` with non-empty `acts`, `assessment` without `ai_act`) → the build fails naming the item id and the rule. Test in Task 8.

---

### Task 1: Spike — what runs on this machine (Milestone 0, throwaway)

No tests; the deliverable is `docs/spike-2026-12.md` with measured facts.

**Files:**
- Create: `docs/spike-2026-12.md`

- [ ] **Step 1: llama.cpp.** Ask the author's OK to download the latest Windows Vulkan release zip of llama.cpp from `github.com/ggml-org/llama.cpp/releases` (state exact file name and size) and one small GGUF (Qwen3-1.7B Q4_K_M from Hugging Face, ~1.1 GB). Unzip to `E:\sbl\llama.cpp`. Run `llama-bench -m <gguf>` and record prompt and generation tok/s.
- [ ] **Step 2: GPU memory.** Load a ~20 GB GGUF the author approves (e.g. Qwen3-30B-A3B Q4_K_M or gpt-oss-20b) with `llama-server -ngl 99`; record whether it loads fully on the GPU and how dedicated vs shared GPU memory is used (`Get-Counter "\GPU Process Memory(*)\*"`). Record the method that reads per-process GPU memory; Task 14 uses it.
- [ ] **Step 3: Structured output.** Call `llama-server`'s `/v1/chat/completions` with `response_format: {"type": "json_schema", ...}` using `schema/router.v1.json` content from the spec §2; record that the output is valid JSON.
- [ ] **Step 4: Local training.** Read AMD's current docs for PyTorch on Radeon 8050S (gfx1151) on Windows and on WSL2. Try, in this order: native Windows PyTorch ROCm wheels; WSL2 Ubuntu with ROCm. Success = a 30-step LoRA run with TRL on Qwen3-0.6B over 50 toy chat examples finishes; record s/step and peak memory. Stop after ~2 hours total; if neither works, record the failure and the fallback (Kaggle).
- [ ] **Step 5: Write `docs/spike-2026-12.md`**: versions, commands, numbers, what failed, decision on training backend. Commit.

---

### Task 2: Project scaffold and CLI

**Files:**
- Create: `pyproject.toml`, `.python-version` (`3.12`), `.gitignore`, `src/sbl/__init__.py`, `src/sbl/cli.py`, `src/sbl/paths.py`, `tests/test_cli.py`

**Interfaces:**
- Produces: `sbl.cli.app` (typer app, console script `sbl`); sub-apps registered by later tasks: `sources`, `prefill`, `testset`, `generate`, `dedup`, `devset`, `eval`. `sbl.paths.sbl_home() -> Path` (env `SBL_HOME`, default `E:\sbl`), `sbl.paths.REPO_ROOT: Path`.

- [ ] **Step 1: Write the failing test** `tests/test_cli.py::test_help_lists_version` — `CliRunner().invoke(app, ["--version"])` exits 0 and prints `sbl 0.1.0`; `test_sbl_home_env(monkeypatch, tmp_path)` — with `SBL_HOME=tmp_path`, `sbl_home() == tmp_path`.
- [ ] **Step 2: Run** `uv run pytest tests/test_cli.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement.** `uv init --package` layout with `src/`; dependencies from the Tech Stack line (dev group: pytest, respx, ruff). `.gitignore`: `.venv/`, `runs/`, `data/raw/`, `.env`, `*.gguf`, `__pycache__/`.
- [ ] **Step 4: Run** `uv run pytest -v && uv run ruff check .` → PASS, no lint errors.
- [ ] **Step 5: Commit** `chore: scaffold sbl package and CLI`.

---

### Task 3: Router schema and labelling guide

**Files:**
- Create: `schema/router.v1.json`, `src/sbl/schema.py`, `docs/labelling-guide.md`, `tests/test_schema.py`

**Interfaces:**
- Produces: `Intent`, `Act`, `Complexity` (Literal types); `class RouterOutput(BaseModel)` with `intent`, `acts: list[Act]`, `complexity`, `search_query: str`, `extra="forbid"`; `rule_violations(o: RouterOutput) -> list[str]`; `parse_router_output(text: str) -> RouterOutput | None`; `router_json_schema() -> dict` (loads `schema/router.v1.json`).

- [ ] **Step 1: Write failing tests** in `tests/test_schema.py`:
  - `test_out_of_scope_rules`: `RouterOutput(intent="out_of_scope", acts=["gdpr"], complexity="simple", search_query="")` → `rule_violations` contains `"out_of_scope requires empty acts"`; same with `complexity="multi_hop"` → contains `"out_of_scope requires complexity simple"`; with `search_query="x"` → contains `"out_of_scope requires empty search_query"`.
  - `test_assessment_rules`: `intent="assessment", acts=["gdpr"], complexity="multi_hop"` → contains `"assessment requires ai_act"`; `acts=["ai_act"], complexity="simple"` → contains `"assessment requires multi_hop"`.
  - `test_acts_no_duplicates`: `acts=["gdpr","gdpr"]` → contains `"duplicate acts"`.
  - `test_qa_valid`: `intent="qa", acts=["ai_act"], complexity="simple", search_query="fundamental rights impact assessment"` → `[]`.
  - `test_parse_tolerant`: `parse_router_output('Sure!\n```json\n{"intent":"qa","acts":["gdpr"],"complexity":"simple","search_query":"q"}\n```')` returns a `RouterOutput`; `parse_router_output('{"intent":"qa"')` is `None`; `parse_router_output('{"intent":"qa","acts":[],"complexity":"simple","search_query":"q","extra":1}')` is `None`; `parse_router_output("")` is `None`.
  - `test_schema_file_matches_model`: the enum values in `router_json_schema()` equal the Literal values in `schema.py`.
- [ ] **Step 2: Run** `uv run pytest tests/test_schema.py -v` → FAIL.
- [ ] **Step 3: Implement** `schema.py` (parse: strip code fences, take the first balanced `{...}`, `json.loads`, `RouterOutput.model_validate`; return `None` on any failure) and `schema/router.v1.json` (JSON Schema draft 2020-12, `additionalProperties: false`, all four fields required). Write `docs/labelling-guide.md` from spec §2 and §2.1: field definitions, the rules, the "costly error" note, `contested`, and at least 2 worked examples per intent in each language (written from scratch, not from any FAQ source).
- [ ] **Step 4: Run** tests → PASS.
- [ ] **Step 5: Commit** `feat: router schema, rules and labelling guide`.

---

### Task 4: Items, JSONL/YAML I/O and manifests

**Files:**
- Create: `src/sbl/data.py`, `src/sbl/manifest.py`, `tests/test_data.py`, `tests/test_manifest.py`

**Interfaces:**
- Consumes: `RouterOutput` (Task 3).
- Produces: `Lang = Literal["it","en"]`; `Origin = Literal["public_qa","author","synthetic"]`; `class Item(BaseModel)`: `id: str, text: str, lang: Lang, origin: Origin, source: str, source_url: str | None = None, reworded: bool = False, gold: RouterOutput, contested: bool = False, relevant_provisions: list[str] = [], notes: str = ""`; `read_jsonl(path: Path, model: type[T]) -> list[T]`; `write_jsonl(path: Path, rows: Iterable[BaseModel]) -> None`; `append_jsonl(path: Path, row: BaseModel) -> None`; `read_yaml_list(path: Path) -> list[dict]`; `write_yaml_list(path: Path, rows: list[dict]) -> None`. `manifest.sha256_file(path) -> str`; `manifest.write_manifest(out_dir: Path, stage: str, inputs: list[Path], outputs: list[Path], extra: dict) -> Path` (writes `out_dir/manifest.json` with stage, UTC timestamp, git commit, dirty flag, Python version, sha256 of each input and output, `extra`).

- [ ] **Step 1: Write failing tests**:
  - `test_jsonl_roundtrip_italian(tmp_path)`: an `Item` with `text="È obbligatoria la FRIA perché il sistema è «ad alto rischio»?"` written and read back equals the original; the file's first 3 bytes are not `EF BB BF`; the file contains no `\r\n`.
  - `test_yaml_roundtrip_italian(tmp_path)`: same text through `write_yaml_list`/`read_yaml_list`, `allow_unicode` preserved (raw file contains `perché`, not `\xE9`).
  - `test_append_jsonl(tmp_path)`: two appends → two rows read back in order.
  - `test_manifest_hashes(tmp_path)`: inputs/outputs hashed; `manifest.json["outputs"][0]["sha256"] == sha256_file(out)`; `stage` recorded.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** with explicit `encoding="utf-8", newline="\n"` on every open; YAML via `yaml.safe_dump(..., allow_unicode=True, sort_keys=False)`; git info via `subprocess.run(["git", ...])`, tolerate absence of git.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: item model, utf-8 safe io and manifests`.

---

### Task 5: OpenAI-compatible endpoint client

**Files:**
- Create: `src/sbl/llm.py`, `configs/endpoints.yaml`, `tests/test_llm.py`

**Interfaces:**
- Produces: `class Price(BaseModel)`: `in_per_mtok: float, out_per_mtok: float, currency: Literal["USD","EUR"], source_url: str, read_on: date`; `class Endpoint(BaseModel)`: `name: str, base_url: str, model: str, api_key_env: str | None, supports_json_schema: bool, local: bool, price: Price | None = None, min_interval_s: float = 0.0`; `load_endpoints(path: Path) -> dict[str, Endpoint]`; `class CallResult(BaseModel)`: `text: str, latency_s: float, ttft_s: float | None, tokens_in: int | None, tokens_out: int | None, error: str | None = None`; `class QuotaExhausted(Exception)`; `call(ep: Endpoint, messages: list[dict], *, json_schema: dict | None = None, max_tokens: int = 256, temperature: float = 0.0) -> CallResult`; `embed(ep: Endpoint, texts: list[str]) -> list[list[float]]`.

- [ ] **Step 1: Write failing tests** with `respx` mocking the endpoint:
  - `test_call_returns_text_and_timing`: mocked streaming response with two chunks and a usage chunk → `text` is the concatenation, `latency_s > 0`, `tokens_in`/`tokens_out` from usage.
  - `test_json_schema_sent_only_when_supported`: with `supports_json_schema=True` the request body has `response_format.type == "json_schema"`; with `False` it has no `response_format`.
  - `test_retry_then_success`: two 429 responses (with `Retry-After: 0`) then 200 → returns text; 3 requests made.
  - `test_quota_exhausted`: 429 on every attempt → raises `QuotaExhausted` after 5 attempts.
  - `test_server_error_recorded`: persistent 500 → returns `CallResult` with `error` set and `text == ""`.
  - `test_missing_api_key_env`: `api_key_env="X_KEY"` unset → `call` raises `RuntimeError` naming `X_KEY`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** with the `openai` SDK (`base_url`, `max_retries=0`, own backoff: exponential from 2 s, honour `Retry-After`, 5 attempts), `stream=True` with `stream_options={"include_usage": True}`, TTFT = time to first content chunk; `min_interval_s` enforces spacing between calls per endpoint (free-tier rate limits). `configs/endpoints.yaml` lists entries with `local: true` for `llama-server` on `http://127.0.0.1:8080/v1` (one entry per model/port) and a placeholder free-tier entry (`api_key_env` only, no key in the file).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: openai-compatible client with retries, timing and quota handling`.

---

### Task 6: Public Q&A collection (Commission, EDPB)

**Files:**
- Create: `src/sbl/sources/__init__.py`, `src/sbl/sources/fetch.py`, `src/sbl/sources/faq.py`, `tests/test_faq.py`, `tests/fixtures/faq/*.html`, `data/sources/ATTRIBUTION.md`

**Interfaces:**
- Produces: `fetch.get(url: str, cache_dir: Path, min_interval_s: float = 2.0) -> str` (disk cache under `SBL_HOME/raw`, User-Agent `small-beats-large-research/0.1`, respects robots.txt); `class FaqCandidate(BaseModel)`: `id: str, question: str, lang: Lang, source: str, source_url: str, licence: str, attribution: str`; `FAQ_SOURCES: list[FaqSource]` (source key, parser name, URL per language, licence, attribution); `parse(source_key: str, html: str, url: str, lang: Lang) -> list[FaqCandidate]`. CLI: `sbl sources faq` → `data/sources/faq_candidates.jsonl` + manifest.

Sources (spec §5.1): AI Act Service Desk FAQ (`https://ai-act-service-desk.ec.europa.eu/en/faq`, all pages, EN + IT), "Navigating the AI Act" and GPAI Q&A and NIS2 FAQ on `digital-strategy.ec.europa.eu` (EN + IT), EDPB SME guide FAQ (`https://www.edpb.europa.eu/sme-data-protection-guide/faq-frequently-asked-questions_en`, all pages, EN + IT), and near-miss out-of-scope FAQ pages from the Commission (DSA, Data Act, DMA, consumer law; builder picks 3–4 pages under the same CC BY 4.0 notice). Licence strings: Commission → `CC BY 4.0, © European Union`; EDPB → `EDPB reuse notice: reuse authorised, source acknowledged, meaning not distorted`.

- [ ] **Step 1: Fetch one page per source** and save trimmed copies (2–3 Q&A blocks each) as fixtures.
- [ ] **Step 2: Write failing tests** `test_parse_<source>` per source: fixture → expected number of questions, first question text exact, `lang`, `source_url`, `licence` set; `test_ids_stable`: parsing twice yields identical ids (id = `source-lang-sha1(question)[:8]`).
- [ ] **Step 3: Run** → FAIL.
- [ ] **Step 4: Implement** parsers with BeautifulSoup; questions only (answers are not needed). Write `data/sources/ATTRIBUTION.md` (per source: title, URL, licence, "questions modified where marked `reworded`", no endorsement).
- [ ] **Step 5: Run** tests → PASS; run `uv run sbl sources faq` → candidates file with counts per source and language printed; expect ≥ 150 candidates in total.
- [ ] **Step 6: Commit** `feat: collect public Q&A candidates with attribution`.

---

### Task 7: Pre-fill and author labelling files

The author's labelling (~10 h, spec §5.1) starts at the end of this task and runs in parallel with Tasks 9–14.

**Files:**
- Create: `src/sbl/prefill.py`, `prompts/prefill.v1.md`, `data/labelling/public_review.yaml` (generated), `data/labelling/author_items.yaml` (template), `docs/labelling-howto.md`, `tests/test_prefill.py`

**Interfaces:**
- Consumes: `FaqCandidate` (Task 6), `call`, `Endpoint` (Task 5), `parse_router_output` (Task 3), `write_yaml_list` (Task 4).
- Produces: `prefill(cands: list[FaqCandidate], ep: Endpoint, guide: str) -> list[dict]`; review row keys, in order: `id, text, original_question, lang, source, source_url, reworded, intent, acts, complexity, search_query, contested, relevant_provisions, notes, reviewed`. CLI `sbl prefill --endpoint <name> --sample 210 --seed 13`.

- [ ] **Step 1: Write failing tests** (endpoint mocked): `test_prefill_row_shape` — row keys exactly as listed, `reviewed is False`, `text == original_question`, `reworded is False`; `test_prefill_invalid_output` — model returns garbage → row kept with `intent: null` and `notes: "prefill failed"`; `test_sample_stratified` — sampling 210 of a balanced pool keeps the it/en ratio within ±5%.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** The prompt is `docs/labelling-guide.md` plus the question; JSON-schema constrained. Pre-fill model: a local model not among the compared configurations (e.g. Mistral Small 3.2 24B Q4_K_M, download with the author's OK).
- [ ] **Step 4: Run** tests → PASS. Run `uv run sbl prefill ...` on the real candidates.
- [ ] **Step 5: Write** `data/labelling/author_items.yaml` (three commented example entries) and `docs/labelling-howto.md` (open the YAML in an editor, fix fields, set `reviewed: true`, reword `text` only if needed and then set `reworded: true`; author items: what to cover — assessment descriptions, Italian AI law, NIS2 in Italian, informal/typo/mixed-language messages; target ~130; validate any time with `uv run sbl testset check`).
- [ ] **Step 6: Commit** `feat: prefill public candidates and author labelling files`. Hand the files to the author.

---

### Task 8: Test set build and validation

**Files:**
- Create: `src/sbl/testset.py`, `tests/test_testset.py`

**Interfaces:**
- Consumes: `Item`, YAML I/O (Task 4), `rule_violations` (Task 3).
- Produces: `class BuildError(Exception)` with `problems: list[str]`; `check(public_yaml: Path, author_yaml: Path) -> list[str]` (problems, each prefixed with the item id); `build(public_yaml: Path, author_yaml: Path, out_dir: Path, dev_public_n: int = 40, seed: int = 13) -> dict` (cell counts). Outputs: `data/testset/test.v1.jsonl`, `data/devset/dev_public.v1.jsonl`, `data/testset/cells.md`, manifests. CLI `sbl testset check`, `sbl testset build`.

- [ ] **Step 1: Write failing tests**:
  - `test_rule_violation_named`: an author row `id: a-007, intent: out_of_scope, acts: [gdpr]` → `check` returns a problem containing `a-007` and `out_of_scope requires empty acts`.
  - `test_unreviewed_public_rows_skipped`: rows with `reviewed: false` are not in the build output and are counted in the returned report as `skipped_unreviewed`.
  - `test_duplicate_ids_rejected` and `test_duplicate_text_rejected` (same normalised text in two rows) → problems listed.
  - `test_split`: 40 public items go to dev, stratified by (lang, intent); no item id in both files; all author items in test.
  - `test_cells_report`: `cells.md` contains a row per (lang, intent) and per act with counts.
  - `test_build_fails_on_problems`: any problem → `BuildError`, no output files written.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Author items get `origin="author"`, `source="author"`; public items `origin="public_qa"`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: test set check and build`.

---

### Task 9: Freeze guard

**Files:**
- Create: `src/sbl/freeze.py`, `tests/test_freeze.py`, `data/testset/CANARY`

**Interfaces:**
- Produces: `freeze(testset_dir: Path) -> str` (writes `FROZEN` = sha256 of `test.v1.jsonl` and of `../devset/dev_public.v1.jsonl`); `class NotFrozen(Exception)`; `assert_frozen_and_committed(testset_dir: Path) -> None`. CLI `sbl testset freeze`. `CANARY` holds a fixed GUID line `SBL-CANARY 7c1e...` (generate once) to be included in published dataset cards.

- [ ] **Step 1: Write failing tests** in a temporary git repo (`git init` in `tmp_path`): `test_not_frozen` → `NotFrozen("no FROZEN file")`; `test_modified_after_freeze` → edit `test.v1.jsonl` after `freeze` → `NotFrozen` mentioning `hash mismatch`; `test_uncommitted` → frozen but files untracked or dirty → `NotFrozen` mentioning `not committed`; `test_ok` → frozen and committed → no exception.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** using `git ls-files --error-unmatch` and `git status --porcelain` on the three files.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: freeze guard for the test set`.

(The real freeze happens when the author finishes labelling: `sbl testset build`, `sbl testset freeze`, then a commit the author approves. Task 10's real run waits for that commit.)

---

### Task 10: Legal texts and pilot generation

**Files:**
- Create: `src/sbl/sources/legal.py`, `src/sbl/generate.py`, `prompts/generate.v1.md`, `tests/test_legal.py`, `tests/test_generate.py`, `tests/fixtures/legal/*.html`

**Interfaces:**
- Consumes: `fetch.get` (Task 6), `call` (Task 5), `Item`, `append_jsonl` (Task 4), `assert_frozen_and_committed` (Task 9), `rule_violations`, `parse_router_output`.
- Produces: `class Provision(BaseModel)`: `act: Act, lang: Lang, ref: str` (e.g. `art_27`, `annex_iii`), `title: str, text: str`; `parse_eurlex(html: str, act: Act, lang: Lang) -> list[Provision]`; `parse_normattiva(html: str) -> list[Provision]`; CLI `sbl sources legal` → `SBL_HOME/sources/provisions.jsonl` (not committed; hash in manifest). `Style = Literal["formal","informal","typo","mixed_language","injection_like","missing_facts"]`; `class Cell(BaseModel)`: `lang, intent, acts: list[Act], complexity, style`; `TARGET_MIX: dict` (proportions below); `plan_cells(n: int, seed: int) -> list[Cell]`; `build_messages(cell: Cell, provisions: list[Provision], k: int) -> list[dict]`; `generate(ep: Endpoint, cells: list[Cell], provisions: list[Provision], out_path: Path, per_call: int = 10) -> None`. CLI `sbl generate pilot --endpoint <name> --n 100`.

Sources: EUR-Lex HTML `https://eur-lex.europa.eu/legal-content/{EN|IT}/TXT/HTML/?uri=CELEX:{32024R1689|32016R0679|32022L2555}`; Normattiva for Law 23 September 2025 no. 132 (Italian only). If EUR-Lex serves a bot challenge, use the Publications Office Cellar download for the same CELEX ids instead; never try to get past a challenge.

`TARGET_MIX` (builder's call, tune later in M2): lang it 0.5 / en 0.5; intent qa 0.6, assessment 0.25, out_of_scope 0.15; complexity among qa: simple 0.6 / multi_hop 0.4; style formal 0.35, informal 0.3, typo 0.15, mixed_language 0.05, injection_like 0.05, missing_facts 0.10 (assessment only). Out-of-scope cells are seeded from a topic list in the prompt file, not from provisions.

- [ ] **Step 1: Write failing tests**:
  - `test_parse_eurlex_articles`: fixture with Art. 26–27 of the AI Act → two `Provision`s, refs `art_26`, `art_27`, text non-empty, act `ai_act`.
  - `test_parse_normattiva`: fixture → at least one `Provision` with `act="it_ai_law"`, `lang="it"`.
  - `test_plan_cells_mix`: `plan_cells(1000, seed=1)` proportions within ±0.03 of `TARGET_MIX`; every cell passes `rule_violations` on a dummy output consistent with it (assessment → multi_hop and ai_act present; out_of_scope → acts empty).
  - `test_messages_never_contain_test_text`: with a test item text inserted into the provision list by mistake, `build_messages` still contains only provision text and never the strings of `data/testset/test.v1.jsonl` items (use a small fake test set file) — implemented as a check inside `generate` that raises `ValueError` if any test/dev text (normalised) is a substring of the prompt.
  - `test_generate_refuses_when_not_frozen`: `generate` raises `NotFrozen` when the guard fails.
  - `test_generate_resumes(tmp_path)`: mocked endpoint; run with 20 cells, interrupt after 10 (raise `QuotaExhausted` on the 2nd call), re-run → 20 items total, no duplicate ids, only missing cells requested.
  - `test_generate_drops_rule_violations`: a mocked example whose output breaks a rule is dropped and counted in the manifest `extra.dropped`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** The generator returns `per_call` examples per call as a JSON array of `{text, intent, acts, complexity, search_query}`; items get `origin="synthetic"`, `source=ep.name`, ids `syn-<endpoint>-<cell-hash>-<i>`. Manifest `extra` records tokens, wall time, dropped counts, generator model id.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Real run (after the freeze commit).** Pilot with the local generator candidate (e.g. gpt-oss-20b or Qwen3-30B-A3B, downloaded with the author's OK): `uv run sbl generate pilot --endpoint <local> --n 100`. If a free DeepSeek tier is available, the author creates the account, then run the same with `--endpoint deepseek-free`. Output in `data/synthetic/pilot/<endpoint>.jsonl`.
- [ ] **Step 6: Commit** `feat: legal text parsing and pilot generation`.

---

### Task 11: Near-duplicate check

**Files:**
- Create: `src/sbl/dedup.py`, `tests/test_dedup.py`

**Interfaces:**
- Consumes: `Item`, `embed`, `Endpoint`.
- Produces: `normalise(text: str) -> str` (casefold, strip accents for comparison only, collapse whitespace); `char_ngram_jaccard(a: str, b: str, n: int = 5) -> float`; `find_near_duplicates(cands: list[Item], refs: list[Item], embed_ep: Endpoint | None, jaccard_thr: float = 0.5, cos_thr: float = 0.90) -> list[tuple[str, str, str]]` (cand id, ref id, `"ngram"` or `"embedding"`). CLI `sbl dedup --cands <jsonl> --refs data/testset/test.v1.jsonl data/devset/dev_public.v1.jsonl --out <clean.jsonl>` writes the kept items and a `dedup_report.json` with counts and pairs.

- [ ] **Step 1: Write failing tests**: `test_jaccard_identical == 1.0`; `test_jaccard_disjoint == 0.0`; `test_accent_insensitive`: `"perché"` vs `"perche"` normalise equal; `test_flags_paraphrase_by_embedding` with a stub `embed` returning near-parallel vectors → pair flagged `"embedding"`; `test_no_embed_endpoint` → n-gram only, no error.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**; embeddings from a local multilingual embedding GGUF served by `llama-server --embedding` (e.g. bge-m3; download with the author's OK).
- [ ] **Step 4: Run** → PASS; run on the pilot output; record counts.
- [ ] **Step 5: Commit** `feat: near-duplicate check against test and dev`.

---

### Task 12: Dev set and few-shot selection

**Files:**
- Create: `src/sbl/devset.py`, `tests/test_devset.py`

**Interfaces:**
- Consumes: deduplicated pilot items (Task 11).
- Produces: `select(pool: list[Item], n_dev: int = 60, n_fewshot: int = 10, seed: int = 13) -> tuple[list[Item], list[Item]]`; outputs `data/devset/dev_synth.v1.jsonl`, `prompts/fewshot.v1.jsonl`. CLI `sbl devset build --pool <jsonl>...`.

- [ ] **Step 1: Write failing tests**: disjoint outputs; few-shot covers every intent and both languages (at least one `multi_hop` qa and one `out_of_scope`); dev stratified by (lang, intent) within ±1 item of proportional; deterministic for a fixed seed.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**; pool may mix both pilot generators.
- [ ] **Step 4: Run** → PASS; build the real files; show the 10 few-shot examples to the author for a quick read (fix only clear label errors, recorded in `notes`).
- [ ] **Step 5: Commit** `feat: synthetic dev set and few-shot examples`.

---

### Task 13: Evaluation runner

**Files:**
- Create: `src/sbl/evaluate/__init__.py`, `src/sbl/evaluate/run.py`, `prompts/router_fewshot.v1.md`, `configs/eval/*.yaml`, `tests/test_eval_run.py`

**Interfaces:**
- Consumes: `call`, `Endpoint`, `QuotaExhausted` (Task 5), `parse_router_output`, `router_json_schema` (Task 3), `Item`, `append_jsonl`.
- Produces: `class EvalConfig(BaseModel)`: `name: str, endpoint: str, prompt: Literal["fewshot","short"], fewshot_path: Path | None, constrained: bool = True, max_tokens: int = 256, temperature: float = 0.0, warmup: int = 3`; `class Prediction(BaseModel)`: `item_id: str, config: str, raw_text: str, parsed: RouterOutput | None, latency_s: float, ttft_s: float | None, tokens_in: int | None, tokens_out: int | None, error: str | None`; `build_messages(cfg: EvalConfig, text: str, fewshot: list[Item]) -> list[dict]`; `run(cfg: EvalConfig, items: list[Item], out_path: Path) -> None`. CLI `sbl eval run --config configs/eval/<name>.yaml --split dev|test --out results/<split>/<name>.jsonl` (`--split test` refuses unless `--final` is passed; not used in this plan).

- [ ] **Step 1: Write failing tests**:
  - `test_fewshot_messages`: system prompt from `prompts/router_fewshot.v1.md`, then one user/assistant pair per few-shot item (assistant content = gold JSON), then the user text.
  - `test_run_resumes(tmp_path)`: 5 items, mocked endpoint raising `QuotaExhausted` on item 3 → file holds 2 predictions and the exception propagates; re-run → 5 predictions, items 1–2 not re-requested.
  - `test_warmup_not_recorded`: `warmup=3` → 3 extra calls made, not written.
  - `test_invalid_output_recorded`: endpoint returns prose → `parsed is None`, `raw_text` kept.
  - `test_unconstrained_flag`: `constrained=False` → no `json_schema` passed to `call`.
  - `test_test_split_requires_final`: CLI with `--split test` and no `--final` exits non-zero.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Eval configs for M1: `frontier-free` (free-tier frontier model; spec §7), `large-open-fewshot` (same family as the small candidates, e.g. Qwen3-8B Q4_K_M), `small-<candidate>-fewshot` for each 1–2B candidate (Apache-2.0/MIT only). Each local config names its `llama-server` endpoint.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: resumable evaluation runner`.

---

### Task 14: Metrics, confidence intervals, latency/memory/cost

**Files:**
- Create: `src/sbl/evaluate/metrics.py`, `src/sbl/evaluate/stats.py`, `src/sbl/measure.py`, `tests/test_metrics.py`, `tests/test_stats.py`, `tests/test_measure.py`

**Interfaces:**
- Consumes: `Item`, `Prediction`, `Price`.
- Produces:
  - `metrics.per_item(items: list[Item], preds: list[Prediction]) -> list[dict]` (per scored item: `label_exact`, `intent_ok`, `complexity_ok`, `acts_exact`, `json_valid`, `invented_articles: list[str]`); `metrics.score(items, preds) -> dict` with keys `n, n_contested, n_missing, json_valid_rate, intent_acc, intent_macro_f1, complexity_acc, complexity_macro_f1, multi_hop_recall, acts_exact, acts_micro_f1, acts_macro_f1, label_exact_match, invented_article_rate, by_group` (`by_group` keyed `lang=it`, `lang=en`, `origin=public_qa`, `origin=author`, `origin=synthetic`); `metrics.invented_articles(search_query: str, item: Item) -> list[str]`.
  - `stats.bootstrap_ci(values: Sequence[float], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]`; `stats.paired_diff_ci(a: Sequence[float], b: Sequence[float], ...) -> tuple[float, float, float]` (a − b).
  - `measure.latency_summary(preds: list[Prediction]) -> dict` (`p50_s, p95_s, ttft_p50_s`); `measure.cost_per_1k_api(mean_in: float, mean_out: float, price: Price) -> float`; `measure.cost_per_1k_local(mean_latency_s: float, watts: float, price_per_kwh: float) -> float`; `class MemorySampler` (context manager over a pid, samples RSS with psutil and per-process GPU memory with the method recorded in the spike; `.peak_mb -> dict`).
  - CLI `sbl eval score --split dev --results results/dev/*.jsonl --out results/dev/summary.json` and a Markdown table `results/dev/summary.md`.
- [ ] **Step 1: Write failing tests** (hand-computed values):
  - `test_label_exact_and_fields`: 4 items, predictions with known mistakes → `label_exact_match == 0.5`, `intent_acc == 0.75`, `acts_exact == 0.75`.
  - `test_missing_and_invalid_count_wrong`: 1 missing prediction + 1 `parsed=None` out of 4 → both count wrong on every field; `json_valid_rate == 0.75` (missing not counted as invalid JSON, reported as `n_missing == 1`).
  - `test_contested_excluded`: a `contested` item is excluded from all rates and counted in `n_contested`.
  - `test_multi_hop_recall`: gold multi_hop ×4, predicted multi_hop for 3 → `0.75`.
  - `test_invented_articles`: query `"Article 27 and Article 99 deployer"`, item text mentions `Article 27`, `relevant_provisions=[]` → `["99"]`; Italian `"art. 50"` with `relevant_provisions=["ai_act:art_50"]` → `[]`.
  - `test_by_group`: per-language rates computed on the right subsets.
  - `test_bootstrap_ci_degenerate`: all ones → `(1.0, 1.0, 1.0)`; `test_paired_diff_ci_sign`: a all 1, b all 0 → `(1.0, 1.0, 1.0)`; deterministic for fixed seed.
  - `test_latency_summary`: latencies 1..100 s → `p50_s == 50.5`, `p95_s == 95.05` (numpy linear interpolation).
  - `test_cost_api`: 1,000 in / 100 out tokens per request, price 1.0 / 2.0 per Mtok → `1.2` per 1k requests; `test_cost_local`: 0.5 s at 100 W and 0.30 €/kWh → `0.5*100/3.6e6*1000*0.30 ≈ 0.004167`.
  - `test_memory_sampler_current_process`: sampling `os.getpid()` while allocating 50 MB → `peak_mb["rss"] >= 50`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** (macro-F1 with scikit-learn; acts micro/macro-F1 via `MultiLabelBinarizer`).
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: metrics, bootstrap intervals, latency, memory and cost`.

---

### Task 15: Milestone 1 run on the dev set

Not code; produces the M1 numbers and two decisions. Needs: frozen test set committed, dev files built, the author's free-tier account for configuration 1 (author creates it and sets the key in `.env`; nothing paid).

**Files:**
- Create: `results/dev/*.jsonl`, `results/dev/summary.json`, `results/dev/summary.md`, `docs/decisions/m1-small-model-and-prompt.md`

- [ ] **Step 1:** Start each local model with `llama-server` (fixed settings: `-ngl 99 -c 4096 --parallel 1`, recorded in the eval config), run `uv run sbl eval run --split dev` for every config in `configs/eval/` while `MemorySampler` records memory. Expected: one predictions file per config, `n` = dev size, no errors except logged ones.
- [ ] **Step 2:** `uv run sbl eval score --split dev ...` → `summary.md` with, per config: label exact match (with CI), per-field metrics, JSON validity, invented-article rate, p50/p95, peak memory, cost per 1k (free tier at list-price equivalent; local at stated watts and €/kWh). The rewrite judge metric is absent until M2; say so in the file.
- [ ] **Step 3:** Choose the small base model (best dev label exact match among 1–2B candidates; ties → lower latency) and freeze `prompts/router_fewshot.v1.md` + `prompts/fewshot.v1.jsonl`. Write `docs/decisions/m1-small-model-and-prompt.md` (what was compared, numbers, choice, what these dev numbers do not show: provisional, small n, no rewrite metric).
- [ ] **Step 4: Commit** `results: milestone 1 dev-set measurements` (with the author's OK). Then write the M2 plan.
