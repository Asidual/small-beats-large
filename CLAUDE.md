# CLAUDE.md — small-beats-large

Instructions for coding agents (and humans) working in this repository. Read this first, then
`docs/STATUS.md`.

## What this project is

A public, re-runnable pipeline that tests whether a fine-tuned 1–2B open model beats a larger
general model on one narrow task — routing user questions about EU/Italian AI and data regulation
for `Asidual/ai-act-navigator` — at a fraction of the latency, memory and cost, and says plainly
when fine-tuning is not worth it. Part of the author's AI-engineering portfolio.

- Design (approved): `docs/superpowers/specs/2026-12-02-small-beats-large-router-design.md`
- Current plan: `docs/superpowers/plans/2026-12-02-m0-m1-spike-testset-harness.md`
- Where things stand: `docs/STATUS.md`
- Setting up a machine: `docs/setup/README.md`
- Everything downloaded (tools, models, datasets): `docs/setup/assets.md`

## Working rules

- Talk to the author in Italian. Everything in the repository is in English.
- Never use code, data, prompts or details from the author's employer or past clients. Everything
  is built from scratch on public data.
- Zero monetary cost by default: local models and free tiers only. Any paid item needs a written
  plan (what, why, provider, price read from the provider's page with the date, expected total,
  hard cap) and the author's explicit yes.
- Every download (binaries, model weights, datasets) is announced to the author with file name,
  source and size and waits for their OK. After downloading, record it in `docs/setup/assets.md`.
- Honest numbers: every number reported says what it shows and what it does not.
- The test set is never used in prompts, few-shot examples or training. Model and prompt choices
  are made on the dev set only; the test set is run once, at the end.

## Commits

- Commit locally at the end of each plan task. Never push without the author's explicit OK.
- Conventional Commits: `<type>(<optional scope>): <imperative summary>`, summary ≤ 72 chars.

| Type | Use for |
|---|---|
| `feat` | new functionality (a stage, a CLI command, a metric) |
| `fix` | a bug fix |
| `test` | tests only |
| `refactor` | code change with no behaviour change |
| `docs` | documentation only (README, CLAUDE.md, docs/) |
| `build` | dependencies, packaging, tooling config |
| `chore` | housekeeping that fits nothing above |
| `data` | test set, labels, generated datasets, source snapshots |
| `results` | evaluation outputs, tables, decision records based on them |
| `exp` | throwaway experiments and spikes |

Scopes in use: `schema`, `data`, `sources`, `testset`, `generate`, `judge`, `dedup`, `train`,
`eval`, `report`, `publish`, `setup`. Commit messages end with the co-author line given to the
agent by the harness.

## Keeping the docs current (required, part of "done" for every task)

- Downloaded or installed something, or added an environment variable or account? Update
  `docs/setup/assets.md` and, if it changes the setup steps, `docs/setup/README.md`.
- Finished a plan task? Update `docs/STATUS.md` (what is done, what is next, open questions).
- Made a decision with numbers behind it? Add a record under `docs/decisions/`.
- Finished a milestone? Also update the agent's memory with the new state.
- The goal: the author can clone the repository on another PC and rebuild everything from these
  files alone.

## Environment notes

- Windows 11; large files (models, tools, raw downloads, the training environment) live under
  `SBL_HOME`, default `.sbl/` inside the repository (git-ignored). The author asked to keep
  everything local to the repository: do not put project files on other drives.
- Python is managed by uv (`uv run ...`); the CLI is `uv run sbl <stage>`.
- Write files UTF-8 without BOM, LF line endings. Do not rewrite files with Windows PowerShell 5.1
  `Get-Content`/`Set-Content` (it corrupts UTF-8); use Python, the Bash tool, or an editor. Do not
  pass multi-line commit messages through PowerShell here-strings; use Bash heredocs.
