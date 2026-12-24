# Small beats large

Can a fine-tuned 1–2B model beat a larger general model on a narrow task, at a fraction of the latency, memory and cost? This repository will answer that with a public, reproducible distillation pipeline and an honest comparison.

> **Status: building (December 2026).** No results yet. Design: [docs/superpowers/specs/2026-12-02-small-beats-large-router-design.md](docs/superpowers/specs/2026-12-02-small-beats-large-router-design.md) · progress: [docs/STATUS.md](docs/STATUS.md).

## Planned pipeline

1. **Synthetic data:** a frontier model writes training examples for one narrow, verifiable task.
2. **Filtering:** a separate blind judge, validated against human labels, filters the examples.
3. **Training:** supervised fine-tuning with LoRA/QLoRA on a small open-weight model. Preference tuning (DPO) follows if it measurably helps.
4. **Export:** GGUF quantization for local inference with llama.cpp.
5. **Publish:** the model and a model card on the Hugging Face Hub. The dataset is published too, where licences allow.

## How it will be judged

A fixed held-out set, written before any training data, compares four setups:

| Setup | Quality | Latency p50 / p95 | Memory | $ per 1k requests |
|---|---|---|---|---|
| Frontier model, few-shot | – | – | – | – |
| Larger open model, no fine-tuning | – | – | – | – |
| Small model before fine-tuning | – | – | – | – |
| Small model after fine-tuning | – | – | – | – |

The write-up states two things separately: how much of the gain comes from choosing a smaller base model, and how much from fine-tuning. It also checks for regressions on general ability, and ends with a plain answer on when fine-tuning is worth it and when it is not.

## Run it

Needs [uv](https://docs.astral.sh/uv/), which also installs the pinned Python 3.12.

```
uv sync
uv run pytest
uv run sbl --help
```

The stages available today are `sources`, `prefill`, `testset`, `generate`, `dedup`, `devset` and `eval`; each has its own `--help`. The test set is not labelled and frozen yet, so `generate` refuses to run and there is nothing to evaluate: [docs/STATUS.md](docs/STATUS.md) says what is missing. Models, tools and the training environment: [docs/setup/README.md](docs/setup/README.md) and [docs/setup/assets.md](docs/setup/assets.md).

On Windows, if you redirect the output of `sbl --help` to a file, set `PYTHONUTF8=1` first: the help text has characters the default code page lacks.

## Task

A query router for [ai-act-navigator](https://github.com/Asidual/ai-act-navigator): given a user message about the AI Act, GDPR, NIS2 or the Italian AI law (Italian or English), output the intent, the acts involved, whether it needs the cheap or the strong tier, and a rewritten search query. Details in the design document.
