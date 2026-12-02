# Small beats large

Can a fine-tuned 1–2B model beat a larger general model on a narrow task, at a fraction of the latency, memory and cost? This repository will answer that with a public, reproducible distillation pipeline and an honest comparison.

> **Status: planning (December 2026).** No code or results yet. This README is the plan.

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

## Task

To be chosen in the design phase. The candidate is structured classification or extraction on EU regulatory text, so the resulting model can serve as the local "cheap tier" router of [ai-act-navigator](https://github.com/Asidual/ai-act-navigator).
