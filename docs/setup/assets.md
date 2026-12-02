# Downloaded assets

Every tool, model, dataset or source snapshot this project downloads is listed here, so the setup
can be rebuilt on another machine. Add a row when you download something; never remove rows
(mark them `removed` with a date instead).

Paths are relative to `SBL_HOME` (default `E:\sbl`) unless they start with the repository root.

## Tools

| Name | Version / release | Source URL | Size | Licence | Local path | Used for | Downloaded on |
|---|---|---|---|---|---|---|---|
| llama.cpp, Windows Vulkan x64 build | b12921 (commit 08dc1cea9); zip sha256 `b81aca8b…f82c7` | https://github.com/ggml-org/llama.cpp/releases/download/b12921/llama-b12921-bin-win-vulkan-x64.zip | 36 MB | MIT | `tools/llama-b12921-vulkan/` (zip kept in `tools/`) | Serving and benchmarking GGUF models locally | 2026-12-02 |

## Models

| Name | Exact file / quantization | Source URL (with revision) | Size | Licence | Local path | Used for | Downloaded on |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B (GGUF) | `Qwen3.5-2B-Q4_K_M.gguf`, sha256 `aaf42c8b…699223` | https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf | 1.28 GB | Apache-2.0 | `models/Qwen3.5-2B-Q4_K_M.gguf` | Small model, configuration 3 (spike first) | 2026-12-02 |

## Datasets and source snapshots

| Name | Source URL | Retrieved on | Licence / reuse terms | Local path | Used for |
|---|---|---|---|---|---|
| FAQ pages (12 sources, IT + EN) | listed in `data/sources/ATTRIBUTION.md` | 2026-12-02 | Commission CC BY 4.0; EDPB reuse notice | raw HTML cache `raw/faq/`; questions in repo `data/sources/faq/candidates.jsonl` | Test and dev set candidates (`uv run sbl sources faq`) |

## Accounts and API keys (names only, never values)

| Service | Tier | Environment variable | Used for | Created on |
|---|---|---|---|---|
| _none yet_ | | | | |
