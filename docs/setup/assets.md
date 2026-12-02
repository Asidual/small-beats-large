# Downloaded assets

Every tool, model, dataset or source snapshot this project downloads is listed here, so the setup
can be rebuilt on another machine. Add a row when you download something; never remove rows
(mark them `removed` with a date instead).

Paths are relative to `SBL_HOME` (default `.sbl/` in the repository, git-ignored) unless they start
with the repository root.

## Tools

| Name | Version / release | Source URL | Size | Licence | Local path | Used for | Downloaded on |
|---|---|---|---|---|---|---|---|
| llama.cpp, Windows Vulkan x64 build | b12921 (commit 08dc1cea9); zip sha256 `b81aca8b…f82c7` | https://github.com/ggml-org/llama.cpp/releases/download/b12921/llama-b12921-bin-win-vulkan-x64.zip | 36 MB | MIT | `tools/llama-b12921-vulkan/` (zip kept in `tools/`) | Serving and benchmarking GGUF models locally | 2026-12-02 |

## Models

| Name | Exact file / quantization | Source URL (with revision) | Size | Licence | Local path | Used for | Downloaded on |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B (GGUF) | `Qwen3.5-2B-Q4_K_M.gguf`, sha256 `aaf42c8b…699223` | https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf | 1.28 GB | Apache-2.0 | `models/Qwen3.5-2B-Q4_K_M.gguf` | Small model, configuration 3 (spike first) | 2026-12-02 |
| Qwen3.5-35B-A3B (GGUF) | `Qwen3.5-35B-A3B-Q4_K_M.gguf`, sha256 `3b46d106…494375` | https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/bc014a17be43adabd7066b7a86075ff935c6a4e2/Qwen3.5-35B-A3B-Q4_K_M.gguf | 22.0 GB | Apache-2.0 | `models/Qwen3.5-35B-A3B-Q4_K_M.gguf` | Pre-fill of public labels (not a compared configuration); memory check in the spike | 2026-12-02 |

## Datasets and source snapshots

| Name | Source URL | Retrieved on | Licence / reuse terms | Local path | Used for |
|---|---|---|---|---|---|
| FAQ pages (12 sources, IT + EN) | listed in `data/sources/ATTRIBUTION.md` | 2026-12-02 | Commission CC BY 4.0; EDPB reuse notice | raw HTML cache `raw/faq/`; questions in repo `data/sources/faq/candidates.jsonl` | Test and dev set candidates (`uv run sbl sources faq`) |
| Legal texts: AI Act, GDPR, NIS2 (EN + IT XHTML, 6 files, 5.6 MB) and Law 132/2025 (Normattiva, act page + 33 article pages incl. earlier versions of amended articles, ~0.2 MB) | https://publications.europa.eu/resource/celex/{32024R1689,32016R0679,32022L2555} (Accept: application/xhtml+xml; Accept-Language: eng/ita); https://www.normattiva.it/uri-res/N2Ls?urn:nir:stato:legge:2025-09-23;132 | 2026-12-02 | EU: reuse with acknowledgement (Decision 2011/833/EU); IT law: official act, no copyright | raw cache `raw/legal/`; articles in repo `data/sources/legal/provisions.jsonl` | Anchors for synthetic generation (`uv run sbl sources legal`) |

## Accounts and API keys (names only, never values)

| Service | Tier | Environment variable | Used for | Created on |
|---|---|---|---|---|
| _none yet_ | | | | |
