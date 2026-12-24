# Setting up a machine

How to rebuild this project's environment from scratch. Keep this file current: any step that a new
machine needs goes here, and every download goes in `assets.md`.

## Reference machine

The numbers in this repository were measured on:

- AMD Ryzen AI Max PRO 390 with Radeon 8050S graphics (Strix Halo family, gfx1151), 12 cores;
- 64 GB unified memory, 16 GB reserved to the GPU by default;
- Windows 11 Pro, WSL2 with Ubuntu available.

Other machines work; latency and memory numbers will differ.

## Prerequisites

- Git.
- [uv](https://docs.astral.sh/uv/) (installs and manages Python; the project pins Python 3.12 in
  `.python-version`).
- About 60–80 GB free disk for models and caches, on the drive holding the repository.

## Steps

1. Clone the repository.
2. Large files go to `.sbl/` inside the repository (git-ignored). To put them elsewhere, set
   `SBL_HOME`.
3. `uv sync` in the repository root.
4. Copy `.env.example` to `.env` and fill the API keys listed in `assets.md` (free tiers only).
5. Download the tools and models listed in `assets.md` into the listed paths.

6. Check: `uv run pytest` passes and `uv run sbl --help` lists the pipeline stages.

The local endpoints the pipeline expects are in `configs/endpoints.yaml`, the evaluation
configurations in `configs/eval/`. How each stage was run so far is in `docs/STATUS.md`.

## Local training environment (Windows + AMD GPU)

Training runs in a separate environment, `.sbl/venv-train/`, because the PyTorch ROCm wheels
are Windows-specific and large; the project's own `uv` environment stays portable.

1. Download the four ROCm files listed in `assets.md` (PyTorch for Windows + ROCm) into
   `.sbl/downloads/rocm-7.2.1/`, with the exact file names shown there (note the `+` in the
   torch file name).
2. `uv venv --python 3.12 .sbl/venv-train`
3. `uv pip install --python .sbl/venv-train/Scripts/python.exe -r configs/train-env-windows-rocm.txt`
4. Download the Qwen3.5-2B Hugging Face files listed in `assets.md` into
   `.sbl/models/hf/Qwen3.5-2B/`.
5. Check: `.sbl/venv-train/Scripts/python.exe -I scripts/spike_train_lora.py --model .sbl/models/hf/Qwen3.5-2B`
   should end with a loss near zero and a JSON report.

Training scripts set `USE_HUB_KERNELS=NO` and `HF_HUB_OFFLINE=1`: otherwise `transformers`
downloads compiled kernels from the Hugging Face Hub on its own (they need `triton`, which this
platform lacks, and the download is not announced).
