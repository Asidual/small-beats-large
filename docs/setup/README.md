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

Steps for llama.cpp, local training and each pipeline stage are added here as the plan's tasks
land.
