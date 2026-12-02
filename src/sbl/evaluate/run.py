"""Run one configuration over a split and record every prediction (design, 7 and 8).

One prediction per item, appended as soon as it arrives, so an interrupted run resumes where it
stopped. Server failures abort the run instead of being recorded as wrong answers: a crashed
server must not look like a bad model. The test split is run once, at the end, with `--final`.
"""

import json
import time
from pathlib import Path
from typing import Literal

import psutil
import yaml
from pydantic import BaseModel

from sbl.data import Item, append_jsonl, read_jsonl
from sbl.llm import Endpoint, call, load_endpoints, served_model
from sbl.manifest import sha256_file, write_manifest
from sbl.paths import REPO_ROOT
from sbl.schema import RouterOutput, parse_router_output, router_json_schema

PROMPTS = {
    "fewshot": REPO_ROOT / "prompts" / "router_fewshot.v1.md",
    "short": REPO_ROOT / "prompts" / "router_short.v1.md",
}
GUIDE_PATH = REPO_ROOT / "docs" / "labelling-guide.md"
DEVSET_DIR = REPO_ROOT / "data" / "devset"
TESTSET_DIR = REPO_ROOT / "data" / "testset"
GPU_PROCESS_NAMES = ("llama-server", "llama-bench", "ollama_llama_server", "lms")


class EvalAborted(RuntimeError):
    pass


class EvalConfig(BaseModel):
    name: str
    endpoint: str
    prompt: Literal["fewshot", "short"]
    fewshot_path: Path | None = None
    constrained: bool = True
    max_tokens: int = 256
    temperature: float = 0.0
    warmup: int = 3


class Prediction(BaseModel):
    item_id: str
    config: str
    raw_text: str
    parsed: RouterOutput | None
    latency_s: float
    ttft_s: float | None
    tokens_in: int | None
    tokens_out: int | None
    error: str | None = None


def load_config(path: Path) -> EvalConfig:
    with path.open(encoding="utf-8") as f:
        return EvalConfig.model_validate(yaml.safe_load(f))


def _repo_path(p: Path) -> Path:
    return p if p.is_absolute() else REPO_ROOT / p


def system_prompt(kind: str) -> str:
    text = PROMPTS[kind].read_text(encoding="utf-8")
    if kind == "fewshot":
        text += "\n" + GUIDE_PATH.read_text(encoding="utf-8")
    return text


def build_messages(cfg: EvalConfig, text: str, fewshot: list[Item]) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt(cfg.prompt)}]
    if cfg.prompt == "fewshot":
        for shot in fewshot:
            msgs.append({"role": "user", "content": shot.text})
            msgs.append({"role": "assistant", "content": shot.gold.model_dump_json()})
    msgs.append({"role": "user", "content": text})
    return msgs


def load_fewshot(cfg: EvalConfig) -> list[Item]:
    if cfg.prompt != "fewshot" or cfg.fewshot_path is None:
        return []
    path = _repo_path(cfg.fewshot_path)
    if not path.exists():
        raise FileNotFoundError(f"few-shot file missing: {path} (built by `sbl devset build`)")
    return read_jsonl(path, Item)


def load_split(split: str) -> list[Item]:
    if split == "dev":
        public = DEVSET_DIR / "dev_public.v1.jsonl"
        if not public.exists():
            raise FileNotFoundError(f"{public} missing; run `sbl testset build` first")
        return read_jsonl(public, Item) + read_jsonl(DEVSET_DIR / "dev_synth.v1.jsonl", Item)
    if split == "test":
        from sbl.freeze import assert_frozen_and_committed

        assert_frozen_and_committed(TESTSET_DIR)
        return read_jsonl(TESTSET_DIR / "test.v1.jsonl", Item)
    raise ValueError(f"unknown split {split!r}")


def other_gpu_processes() -> list[str]:
    """Inference processes running on this machine: latency measured next to them is not clean."""
    found = []
    for proc in psutil.process_iter(["pid", "name"]):
        name = (proc.info.get("name") or "").lower()
        if name.removesuffix(".exe").startswith(GPU_PROCESS_NAMES):
            found.append(f"{name} pid {proc.info['pid']}")
    return sorted(found)


def run(cfg: EvalConfig, items: list[Item], out_path: Path, ep: Endpoint | None = None) -> None:
    if ep is None:
        ep = load_endpoints(REPO_ROOT / "configs" / "endpoints.yaml")[cfg.endpoint]
    shots = load_fewshot(cfg)
    overlap = {s.id for s in shots} & {it.id for it in items}
    if overlap:
        raise ValueError(f"few-shot examples are also evaluation items: {sorted(overlap)}")
    done = {p.item_id for p in read_jsonl(out_path, Prediction)}
    todo = [it for it in items if it.id not in done]
    schema = router_json_schema() if cfg.constrained else None
    gpu_before = other_gpu_processes() if ep.local else []
    start = time.perf_counter()

    def ask(it: Item):
        result = call(
            ep,
            build_messages(cfg, it.text, shots),
            json_schema=schema,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
        )
        if result.error:
            raise EvalAborted(f"{cfg.name}: item {it.id}: {result.error}")
        return result

    try:
        for _ in range(cfg.warmup if todo else 0):
            ask(todo[0])
        for it in todo:
            result = ask(it)
            append_jsonl(
                out_path,
                Prediction(
                    item_id=it.id,
                    config=cfg.name,
                    raw_text=result.text,
                    parsed=parse_router_output(result.text),
                    latency_s=result.latency_s,
                    ttft_s=result.ttft_s,
                    tokens_in=result.tokens_in,
                    tokens_out=result.tokens_out,
                ),
            )
    finally:
        prompt_files = [PROMPTS[cfg.prompt]] + ([GUIDE_PATH] if cfg.prompt == "fewshot" else [])
        if cfg.prompt == "fewshot" and cfg.fewshot_path and _repo_path(cfg.fewshot_path).exists():
            prompt_files.append(_repo_path(cfg.fewshot_path))
        outputs = [out_path] if out_path.exists() else []
        write_manifest(
            out_path.parent,
            "eval-run",
            prompt_files,
            outputs,
            {
                "config": json.loads(cfg.model_dump_json()),
                "endpoint": ep.model_dump(mode="json"),
                "served": served_model(ep),
                "items": len(items),
                "predictions": len(read_jsonl(out_path, Prediction)),
                "prompt_sha256": {p.name: sha256_file(p) for p in prompt_files},
                "other_gpu_processes": gpu_before,
                "wall_s": round(time.perf_counter() - start, 1),
            },
            name=f"{out_path.stem}.manifest.json",
        )
