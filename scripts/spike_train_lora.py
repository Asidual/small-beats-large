"""Spike (Task 1): can this machine train a LoRA adapter on Qwen3.5-2B?

Throwaway check, not the training stage. It runs a short LoRA fine-tune on toy router examples
built from provision titles (never test or dev items), then reports whether training ran on the
GPU, step time, peak memory, and whether the loss went down (the model can fit 32 examples).

Run in the separate training environment (see docs/spike-2026-12.md):
    .sbl/venv-train/Scripts/python.exe -I scripts/spike_train_lora.py
        --model .sbl/models/hf/Qwen3.5-2B
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# No downloads behind the author's back: transformers otherwise fetches compiled "hub kernels"
# (e.g. kernels-community/fla, which needs triton and fails on Windows). Offline, and any
# Hugging Face cache stays inside the repository.
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("HF_HOME", str(REPO / ".sbl" / "hf-home"))

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

SYSTEM = "Route the user message. Reply with the router JSON only."
QUESTIONS = {
    "it": ["Cosa prevede la norma su: {t}?", "Mi spieghi {t}?", "{t}: quali obblighi ho?"],
    "en": ["What does the rule on {t} say?", "Can you explain {t}?", "{t}: what must I do?"],
}


def toy_examples(n: int, seed: int) -> list[tuple[str, str]]:
    rows = [
        json.loads(line)
        for line in (REPO / "data/sources/legal/provisions.jsonl").open(encoding="utf-8")
    ]
    rng = random.Random(seed)
    out = []
    for p in rng.sample([r for r in rows if r["title"]], n):
        title = p["title"][:120]
        msg = rng.choice(QUESTIONS[p["lang"]]).format(t=title.lower())
        label = {"intent": "qa", "acts": [p["act"]], "complexity": "simple", "search_query": title}
        out.append((msg, json.dumps(label, ensure_ascii=False)))
    return out


def load_model(path: str, dtype: torch.dtype):
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype), "AutoModelForCausalLM"
    except (ValueError, KeyError) as e:
        print(f"causal LM class not available ({e.__class__.__name__}); using image-text-to-text")
        return AutoModelForImageTextToText.from_pretrained(path, dtype=dtype), "ImageTextToText"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--out", default=str(REPO / ".sbl" / "runs" / "spike-lora"))
    args = ap.parse_args()

    report: dict = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}
    report["gpu_available"] = torch.cuda.is_available()
    if not torch.cuda.is_available():
        print(json.dumps(report, indent=2))
        print("NO GPU visible to torch")
        return 1
    dev = torch.device("cuda")
    report["device"] = torch.cuda.get_device_name(0)
    dtype = getattr(torch, args.dtype)

    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.perf_counter()
    model, cls = load_model(args.model, dtype)
    model.to(dev)
    report.update(model_class=cls, load_s=round(time.perf_counter() - t0, 1))
    print(f"loaded {cls} in {report['load_s']} s", flush=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    # Language-model linear layers only; the vision tower (if loaded) stays untouched.
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    targets = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and name.endswith(suffixes)
        and "visual" not in name
        and "vision" not in name
    ]
    report["lora_target_layers"] = len(targets)
    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=targets
    )
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report["trainable_params"] = trainable
    print(f"LoRA on {len(targets)} layers, {trainable:,} trainable parameters", flush=True)

    batches = []
    for msg, label in toy_examples(args.n, seed=7):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(label + tok.eos_token, add_special_tokens=False)["input_ids"]
        batches.append((p_ids + a_ids, [-100] * len(p_ids) + a_ids))

    def collate(rows):
        width = max(len(r[0]) for r in rows)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = torch.full((len(rows), width), pad)
        labels = torch.full((len(rows), width), -100)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, (x, y) in enumerate(rows):
            ids[i, : len(x)] = torch.tensor(x)
            labels[i, : len(y)] = torch.tensor(y)
            mask[i, : len(x)] = 1
        return ids.to(dev), labels.to(dev), mask.to(dev)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    losses, times, tokens = [], [], 0
    rng = random.Random(0)
    for step in range(args.steps):
        rows = rng.sample(batches, args.batch)
        ids, labels, mask = collate(rows)
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        losses.append(loss.item())
        tokens += int(mask.sum())
        print(f"step {step:3d} loss {losses[-1]:.4f} {times[-1]:.2f}s", flush=True)

    steady = times[3:] or times
    report.update(
        steps=args.steps,
        batch=args.batch,
        dtype=args.dtype,
        loss_first5=round(sum(losses[:5]) / 5, 4),
        loss_last5=round(sum(losses[-5:]) / 5, 4),
        any_nan=any(x != x for x in losses),
        step_s_median=round(sorted(steady)[len(steady) // 2], 3),
        train_tokens_per_s=round(tokens / sum(times), 1),
        peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
    )
    model.save_pretrained(args.out)
    report["adapter_saved"] = args.out

    model.eval()
    msg, label = toy_examples(args.n, seed=7)[0]
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        out = model.generate(**enc, max_new_tokens=80, do_sample=False)
    report["sample_input"] = msg
    report["sample_output"] = tok.decode(
        out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True
    )
    report["sample_expected"] = label
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
