"""Optional DPO stage on top of an SFT adapter: corrected output (chosen) vs the
original agent output (rejected). Only worth running for agents with enough
pairs; by default agents with fewer than --min-pairs training pairs are skipped.

  python train_dpo.py --agent A4 --sft-adapter adapters/A4/sft/final

The reference policy is the SFT adapter itself (TRL copies it into a frozen
"ref" adapter), so DPO moves the model away from the SFT starting point only.
"""
import argparse
import json
import os

from peft import PeftModel, prepare_model_for_kbit_training
from trl import DPOConfig, DPOTrainer

from common import (AGENTS, agent_dir, filter_by_length, load_model, load_tokenizer,
                    read_jsonl, to_dataset)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, help=f"one of {AGENTS} or 'all'")
    ap.add_argument("--sft-adapter", required=True)
    ap.add_argument("--model", default="google/medgemma-27b-it")
    ap.add_argument("--data", default="data")
    ap.add_argument("--output-dir", default="adapters")
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--min-pairs", type=int, default=10)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args()


def main():
    a = parse()
    d = agent_dir(a.data, "dpo", a.agent)
    train = read_jsonl(f"{d}/train.jsonl")
    val = read_jsonl(f"{d}/validation.jsonl")
    if len(train) < a.min_pairs:
        print(f"[{a.agent}] only {len(train)} DPO pairs (< {a.min_pairs}); skipping DPO.")
        return

    tok = load_tokenizer(a.model)
    # length filter first, then --limit (so a smoke test picks pairs that fit)
    train, drop_tr = filter_by_length(tok, train, a.max_length, ["chosen", "rejected"])
    val, drop_va = filter_by_length(tok, val, a.max_length, ["chosen", "rejected"])
    train, val = train[: a.limit], val[: a.limit]
    print(f"[{a.agent}] DPO train={len(train)} val={len(val)} dropped_too_long={drop_tr + drop_va}")
    if not train:
        print(f"[{a.agent}] no DPO pairs fit in --max-length {a.max_length}; skipping DPO.")
        return
    cols = ["prompt", "chosen", "rejected"]
    train_ds = to_dataset(train, cols)
    val_ds = to_dataset(val, cols) if val else None

    base = load_model(a.model, load_4bit=not a.no_4bit, attn=a.attn, bf16=not a.no_bf16)
    if not a.no_4bit:
        base = prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, a.sft_adapter, is_trainable=True)

    has_eval = val_ds is not None and len(val_ds) > 0
    out_dir = os.path.join(a.output_dir, a.agent, "dpo")
    cfg = DPOConfig(
        output_dir=out_dir,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        beta=a.beta,
        max_length=a.max_length,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=not a.no_bf16,
        eval_strategy="epoch" if has_eval else "no",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=2,
        report_to="none",
        seed=a.seed,
        data_seed=a.seed,
    )
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=train_ds,
                         eval_dataset=val_ds if has_eval else None, processing_class=tok)
    trainer.train()

    final = os.path.join(out_dir, "final")
    # Save only the trained adapter (not the frozen "ref" copy TRL adds).
    trainer.model.save_pretrained(final, selected_adapters=["default"])
    tok.save_pretrained(final)
    metrics = {"agent": a.agent, "pairs": len(train)}
    if has_eval:
        metrics.update(trainer.evaluate())
    with open(os.path.join(final, "dpo_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
