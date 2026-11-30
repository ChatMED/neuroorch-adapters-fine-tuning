"""QLoRA supervised fine-tuning of MedGemma 27B for one NeuroOrchestrator agent.

One run = one LoRA adapter. Run once per agent (see run_all.sh), or with
--agent all for a single adapter trained on every agent pooled.

  python train_sft.py --agent A23
  python train_sft.py --agent all --output-dir adapters

Loss is computed on the assistant JSON only (prompt/completion format).
Doctor-corrected examples are oversampled (--upsample-corrected) so the ~95%
of outputs accepted unchanged do not drown out the corrections.
"""
import argparse
import json
import os

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

from common import (AGENTS, LORA_EXCLUDE, LORA_TARGETS, agent_dir, filter_by_length,
                    load_model, load_tokenizer, read_jsonl, to_dataset)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, help=f"one of {AGENTS} or 'all'")
    ap.add_argument("--model", default="google/medgemma-27b-it")
    ap.add_argument("--data", default="data")
    ap.add_argument("--output-dir", default="adapters")
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--upsample-corrected", type=int, default=3,
                    help="repeat each doctor-corrected training example this many times")
    ap.add_argument("--no-4bit", action="store_true", help="bf16 LoRA instead of QLoRA")
    ap.add_argument("--no-bf16", action="store_true", help="fp32 (CPU smoke tests only)")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="debug: cap examples per split")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the last checkpoint in the output dir (e.g. after a walltime limit)")
    return ap.parse_args()


def main():
    a = parse()
    if a.agent != "all" and a.agent not in AGENTS:
        raise SystemExit(f"--agent must be one of {AGENTS} or 'all'")
    out_dir = os.path.join(a.output_dir, a.agent, "sft")
    d = agent_dir(a.data, "sft", a.agent)

    tok = load_tokenizer(a.model)
    train = read_jsonl(f"{d}/train.jsonl")[: a.limit]
    val = read_jsonl(f"{d}/validation.jsonl")[: a.limit]
    if not train:
        raise SystemExit(f"No training data in {d}")

    train, drop_tr = filter_by_length(tok, train, a.max_length, ["completion"])
    val, drop_va = filter_by_length(tok, val, a.max_length, ["completion"])
    n_corr = sum(r["corrected"] for r in train)
    train = train + [r for r in train if r["corrected"]] * (a.upsample_corrected - 1)
    print(f"[{a.agent}] train={len(train)} (corrected {n_corr} x{a.upsample_corrected}) "
          f"val={len(val)} dropped_over_{a.max_length}_tokens: train={drop_tr} val={drop_va}")

    cols = ["prompt", "completion"]
    train_ds, val_ds = to_dataset(train, cols), (to_dataset(val, cols) if val else None)

    model = load_model(a.model, load_4bit=not a.no_4bit, attn=a.attn, bf16=not a.no_bf16)
    if not a.no_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
        target_modules=LORA_TARGETS, exclude_modules=LORA_EXCLUDE,
        bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    has_eval = val_ds is not None and len(val_ds) > 0
    cfg = SFTConfig(
        output_dir=out_dir,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        max_length=a.max_length,
        completion_only_loss=True,
        packing=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=not a.no_bf16,
        eval_strategy="epoch" if has_eval else "no",
        save_strategy="epoch" if has_eval else "steps",
        save_steps=25,
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss" if has_eval else None,
        greater_is_better=False,
        save_total_limit=2,
        logging_steps=5,
        report_to="none",
        seed=a.seed,
        data_seed=a.seed,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds,
                         eval_dataset=val_ds if has_eval else None, processing_class=tok)
    last = None
    if a.resume and os.path.isdir(out_dir):
        ckpts = [d for d in os.listdir(out_dir) if d.startswith("checkpoint-")]
        if ckpts:
            last = os.path.join(out_dir, max(ckpts, key=lambda d: int(d.split("-")[1])))
            print(f"[{a.agent}] resuming from {last}")
    result = trainer.train(resume_from_checkpoint=last)

    final = os.path.join(out_dir, "final")
    trainer.save_model(final)
    tok.save_pretrained(final)
    metrics = {"agent": a.agent, "train_examples": len(train), "corrected": n_corr,
               "dropped_too_long": {"train": drop_tr, "val": drop_va},
               "train_loss": result.training_loss}
    if has_eval:
        metrics.update(trainer.evaluate())
    with open(os.path.join(final, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
