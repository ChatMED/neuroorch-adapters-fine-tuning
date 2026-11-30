"""Full LLM evaluation: generate answers with the base and fine-tuned models, then judge them.

Step 1 - answers: MedGemma 27B is loaded once. For every agent it answers each example of the
  split three ways: base model, SFT adapter, DPO adapter (if the adapter exists). Answers go to
  eval/<agent>_<base|sft|dpo>_<split>_predictions.jsonl (greedy decoding, so reproducible).
  Files that are already complete are skipped, so an interrupted run can be restarted.
Step 2 - judge: calls llm_judge.py run + summarize (Claude compares base vs sft and base vs dpo).

  python llm_evaluation/run_evaluation.py --model models/medgemma-27b-it --no-4bit
  python llm_evaluation/run_evaluation.py --model models/medgemma-27b-it --agents A23 A4 --limit 5   # quick trial
  python llm_evaluation/run_evaluation.py --skip-judge        # answers only (no API key needed)
  python llm_evaluation/run_evaluation.py --skip-generation   # judge existing answers only
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

AGENTS = ["A0", "A1", "A21", "A22", "A23", "A24", "A25", "A3", "A4"]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def generate(model, tok, rows, out_path, max_new_tokens, label):
    import torch
    tmp = out_path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            enc = tok.apply_chat_template(r["prompt"], add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
            text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            f.write(json.dumps({"agent": r["agent"], "patient_id": r["patient_id"],
                                "session_id": r["session_id"], "corrected": r["corrected"],
                                "prediction": text}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  [{label}] {i + 1}/{len(rows)}", flush=True)
    os.replace(tmp, out_path)          # only complete files get the final name


def generate_all(a):
    jobs = []                          # (agent, variant, adapter_dir or None, rows, out_path)
    for ag in a.agents:
        rows = read_jsonl(os.path.join(a.data, "sft", ag, f"{a.split}.jsonl"))[: a.limit]
        if not rows:
            print(f"[{ag}] no {a.split} data in {a.data}/sft/{ag}; skipped")
            continue
        for v in ["base"] + a.compare:
            adapter = None if v == "base" else os.path.join(a.adapters, ag, v, "final")
            if adapter and not os.path.isdir(adapter):
                print(f"[{ag}] no {v} adapter ({adapter}); skipped")
                continue
            out = os.path.join(a.predictions, f"{ag}_{v}_{a.split}_predictions.jsonl")
            if len(read_jsonl(out)) == len(rows):
                print(f"[{ag}] {v}: answers already in {out}; skipped")
                continue
            jobs.append((ag, v, adapter, rows, out))
    if not jobs:
        return
    os.makedirs(a.predictions, exist_ok=True)
    from contextlib import nullcontext
    from peft import PeftModel
    from common import load_model, load_tokenizer

    print(f"Loading {a.model} ({'bf16' if a.no_4bit else '4-bit'}) ...")
    tok = load_tokenizer(a.model)
    model = load_model(a.model, load_4bit=not a.no_4bit, bf16=True)
    model.config.use_cache = True
    peft = None
    for ag, v, adapter, rows, out in jobs:
        print(f"[{ag}] {v}: generating {len(rows)} answers -> {out}")
        if adapter is None:
            m = peft if peft is not None else model
            ctx = peft.disable_adapter() if peft is not None else nullcontext()
            with ctx:
                m.eval()
                generate(m, tok, rows, out, a.max_new_tokens, f"{ag} {v}")
            continue
        name = f"{ag}_{v}"
        if peft is None:
            peft = PeftModel.from_pretrained(model, adapter, adapter_name=name)
        else:
            peft.load_adapter(adapter, adapter_name=name)
        peft.set_adapter(name)
        peft.eval()
        generate(peft, tok, rows, out, a.max_new_tokens, f"{ag} {v}")
        try:                           # free GPU memory; keep going if this PEFT version refuses
            if len(peft.peft_config) > 1:
                other = next(n for n in peft.peft_config if n != name)
                peft.set_adapter(other)
                peft.delete_adapter(name)
        except Exception:
            pass


def judge(a, extra):
    script = os.path.join(HERE, "llm_judge.py")
    common = ["--split", a.split, "--compare", *a.compare, "--agents", *a.agents,
              "--data", os.path.join(a.data, "sft"), "--predictions", a.predictions, "--out", a.out]
    run_opts = ["--model", a.judge_model, "--effort", a.effort]
    if a.limit:
        run_opts += ["--limit", str(a.limit)]
    if a.max_usd:
        run_opts += ["--max-usd", str(a.max_usd)]
    for cmd in (["run", *common, *run_opts, *extra], ["summarize", *common]):
        print("\n$ python", os.path.relpath(script), " ".join(cmd))
        subprocess.run([sys.executable, script, *cmd], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/medgemma-27b-it", help="base model dir or HF id")
    ap.add_argument("--adapters", default="adapters", help="dir with <agent>/<sft|dpo>/final")
    ap.add_argument("--data", default="data", help="dir with sft/<agent>/<split>.jsonl")
    ap.add_argument("--predictions", default="eval", help="where answers are written")
    ap.add_argument("--out", default="llm_evaluation", help="where judge results are written")
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    ap.add_argument("--compare", nargs="+", default=["sft", "dpo"], choices=["sft", "dpo"])
    ap.add_argument("--no-4bit", action="store_true", help="bf16 model (as in training); default 4-bit")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=None, help="only the first N examples per agent (trial run)")
    ap.add_argument("--judge-model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-usd", type=float, default=None, help="stop judging at this estimated API spend")
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--skip-judge", action="store_true")
    a, extra = ap.parse_known_args()   # unknown options are passed to `llm_judge.py run`

    if not a.skip_generation:
        generate_all(a)
    if not a.skip_judge:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set (see README); answers are saved, "
                             "re-run with --skip-generation once it is set.")
        judge(a, extra)


if __name__ == "__main__":
    main()
