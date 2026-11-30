# MedGemma 27B fine-tuning for NeuroOrchestrator agents

LoRA fine-tuning of [`google/medgemma-27b-it`](https://huggingface.co/google/medgemma-27b-it)
for the nine agents of the NeuroOrchestrator neurology decision-support pipeline
(ChatMED project). The model is trained on physician-reviewed agent outputs: one
adapter per agent, trained with supervised fine-tuning (SFT). Agents with enough
physician corrections also get a DPO stage. Fine-tuned models are evaluated
against the base model with a clinical LLM judge (Claude).

## Data and adapters

The training data and the trained adapters are on Hugging Face:
**https://huggingface.co/ChatMED-Project/neuroorch-adapters**

This repository contains only code. Put the data in `data/` with this layout:

```
data/sft/<agent>/{train,validation,test}.jsonl   # SFT examples
data/dpo/<agent>/{train,validation,test}.jsonl   # preference pairs (chosen = corrected, rejected = original)
```

Agents: `A0` data extraction, `A1` risk assessment / red flags, `A21` anatomical
localization, `A22` pathophysiology, `A23` differential diagnosis, `A24` ranking,
`A25` re-estimation after new results, `A3` clarifying questions, `A4` investigation
planning. `data/sft/all` holds all agents pooled, for training one shared adapter.

Record format (one JSON object per line):

```json
{
  "prompt": [
    {"role": "system", "content": "<agent instruction + JSON output rules>"},
    {"role": "user", "content": "<agent input>"}
  ],
  "completion": [{"role": "assistant", "content": "<target JSON>"}],
  "agent": "A23", "patient_id": "CASE-347", "session_id": "...",
  "corrected": false, "source": "physician_accepted"
}
```

DPO records have `prompt`, `chosen`, `rejected` instead of `completion`.
`corrected` is `true` when a physician did not accept the original output and the
target is a corrected version.

The dataset has 60 cases, split at case level and stratified by difficulty
(42 / 9 / 9 cases, 70 / 15 / 15 %, seed 42). It contains 2,833 supervised examples,
197 of them preference pairs.

## Contents

| File | What it does |
|---|---|
| `common.py` | Model and tokenizer loading, LoRA target modules, data helpers |
| `train_sft.py` | LoRA / QLoRA SFT of one agent (loss on the assistant JSON only) |
| `train_dpo.py` | DPO on top of an SFT adapter |
| `llm_evaluation/run_evaluation.py` | Generates base / SFT / DPO answers on the test split, then runs the LLM judge |
| `llm_evaluation/llm_judge.py` | Blinded pairwise clinical evaluation of base vs fine-tuned outputs with Claude |
| `setup.sh` | Creates the Python environment and downloads MedGemma 27B |
| `requirements.txt` | Python packages and the versions the code was tested with |

## Setup

### 1. MedGemma access (once)

MedGemma is a gated model on Hugging Face:

1. Log in at huggingface.co, open https://huggingface.co/google/medgemma-27b-it and
   accept the **Health AI Developer Foundations** terms.
2. Create a **read** token at https://huggingface.co/settings/tokens.
3. Log in on the machine where you train: `hf auth login` (paste the token), or
   `export HF_TOKEN=hf_...`.

### 2. Environment and model: `setup.sh`

```bash
bash setup.sh                # venv in .venv, packages, model -> models/medgemma-27b-it
bash setup.sh --hf-repo      # also downloads the data/adapters repo -> hf/neuroorch-adapters
bash setup.sh --no-model     # packages only
source .venv/bin/activate
```

The model takes about 55 GB of disk. Change where it goes with
`MODEL_DIR=/path/to/medgemma-27b-it bash setup.sh`, and pass the same path to
`--model` when training. On an HPC system, put it on project or scratch storage,
not in your home directory.

Manual alternative:

```bash
pip install torch && pip install -r requirements.txt "huggingface_hub[cli]"
hf download google/medgemma-27b-it --local-dir models/medgemma-27b-it
```

### 3. Data

Download the data from https://huggingface.co/ChatMED-Project/neuroorch-adapters
(or with `bash setup.sh --hf-repo`) and place it so that this layout exists:

```
neuroorch-finetune/
├── data/sft/<agent>/{train,validation,test}.jsonl
├── data/dpo/<agent>/{train,validation,test}.jsonl
└── models/medgemma-27b-it/        # from setup.sh
```

## Training

### Hyperparameters

The adapters on Hugging Face were trained with these settings: bf16 LoRA on one
4×GH200 node per agent, JUPITER supercomputer, EuroHPC.

**SFT (`train_sft.py`)**

| Parameter | Value | Flag |
|---|---|---|
| Base model | `google/medgemma-27b-it` (local copy in `models/medgemma-27b-it`) | `--model` |
| Precision | bf16 LoRA (no quantization) | `--no-4bit` |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | `--lora-r`, `--lora-alpha`, `--lora-dropout` |
| LoRA targets | `q,k,v,o,gate,up,down_proj` of the language model; vision tower and projector excluded | `common.py` |
| Learning rate, schedule | 1e-4, cosine, 3 % warm-up | `--lr` |
| Epochs | 3 (best epoch by validation loss is kept) | `--epochs` |
| Batch size × gradient accumulation | 1 × 8 (effective 8) | `--batch-size`, `--grad-accum` |
| Max sequence length | 10,240 tokens (longer examples dropped, not truncated) | `--max-length` |
| Corrected-example oversampling | ×3 | `--upsample-corrected` |
| Loss | completion only (assistant JSON) | |
| Gradient checkpointing | on | |
| Seed | 42 | `--seed` |

All agents use the same settings. The hyperparameters were chosen based on best practices
for LoRA fine-tuning and the team's experience; the epoch with the lowest validation loss was kept.

**DPO (`train_dpo.py`)**, run only for agents with ≥ 10 training pairs (A23, A3, A4):

| Parameter | Value | Flag |
|---|---|---|
| Starting point / reference policy | the agent's SFT adapter | `--sft-adapter` |
| β | 0.1 | `--beta` |
| Learning rate, schedule | 1e-5, cosine, 10 % warm-up | `--lr` |
| Epochs | 2 | `--epochs` |
| Batch size × gradient accumulation | 1 × 4 | `--grad-accum` |
| Max sequence length | 10,240 tokens | `--max-length` |
| Minimum pairs | 10 | `--min-pairs` |

### Commands

```bash
# SFT, one agent (as used for the released adapters)
python train_sft.py --agent A23 --model models/medgemma-27b-it --no-4bit --max-length 10240 --output-dir adapters
# -> adapters/A23/sft/final

# all agents
for A in A0 A1 A21 A22 A23 A24 A25 A3 A4; do
  python train_sft.py --agent $A --model models/medgemma-27b-it --no-4bit --max-length 10240 --output-dir adapters
done

# DPO on top of the SFT adapter
python train_dpo.py --agent A23 --model models/medgemma-27b-it --no-4bit --max-length 10240 \
       --sft-adapter adapters/A23/sft/final --output-dir adapters
# -> adapters/A23/dpo/final
```

- **QLoRA (4-bit):** leave out `--no-4bit`. It fits on a single GPU.
- **Continuing after a time limit:** add `--resume` and training picks up from the last checkpoint.
- **Smoke test:** `--limit 8 --epochs 1`.

## LLM evaluation (`llm_evaluation/`)

The evaluation has two steps, both run by one script:

| Step | Script | What it does |
|---|---|---|
| 1. Answers | `run_evaluation.py` | MedGemma 27B answers every test example three times: base model, SFT adapter, DPO adapter (where one exists). Greedy decoding, so the answers are reproducible. |
| 2. Judge | `llm_judge.py` (called by `run_evaluation.py`) | Claude compares base vs SFT and base vs DPO answers and writes the summary table. |

### Before you start

- Trained adapters in `adapters/<agent>/sft/final` and `adapters/<agent>/dpo/final`.
  These are either your own, from the Training section, or the released ones from
  https://huggingface.co/ChatMED-Project/neuroorch-adapters placed in that layout.
- The test data in `data/sft/<agent>/test.jsonl` and the base model in `models/medgemma-27b-it` (see Setup).
- A GPU machine for step 1, with the same hardware as training: bf16 needs about 60 GB of
  GPU memory, while 4-bit (leave out `--no-4bit`) fits on a single 24–40 GB GPU but gives
  slightly different answers.
- An Anthropic API key for step 2. The judge calls the Anthropic API. Create a key at
  https://console.anthropic.com and set it as an environment variable; the script reads
  it from there. Never put the key in the code or commit it.

```bash
export ANTHROPIC_API_KEY=sk-ant-...          # Linux/macOS
# PowerShell:  $env:ANTHROPIC_API_KEY="sk-ant-..."
```

### Run

```bash
# quick trial: 2 agents, 5 examples each (checks that everything works, costs a few dollars)
python llm_evaluation/run_evaluation.py --model models/medgemma-27b-it --no-4bit --agents A23 A4 --limit 5

# full evaluation: all 9 agents, whole test split, judge stops at an estimated $50
python llm_evaluation/run_evaluation.py --model models/medgemma-27b-it --no-4bit --max-usd 50
```

- **Answers:** written to `eval/<agent>_<base|sft|dpo>_test_predictions.jsonl`.
- **Judge results:** each judgment goes to `llm_evaluation/results_test.jsonl`, and
  the table per agent to `llm_evaluation/summary_test.csv`, which is also printed.
- **Restarting:** both steps can be restarted. Complete answer files are not generated
  again, and finished judgments are skipped. After an interruption or when the `--max-usd`
  limit is reached, run the same command again.

Steps separately:

```bash
python llm_evaluation/run_evaluation.py --model models/medgemma-27b-it --no-4bit --skip-judge   # answers only, no API key
python llm_evaluation/run_evaluation.py --skip-generation                                       # judge existing answers only
```

Options of `run_evaluation.py`:

| Group | Options |
|---|---|
| What to evaluate | `--agents A4 A23`, `--compare sft` (only SFT), `--split validation`, `--limit N` |
| Paths | `--adapters`, `--data`, `--predictions`, `--out` |
| Judge | `--judge-model`, `--effort low/medium/high`, `--max-usd` |

Any other option is passed on to `llm_judge.py run`, e.g. `--orders 1`
(no order swap, half the cost) or `--with-reference`.

### How the judge works (`llm_judge.py`)

- The judge (Claude, default `claude-opus-5-5`) sees the agent's system prompt, the
  agent's input, and the two anonymous answers.
- It rates each answer on the physicians' scale: **good / acceptable / wrong / unsafe**.
  It also lists errors and omissions, and says which answer is clinically better.
  Step-specific checks are part of the prompt, e.g. that A4 must not order a lumbar
  puncture before imaging excludes raised ICP.
- **Position bias:** every pair is judged twice with the order swapped. A preference
  counts only if both orders agree; otherwise it is a tie.
- **Blinding:** both answers are re-serialised (JSON normalised, code fences removed)
  so formatting does not show which model wrote which. The reference is hidden by
  default (`--with-reference` shows it).
- **Summary per agent:** % good+acceptable, % unsafe, win/tie/loss, and the
  per-patient mean score difference (good 3 … unsafe 0) with a bootstrap 95 % CI.
  `verdict` says whether the fine-tuned model is significantly better, worse, or no different.

`llm_judge.py` can also be run on its own, for answers produced elsewhere. Each line of a
predictions file is `{"session_id": ..., "prediction": "<model output>"}`, in the same
order as the data file:

```bash
python llm_evaluation/llm_judge.py run --limit 5        # small trial, prints cost
python llm_evaluation/llm_judge.py run --max-usd 50     # resumable
python llm_evaluation/llm_judge.py summarize
```

Options: `--split`, `--compare`, `--agents`, `--model`, `--effort`, `--orders 1`,
`--workers N`, `--data`, `--predictions`, `--out`. `--calibrate --calibration-file
<csv>` judges only the physician-adjudicated cases (CSV columns
`patient_id, agent, rating`) and reports how well the judge agrees with the physicians.
