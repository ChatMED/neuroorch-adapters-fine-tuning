#!/usr/bin/env bash
# One-time setup: Python environment + MedGemma 27B download.
#
#   bash setup.sh                 # venv, packages, model -> models/medgemma-27b-it
#   bash setup.sh --no-model      # venv and packages only
#   bash setup.sh --hf-repo       # also download https://huggingface.co/ChatMED-Project/neuroorch-adapters
#
# Before the model download (MedGemma is a gated model):
#   1. Log in on huggingface.co, open https://huggingface.co/google/medgemma-27b-it
#      and accept the Health AI Developer Foundations terms.
#   2. Create a read token at https://huggingface.co/settings/tokens and either run
#      `hf auth login` or `export HF_TOKEN=hf_...` before this script.
set -euo pipefail
cd "$(dirname "$0")"

MODEL_ID=${MODEL_ID:-google/medgemma-27b-it}
MODEL_DIR=${MODEL_DIR:-models/medgemma-27b-it}
VENV=${VENV:-.venv}
GET_MODEL=1; GET_REPO=0
for arg in "$@"; do
  case "$arg" in
    --no-model) GET_MODEL=0 ;;
    --hf-repo)  GET_REPO=1 ;;
    *) echo "unknown option: $arg"; exit 2 ;;
  esac
done

echo "== Python environment ($VENV)"
[ -d "$VENV" ] || python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip
# torch first: the default Linux wheel is a CUDA build. For a specific CUDA version see
# https://pytorch.org/get-started/locally/
python -m pip install "torch>=2.6"
python -m pip install -r requirements.txt "huggingface_hub[cli]>=0.34"
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

if [ "$GET_MODEL" = 1 ]; then
  echo "== Downloading $MODEL_ID -> $MODEL_DIR (~55 GB)"
  if ! hf auth whoami >/dev/null 2>&1 && [ -z "${HF_TOKEN:-}" ]; then
    echo "Not logged in to Hugging Face. Run 'hf auth login' (or export HF_TOKEN=...) and re-run."
    exit 1
  fi
  hf download "$MODEL_ID" --local-dir "$MODEL_DIR"
fi

if [ "$GET_REPO" = 1 ]; then
  echo "== Downloading ChatMED-Project/neuroorch-adapters -> hf/neuroorch-adapters"
  hf download ChatMED-Project/neuroorch-adapters --local-dir hf/neuroorch-adapters
  echo "Copy or link its data folders so that data/sft/<agent>/ and data/dpo/<agent>/ exist (see README)."
fi

echo
echo "Done. Activate with:  source $VENV/bin/activate"
[ "$GET_MODEL" = 1 ] && echo "Train with:          python train_sft.py --agent A23 --model $MODEL_DIR --no-4bit --max-length 10240"
exit 0
