"""Shared helpers: model/tokenizer loading, LoRA config, dataset loading."""
import json
import os

import torch
from datasets import Dataset
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
                          AutoTokenizer, BitsAndBytesConfig)

AGENTS = ["A0", "A1", "A21", "A22", "A23", "A24", "A25", "A3", "A4"]

# Attention + MLP projections of the language model. The vision tower and the
# multimodal projector of medgemma-27b-it are excluded: training is text-only.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_EXCLUDE = r".*(vision_tower|vision_model|multi_modal_projector).*"


def load_tokenizer(model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_id, load_4bit=True, attn="sdpa", bf16=True):
    """Loads medgemma-27b-it (multimodal checkpoint) or medgemma-27b-text-it."""
    config = AutoConfig.from_pretrained(model_id)
    is_multimodal = getattr(config, "vision_config", None) is not None
    cls = AutoModelForImageTextToText if is_multimodal else AutoModelForCausalLM
    dtype = torch.bfloat16 if bf16 else torch.float32
    kwargs = dict(dtype=dtype, attn_implementation=attn)
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_storage=dtype)
        kwargs["device_map"] = {"": int(os.environ.get("LOCAL_RANK", 0))}
    elif torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = cls.from_pretrained(model_id, **kwargs)
    model.config.use_cache = False
    return model


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def n_tokens(tok, messages):
    ids = tok.apply_chat_template(messages, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "keys"):  # BatchEncoding in newer versions
        ids = ids["input_ids"]
    return len(ids)


def filter_by_length(tok, rows, max_length, fields):
    """Drop examples longer than max_length instead of truncating them:
    truncation would cut the target JSON and teach the model to stop mid-output."""
    keep, dropped = [], 0
    for r in rows:
        longest = max(n_tokens(tok, r["prompt"] + r[f]) for f in fields)
        if longest <= max_length:
            keep.append(r)
        else:
            dropped += 1
    return keep, dropped


def to_dataset(rows, columns):
    return Dataset.from_list([{c: r[c] for c in columns} for r in rows])


def agent_dir(data_dir, kind, agent):
    return os.path.join(data_dir, kind, agent)


def legacy_gpu_compat():
    """On GPUs older than compute capability 8.0 (e.g. Colab T4), switch TRL to its own
    fp32 fallback: its fused kernels need bf16->fp32 matmuls and Triton bf16, which those
    GPUs lack. Used only for testing; no effect on A100/L4/H100/GH200."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) >= (8, 0):
        return False
    import importlib
    for name in ("trl.kernels.chunked_logprob", "trl.kernels.chunked_divergence"):
        try:
            m = importlib.import_module(name)
        except Exception:
            continue
        for flag in ("_MM_OUT_DTYPE", "_TRITON_AVAILABLE"):
            if hasattr(m, flag):
                setattr(m, flag, False)
    print("[compat] GPU compute capability < 8.0 (e.g. T4): TRL fp32 fallback enabled "
          "(slower; for testing only)")
    return True


legacy_gpu_compat()
