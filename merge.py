"""Merge the LoRA adapter into the base weights -> merged (fp16).

  python merge.py

Next (for GGUF + Ollama), see model-card.md.
"""
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER = os.path.join(HERE, "lora-out")
OUT = os.path.join(HERE, "merged")

try:
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16)

model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload()
model.save_pretrained(OUT, safe_serialization=True)
AutoTokenizer.from_pretrained(BASE).save_pretrained(OUT)
print("merged ->", OUT)
