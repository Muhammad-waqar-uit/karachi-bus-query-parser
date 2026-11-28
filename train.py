"""LoRA fine-tune Qwen2.5-0.5B-Instruct on train.jsonl.

Run inside the venv:  python train.py
Fits an 8 GB RTX 4060. If it runs out of memory, lower BATCH to 4.
"""
import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
BATCH = int(os.environ.get("BATCH", "8"))
EPOCHS = float(os.environ.get("EPOCHS", "3"))

print("cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported())

# transformers 5 renamed torch_dtype -> dtype; accept whichever this build has.
kw = {"dtype": torch.bfloat16}
try:
    model = AutoModelForCausalLM.from_pretrained(BASE, **kw)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

ds = load_dataset("json", data_files=os.path.join(HERE, "train.jsonl"))["train"]
print("train rows:", len(ds))

trainer = SFTTrainer(
    model=model,
    processing_class=tok,
    train_dataset=ds,
    peft_config=LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    ),
    args=SFTConfig(
        output_dir=os.path.join(HERE, "out"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=False,
        logging_steps=10,
        save_strategy="no",
        max_length=256,
        packing=False,
        report_to="none",
        gradient_checkpointing=True,
        warmup_steps=30,
        lr_scheduler_type="cosine",
    ),
)

trainer.train()
out = os.path.join(HERE, "lora-out")
trainer.model.save_pretrained(out)
tok.save_pretrained(out)
print("saved adapter ->", out)
