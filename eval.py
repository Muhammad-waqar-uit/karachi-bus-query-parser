"""Score the model on the held-out test set.

  python eval.py base     # untuned baseline ("before")
  python eval.py tuned    # after LoRA training

Writes results/<mode>.json and prints one summary line.
"""
import json
import os
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
mode = sys.argv[1] if len(sys.argv) > 1 else "base"
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER = os.path.join(HERE, "lora-out")
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(BASE)
try:
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
except TypeError:
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
if mode == "tuned":
    from peft import PeftModel

    if not os.path.isdir(ADAPTER):
        raise SystemExit(f"No adapter at {ADAPTER} - run train.py first.")
    model = PeftModel.from_pretrained(model, ADAPTER)
model.to(device).eval()


def parse(text):
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    return d if isinstance(d, dict) else None


rows = [json.loads(l) for l in open(os.path.join(HERE, "test.jsonl"), encoding="utf-8")]
results = []
print(f"scoring {len(rows)} held-out queries on {device}", flush=True)
for i, r in enumerate(rows):
    msgs = r["messages"][:2]
    gold = json.loads(r["messages"][2]["content"])
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inp, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id
        )
    text = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    results.append(
        {
            "kind": r.get("kind", "both"),
            "query": msgs[1]["content"],
            "gold": gold,
            "raw": text,
            "pred": parse(text),
        }
    )
    if (i + 1) % 25 == 0:
        print(f"  {i + 1}/{len(rows)}", flush=True)

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", f"{mode}.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)

n = len(results)
ok = sum(
    1
    for x in results
    if x["pred"] and x["pred"].get("from") == x["gold"]["from"] and x["pred"].get("to") == x["gold"]["to"]
)
valid = sum(1 for x in results if x["pred"])
print(f"{mode}: valid JSON {valid}/{n} = {valid/n:.0%} | exact match {ok}/{n} = {ok/n:.0%}")
