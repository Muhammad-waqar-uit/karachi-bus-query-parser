"""End-to-end demo: messy query -> model -> app route page.

  python demo.py "saddar se gulshan chorangi kaise jaun"
  python demo.py --mode base  "saddar se gulshan chorangi kaise jaun"
  python demo.py --both       "bhai mahtab cniema jaana hai"

The model only extracts two stop names. They are resolved to stop IDs from the
app's own registry and turned into the app's own link
(/search?from=<id>&to=<id>), so the route is planned by the existing engine.

Use --both to show the untuned and tuned model side by side for the demo video.
"""
import argparse
import difflib
import json
import os
import re
import sys
import urllib.parse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STOPS = os.environ.get(
    "STOPS_PATH",
    os.path.join(ROOT, "apps", "web", "public", "data", "raw", "normalized-stops.json"),
)
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER = os.path.join(HERE, "lora-out")
APP = os.environ.get("APP_URL", "http://localhost:3000")


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def load_registry():
    stops = json.load(open(STOPS, encoding="utf-8"))["stops"]
    by_norm = {}
    for s in stops:
        by_norm[norm(s["name"])] = s
        for alias in s.get("aliases", []):
            by_norm.setdefault(norm(alias), s)
    return stops, by_norm


def resolve(name, stops, by_norm):
    """Model output -> real stop. Exact/alias first, then closest name."""
    if not name:
        return (None, "none")
    key = norm(name)
    if key in by_norm:
        return by_norm[key], "exact"
    best = difflib.get_close_matches(key, list(by_norm), n=1, cutoff=0.72)
    if best:
        return by_norm[best[0]], "fuzzy"
    return None, "none"


def parse(text):
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    return d if isinstance(d, dict) else None


def load(mode):
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    if mode == "tuned":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, ADAPTER)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), AutoTokenizer.from_pretrained(BASE), device


SYSTEM = "Extract the start and destination stops from the Karachi bus query. Reply with JSON only."


def ask(model, tok, device, query):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=48, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return text, parse(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--mode", choices=["base", "tuned"], default="tuned")
    ap.add_argument("--both", action="store_true", help="show base and tuned side by side")
    args = ap.parse_args()
    query = " ".join(args.query)

    stops, by_norm = load_registry()
    modes = ["base", "tuned"] if args.both else [args.mode]

    print(f"QUERY: {query}\n")
    for mode in modes:
        model, tok, device = load(mode if mode == "tuned" else "base")
        raw, pred = ask(model, tok, device, query)
        print(f"[{mode}] {raw}")

        if pred:
            a, how_a = resolve(pred.get("from"), stops, by_norm)
            b, how_b = resolve(pred.get("to"), stops, by_norm)
            if a and b:
                link = f"{APP}/search?from={urllib.parse.quote(a['id'])}&to={urllib.parse.quote(b['id'])}"
                print(f"   resolved: {a['name']} ({how_a}) -> {b['name']} ({how_b})")
                print(f"   route:    {link}")
            else:
                print(f"   could not resolve to two stops ({how_a}/{how_b})")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print()

    print("Start the app with `pnpm dev`, then open the route link above.")


if __name__ == "__main__":
    main()
