---
language:
  - ur
  - en
library_name: peft
base_model: Qwen/Qwen2.5-0.5B-Instruct
tags:
  - lora
  - gguf
  - roman-urdu
  - structured-extraction
  - transport
license: apache-2.0
datasets:
  - karachi-stop-registry
---

# Karachi bus query parser — Qwen2.5-0.5B-Instruct + LoRA

Turns a messy Karachi bus query, typed in Roman Urdu, English or Urdu script, into
the two stops the rider means:

```
"saddar se gulshan chorangi kaise jaun"
   -> {"from": "Saddar", "to": "Gulshan Chorangi"}
```

Built for **[Kahan Jana Hai](https://karachi-bus-route-finder-web.vercel.app/)**, an
offline-installable PWA and Android app for Karachi bus routes.

**The model does not route.** It only extracts two stop names; the app's TypeScript
engine finds the buses. A 0.5B model cannot be trusted to remember bus numbers, and
this design means it never has to.

## Base and method

| | |
| --- | --- |
| Base | `Qwen/Qwen2.5-0.5B-Instruct` |
| Method | LoRA r=16, alpha=32, dropout 0.05, `all-linear` |
| Training | 3 epochs, effective batch 16, lr 2e-4 cosine, 30 warmup, max_length 256, bf16 |
| Tooling | transformers 5.24.1, trl 1.19.0, peft 0.22.0, torch 2.6.0+cu124 |
| Hardware | RTX 4060 Laptop GPU 8 GB — **27 min**, final loss 0.720 |
| Data | 5,641 train / 201 held-out |

Dataset: generated from the app's own 1,631-stop Karachi registry (2010 route
listing + OpenStreetMap names, ODbL), varied with Roman Urdu spelling variants
(`se/say/sy`, `kaise/kese`), letter typos, casing, one-stop queries balanced between
the `from` and `to` fields, and queries with no place at all that must return
nulls. 24 further phrasings written by hand. No public dataset and no scraping.

The held-out set uses **different templates, different stop pairs and its own fixed
seed**, so it measures unseen wording rather than memorised templates.

## Results — 201 held-out queries, same model before and after

| | Base | Fine-tuned |
| --- | ---: | ---: |
| Valid JSON | 100% | 100% |
| Both stops exactly right | 8% | **65%** |
| Start stop right | 23% | 82% |
| Destination right | 18% | 78% |
| Case/punctuation-insensitive | 8% | 75% |
| Hand-written queries (16) | 12% | 81% |
| Both stops present (120) | 0% | 57% |
| Destination only (30) | 0% | 73% |
| Start only (20) | 0% | 65% |
| No place at all (15) | 100% | **100%** |

The untuned model answers in the wrong *shape* — `{"start_stop": …,
"destination_stop": …}` — and often splits the sentence wrongly, which is why it
scores near zero on content despite emitting valid JSON.

Remaining misses are mostly 1–2 character slips in a stop name (`Kharadar` →
`Kharkaradar`), which the app's typo-tolerant matcher repairs, and one-stop queries
where the wording is ambiguous about which field the stop belongs to.

## Files

| File | What it is |
| --- | --- |
| `karachi-q4_k_m.gguf` | **Q4_K_M GGUF, 380 MB** — the file to run. `general.file_type = 15` |
| `Modelfile` | Ollama Modelfile (Qwen chat template + system prompt + stop tokens) |
| `adapter_model.safetensors`, `adapter_config.json` | The LoRA adapter itself (34 MB), usable on top of the base model |
| `RESULTS.md` | Per-group evaluation table with example outputs |

## Run it

### Ollama (recommended)

```bash
huggingface-cli download abdul1977ghaffar/karachi-bus-query-parser \
  karachi-q4_k_m.gguf Modelfile --local-dir karachi
cd karachi
ollama create kahan-jana-hai -f Modelfile
ollama run kahan-jana-hai "saddar se gulshan chorangi kaise jaun"
```

```json
{"from": "Saddar", "to": "Gulshan Chorangi"}
```

Measured on the author's laptop (Ollama 0.40.18): loads **100% on GPU** (936 MB with a
32k context), about **44–106 tok/s** on an RTX 4060.

### Transformers + PEFT

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(BASE)
model = PeftModel.from_pretrained(
    AutoModelForCausalLM.from_pretrained(BASE), "abdul1977ghaffar/karachi-bus-query-parser"
)
SYSTEM = "Extract the start and destination stops from the Karachi bus query. Reply with JSON only."
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "tower jana hai"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=48, do_sample=False)[0][ids.shape[1]:]))
# {"from": null, "to": "Tower"}
```

The adapter alone does not include the base weights — load
`Qwen/Qwen2.5-0.5B-Instruct` first, as above.

## Behaviour notes

- **Two stops** → both fields filled.
- **One stop** → the other field is `null`. `"tower jana hai"` → `{"from": null, "to": "Tower"}`.
- **No place at all** → `{"from": null, "to": null}`. `"bus ka kiraya kitna hai"` → both null.
- Returns **canonical stop names** from the registry, even when the user misspells them.
- 269 of 1,631 stops carry an Urdu alias, so Urdu-script coverage is partial.
- Stop names include OpenStreetMap data (© OpenStreetMap contributors, ODbL).

## Limitations

- Trained on ~5.6k synthetic queries; 201 held-out rows means percentages are
  indicative, not precise (one row ≈ 0.5% overall, ≈ 3–5% in the 20–30 row groups).
- Confuses look-alike registry entries (`Abidabad Khadda Market` vs `Khadda Market`).
- One-stop queries depend on wording; an ambiguous phrasing may pick the wrong field.
- Never evaluated on a phone; the quantized file's accuracy is assumed close to fp16
  but was not re-scored end to end.

## License and credit

Fine-tune of Qwen2.5-0.5B-Instruct (Apache-2.0). Stop names include OpenStreetMap
data (ODbL). App: Kahan Jana Hai.
