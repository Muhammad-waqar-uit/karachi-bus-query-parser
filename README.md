# Karachi bus query parser — Qwen2.5-0.5B + LoRA

A 0.5B model that turns a messy Karachi bus query in **Roman Urdu, English or Urdu
script** into the two stops the rider means:

```
"saddar se gulshan chorangi kaise jaun"
   -> {"from": "Saddar", "to": "Gulshan Chorangi"}
```

Built for **Kahan Jana Hai**, an offline-capable PWA and Android app for Karachi bus
routes. The model only extracts stops — the app's TypeScript engine does the routing,
so the model can never invent a bus route.

- **Model + GGUF:** <https://huggingface.co/abdul1977ghaffar/karachi-bus-query-parser>
- **Hackathon entry:** `showcase/qwen-local-hackathon-2026/kahan-jana-hai/`

## Results

201 held-out queries, unseen templates, identical for both runs:

| | Base | Fine-tuned |
| --- | ---: | ---: |
| Valid JSON | 100% | 100% |
| Both stops exactly right | 8% | **65%** |
| Start stop right | 23% | 82% |
| Destination right | 18% | 78% |
| Case/punctuation-insensitive | 8% | 75% |
| Hand-written queries (16) | 12% | 81% |
| Queries with no place (15) | 100% | 100% |

Full per-group table and failure list: `results/RESULTS.md`.

## Layout

| File | What it does |
| --- | --- |
| `make_data.py` | Builds `train.jsonl` / `test.jsonl` from the app's stop registry |
| `hand_train.txt`, `hand_test.txt` | Hand-written queries (`query|from|to`) |
| `train.py` | LoRA fine-tune (TRL `SFTTrainer`), 27 min on an 8 GB RTX 4060 |
| `eval.py` | Scores base vs tuned on the held-out set |
| `report.py` | Writes `results/RESULTS.md` |
| `merge.py` | Merges the adapter into fp16 weights |
| `demo.py` | Query → model → resolvable app route link |
| `Modelfile` | Ollama definition for the quantized GGUF |

Weights, the LoRA adapter and the GGUF are **not** in this repo — they are on
Hugging Face (the adapter is 34 MB, the Q4_K_M GGUF is 380 MB).

## Reproduce

```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers peft trl datasets accelerate sentencepiece gguf

# set STOPS_PATH to the app's normalized-stops.json registry
python make_data.py          # -> train.jsonl, test.jsonl
python eval.py base          # "before"
python train.py              # ~27 min on an 8 GB GPU
python eval.py tuned         # "after"
python report.py             # -> results/RESULTS.md
```

For the app demo, train the adapter first, start the app, and set `STOPS_PATH` to
its `normalized-stops.json`. Then run
`python demo.py --both "saddar se gulshan chorangi kaise jaun"`; set `APP_URL` if the
app is not at `http://localhost:3000`.

## Run the quantized model

```bash
huggingface-cli download abdul1977ghaffar/karachi-bus-query-parser \
  karachi-q4_k_m.gguf Modelfile --local-dir karachi
cd karachi && ollama create kahan-jana-hai -f Modelfile
ollama run kahan-jana-hai "tower jana hai"       # {"from": null, "to": "Tower"}
```

## Data

5,641 training rows generated from the app's 1,631-stop Karachi registry (2010 route
listing + OpenStreetMap names, ODbL), varied by Roman Urdu spelling variants, typos,
casing, one-stop queries balanced across the `from`/`to` fields, and queries with no
place at all. 24 phrasings written by hand. No public dataset, no scraping.

The held-out split uses different templates, different stop pairs and its own fixed
seed, so it is not memorised and does not change between runs.

The generated training and test files are included. The source stop registry is not;
to regenerate the files, set `STOPS_PATH` to an available `normalized-stops.json`.

## Limitations

- 201 held-out rows: percentages are indicative; one row ≈ 0.5% overall.
- Confuses look-alike registry entries (`Abidabad Khadda Market` vs `Khadda Market`).
- One-stop queries depend on wording for which field the stop belongs to.
- Only 269 of 1,631 stops carry an Urdu alias, so Urdu-script coverage is partial.
- The quantized file was spot-checked, not re-scored end to end.

## License

Fine-tune of Qwen2.5-0.5B-Instruct (Apache-2.0). Stop names include OpenStreetMap
data (© OpenStreetMap contributors, ODbL).

## Authorship and repository history

Project, dataset design, model training and evaluation: Muhammad Waqar
([@Muhammad-waqar-uit](https://github.com/Muhammad-waqar-uit)). GitHub Copilot
assisted with preparing this repository snapshot; the original project authorship
remains with Muhammad Waqar.

This is a separate source snapshot from
[karachi-bus-route-finder](https://github.com/Muhammad-waqar-uit/karachi-bus-route-finder).
Creating this repository does not remove, rewrite or erase the earlier repository
or its history.
