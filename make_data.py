"""Build train.jsonl / test.jsonl for the Kahan Jana Hai query parser.

Input  : apps/web/public/data/raw/normalized-stops.json  (real app stops)
Output : train.jsonl, test.jsonl

Task the model learns: messy query -> {"from": <canonical stop>, "to": <canonical stop>}
The route engine still does the routing; the model only reads the query.

Run from this directory:  python make_data.py
"""
import json
import os
import random
import re

seed = int(os.environ.get("SEED", "11"))
random.seed(seed)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STOPS_PATH = os.environ.get(
    "STOPS_PATH",
    os.path.join(ROOT, "apps", "web", "public", "data", "raw", "normalized-stops.json"),
)
OUT_TRAIN = os.path.join(HERE, "train.jsonl")
OUT_TEST = os.path.join(HERE, "test.jsonl")


def is_urdu(x):
    return isinstance(x, str) and any("\u0600" <= c <= "\u06ff" for c in x)


def urdu_alias(stop):
    for a in stop.get("aliases", []):
        if is_urdu(a):
            return a
    return None


# A stop name is only useful to the model if a person could plausibly type it.
NOISE = re.compile(r"^\(|^#|\bstop no\b", re.I)


def usable(name):
    if not name or len(name) < 3 or len(name) > 48:
        return False
    if NOISE.search(name):
        return False
    if not any(c.isalpha() for c in name):
        return False
    return True


raw = json.load(open(STOPS_PATH, encoding="utf-8"))["stops"]
seen, items = set(), []
for s in raw:
    name = (s.get("name") or "").strip()
    if not usable(name) or name.lower() in seen:
        continue
    seen.add(name.lower())
    items.append({"name": name, "ur": urdu_alias(s)})

print(f"{len(items)} usable stops of {len(raw)}; {sum(1 for i in items if i['ur'])} have an Urdu alias")

if len(items) < 100:
    raise SystemExit("Not enough usable stops - check the STOPS_PATH and field names.")

# ---------------------------------------------------------------- templates
# "train" phrasings and "test" phrasings are deliberately different, so the
# test set measures unseen wording, not memorised templates.
ROMAN = {
    "train": {
        "both": [
            "{a} se {b} kaise jaun", "{a} se {b} tak konsi bus jati hai",
            "mujhe {b} jana hai {a} se", "{b} jana hai, main {a} mein hoon",
            "{a} se {b} ka rasta batao", "{a} se {b} kaun si bus milegi",
            "{a} se {b} jane ke liye kya karun", "main {a} pe hoon aur {b} pohanchna hai",
            "{a} se {b} tak bus number batao", "{a} to {b} bus", "from {a} to {b}",
            "how to go from {a} to {b}", "which bus goes from {a} to {b}",
            "i am at {a}, need to reach {b}", "{a} {b}", "bus route {a} {b}",
            "{b} ke liye bus {a} se", "{a} se {b} jane wali bus",
            "{a} se {b} kaise pohanchun", "kya {a} se {b} ki direct bus hai",
            "{a} wali bus {b} jati hai kya", "{a} - {b}", "{a} -> {b} bus kaun si hai",
            "{a} se {b} kitne stop hain", "bus {a} se {b}",
            "abhi {a} mein khara hoon, manzil {b} hai",
            "{a} se nikalna hai, {b} jana hai",
            "{a} se chal kar {b} tak jana hai",
            "mujhe {a} se {b} tak jana hai, kaunsi bus",
            "{a} se nikalna hy, manzil {b} hai",
            "{a} se {b} tak ka safar kese karein",
            "{a} sy {b} tk ka safar kesay karein",
            "please {a} se {b} tak ka rasta batao",
        ],
        # One-stop phrasings. The stop belongs in "to" here, and the wording should
        # make that unambiguous, otherwise the model defaults to "from" because it
        # sees the first place in a two-stop query as the start.
        "dest": [
            "{b} jana hai", "{b} ki bus", "{b} ke liye konsi bus", "bus to {b}",
            "{b} kaise jaun", "how to reach {b}", "{b} ka rasta",
            "{b} jane wali bus konsi hai",
            "{b} tak jana hai", "{b} tak kaise jaun", "{b} tak konsi bus jati hai",
            "{b} tak bus kaunsi hai", "mujhe {b} jana hai", "{b} jane ke liye bus batao",
            "{b} pohanchne ke liye bus batao", "{b} ki taraf jana hai",
            "destination {b} hai", "i want to go to {b}",
        ],
        # One-stop phrasings where the stop belongs in "from".
        "start": [
            "{a} se konsi bus milti hai", "bus from {a}", "{a} se bus",
            "{a} se kahan kahan ki bus jati hai",
            "{a} se kaunsi bus jati hai", "{a} se konsi gari milegi",
            "{a} se buses", "main {a} se start karunga",
            "{a} se nikalna hai", "{a} se jana hai", "{a} say konsi bus",
            "from {a} which bus", "{a} se kon si bus chalti hai",
            "{a} se kahan ja sakta hoon",
        ],
        # Queries with no place in them. The model must answer null/null here,
        # otherwise it invents stops for "bus ka kiraya kitna hai".
        "none": [
            "hello", "bus ka kiraya kitna hai", "kal ka mausam kaisa hoga",
            "assalam o alaikum", "mujhe madad chahiye", "thanks",
            "how much is the fare", "bus kis time tak chalti hai",
            "kya yeh app free hai", "live tracking hai kya",
            "mujhe bus number chahiye", "fare kitna hoga",
            "AC bus hai kya", "shukriya bhai", "good morning",
            "app kaise install karun", "kya yeh offline chalta hai",
            "salam", "kitne baje se bus milti hai",
            "last bus kis waqt tak hai", "kya app mein map hai",
            "mujhe koi bus nahi mil rahi", "student discount hai kya",
            "bus zyada crowded hoti hai", "aaj rush zyada hai",
            "what time does the bus start", "is there an AC bus",
            "how does this app work", "i need help", "bus fare please",
            "thank you", "hello koi hai", "aap kaise hain",
            "kya aap urdu samajhte hain", "bus mein change kaise karun",
            "kitni der mein bus aayegi", "kya pay karna hota hai",
        ],
    },
    "test": {
        "both": [
            "{a} se {b} jane ka sabse asan tareeqa", "bhai {b} jana hai, abhi {a} mein khara hoon",
            "{a} se nikalna hai, manzil {b} hai", "{b} pohanchne ke liye {a} se kaunsi gari pakarun",
            "{a} say {b} ka bus route dikhao", "routes between {a} and {b}",
            "going {a} to {b}, which bus?", "{a} sy {b} bus mil jaye gi?",
            "{a} se {b} tak ka safar kaise karein",
        ],
        "dest": ["mujhe {b} pohanchna hai", "{b} tak bus batao", "need a bus for {b}"],
        "start": ["{a} se kaunsi buses chalti hain", "buses leaving {a}"],
        "none": [
            "mujhe ek sawal poochna hai", "good morning", "is app free",
            "kia aap meri madad kar sakte hain",
        ],
    },
}
URDU = {
    "train": {
        "both": [
            "{a} سے {b} کیسے جاؤں", "{a} سے {b} تک کون سی بس جاتی ہے",
            "مجھے {b} جانا ہے {a} سے", "{a} {b} بس",
        ],
        "dest": ["{b} جانا ہے", "{b} کی بس"],
    },
    "test": {"both": ["{a} سے {b} جانے کا راستہ بتائیں"]},
}

PRE = ["", "", "", "bhai ", "yaar ", "sir ", "please ", "excuse me ", "assalam o alaikum ", "bhaiya ", "boss "]
SUF = ["", "", "", " please", " plz", " jaldi", " ?", " batao", " bata do"]

# Roman Urdu has no standard spelling; vary the same words both tie.
VARIANTS = {
    "se": ["se", "say", "sy"], "kaise": ["kaise", "kese", "kaisay", "kesay"],
    "jana": ["jana", "jaana"], "jaun": ["jaun", "jau", "jaoon"],
    "mujhe": ["mujhe", "mjhe", "muje", "mujy"], "hai": ["hai", "hy", "hay", "he"],
    "konsi": ["konsi", "kaunsi", "kon si", "kaun si"], "kaunsi": ["kaunsi", "konsi"],
    "bus": ["bus", "bas", "buss"], "tak": ["tak", "tk"],
    "ke liye": ["ke liye", "k liye", "kliye"], "batao": ["batao", "bta do", "bataiye"],
    "main": ["main", "mein", "mai"], "kya": ["kya", "kia"], "jati": ["jati", "jaati"],
    "rasta": ["rasta", "raasta"],
}


def typo(s):
    if len(s) < 6 or random.random() > 0.3:
        return s
    # never mangle a digit: "Korangi No. 1" -> "Korangi No. " is unlearnable
    body = [i for i in range(1, len(s) - 1) if not s[i].isdigit()]
    if not body:
        return s
    i = random.choice(body)
    op = random.choice(["drop", "swap", "dup"])
    if op == "drop":
        return s[:i] + s[i + 1:]
    if op == "swap":
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s[:i] + s[i] + s[i:]


def name_form(n):
    s = n.replace("-", " ") if random.random() < 0.5 else n
    if random.random() < 0.7:
        s = s.lower()
    return typo(s)


def spell(t):
    for k, vs in VARIANTS.items():
        t = re.sub(rf"\b{re.escape(k)}\b", lambda m: random.choice(vs), t)
    return t


SYSTEM = "Extract the start and destination stops from the Karachi bus query. Reply with JSON only."


def build(kind, a, b, split):
    use_urdu = (
        kind in URDU.get(split, {})
        and random.random() < 0.18
        and (a is None or a["ur"])
        and (b is None or b["ur"])
    )
    if use_urdu:
        q = random.choice(URDU[split][kind]).format(
            a=a["ur"] if a else "", b=b["ur"] if b else ""
        )
    else:
        t = spell(random.choice(ROMAN[split][kind]))
        q = t.format(a=name_form(a["name"]) if a else "", b=name_form(b["name"]) if b else "")
        q = random.choice(PRE) + q + random.choice(SUF)
        # People type in every case. Without this the model drifts to Title Case
        # on names like "Haji camp" and misses them on an exact-match test.
        r = random.random()
        if r < 0.30:
            q = q.lower()
        elif r < 0.45:
            q = q.title()
        elif r < 0.55:
            q = q.upper()
    q = re.sub(r"\s+", " ", q).strip()
    return q, {"from": a["name"] if a else None, "to": b["name"] if b else None}


def pick_pairs(n, banned):
    out = set()
    guard = 0
    while len(out) < n and guard < n * 200:
        guard += 1
        i, j = random.sample(range(len(items)), 2)
        if (i, j) not in banned:
            out.add((i, j))
    return list(out)


def gen(split, c, banned):
    rows = []
    pairs = pick_pairs(c["both"], banned)
    rows += [("both",) + build("both", items[i], items[j], split) for i, j in pairs]
    rows += [("dest",) + build("dest", None, random.choice(items), split) for _ in range(c["dest"])]
    rows += [("start",) + build("start", random.choice(items), None, split) for _ in range(c["start"])]
    rows += [("none",) + build("none", None, None, split) for _ in range(c["none"])]
    return rows, set(pairs)


def dedupe(rows, avoid=()):
    seen, out = set(avoid), []
    for k, q, a in rows:
        if q not in seen:
            seen.add(q)
            out.append((k, q, a))
    return out


def load_hand(filename):
    """Optional hand-written file: one 'query|from|to' per line. Blank side = null."""
    path = os.path.join(HERE, filename)
    rows = []
    if not os.path.exists(path):
        return rows
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "|" not in line:
            continue
        parts = [x.strip() for x in line.split("|")]
        while len(parts) < 3:
            parts.append("")
        q, a, b = parts[0], parts[1], parts[2]
        rows.append(("hand", q, {"from": a or None, "to": b or None}))
    return rows


def msgs(q, a):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": q},
        {"role": "assistant", "content": json.dumps(a, ensure_ascii=False)},
    ]


hand_train = load_hand("hand_train.txt")
hand_test = load_hand("hand_test.txt")

# The test split gets its own fixed RNG and is built first, so it stays the
# same file even when the training data changes. Before/after stays comparable.
train_pairs = set()
test_rows, held = gen("test", {"both": 120, "dest": 30, "start": 20, "none": 15}, set())
test = dedupe(test_rows) + hand_test

random.seed(seed + 1)
train_rows, _ = gen("train", {"both": 3400, "dest": 800, "start": 800, "none": 600}, held)
train = dedupe(train_rows, avoid={q for _, q, _ in test}) + hand_train * 3
random.shuffle(train)

with open(OUT_TRAIN, "w", encoding="utf-8") as f:
    for _, q, a in train:
        f.write(json.dumps({"messages": msgs(q, a)}, ensure_ascii=False) + "\n")
with open(OUT_TEST, "w", encoding="utf-8") as f:
    for k, q, a in test:
        f.write(json.dumps({"kind": k, "messages": msgs(q, a)}, ensure_ascii=False) + "\n")

print(f"hand_train={len(hand_train)} hand_test={len(hand_test)}")
print(f"train {len(train)} | test {len(test)}")
print(f"wrote {OUT_TRAIN}")
print(f"wrote {OUT_TEST}")
