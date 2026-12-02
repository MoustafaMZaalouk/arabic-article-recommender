"""Download a small, seeded sample of SANAD (CC BY 4.0) from the Hugging Face datasets server."""
import json, random, time, urllib.request, urllib.parse
import pandas as pd

DATASET, SPLIT, SEED = "khalidalt/SANAD", "test", 42
PER_CAT = 150
API = "https://datasets-server.huggingface.co"

def get(url):
    for _ in range(5):
        try:
            return json.load(urllib.request.urlopen(url, timeout=60))
        except Exception:
            time.sleep(2)
    raise RuntimeError(url)

size = get(f"{API}/size?dataset={DATASET}")
n = next(s["num_rows"] for s in size["size"]["splits"] if s["split"] == SPLIT)
rng = random.Random(SEED)
rows, seen = [], set()
while True:
    off = rng.randrange(0, n - 100)
    q = urllib.parse.urlencode(dict(dataset=DATASET, config="default", split=SPLIT, offset=off, length=100))
    for r in get(f"{API}/rows?{q}")["rows"]:
        if r["row_idx"] not in seen:
            seen.add(r["row_idx"]); rows.append(r["row"])
    df = pd.DataFrame(rows)
    if len(df) >= 7 * PER_CAT and df.category.value_counts().min() >= PER_CAT:
        break
    if len(seen) > 20000:
        break
df = df.groupby("category", group_keys=False).apply(lambda g: g.sample(min(PER_CAT, len(g)), random_state=SEED))
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df.to_csv("data/sample.csv", index=False)
print(df.category.value_counts())
