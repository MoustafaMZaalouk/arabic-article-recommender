"""Arabic article recommender: TF-IDF baseline vs AraBERT mean-pooled embeddings.

Evaluation uses SANAD category labels as a weak proxy for relevance:
precision@k = share of the k nearest articles that have the same category as the query.
"""
import json, random, time
import numpy as np, pandas as pd, torch, nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel

SEED, MODEL, MAX_LEN, BATCH = 42, "aubmindlab/bert-base-arabertv02", 128, 16
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

df = pd.read_csv("data/sample.csv")
nltk.download("stopwords", quiet=True)
sw = set(stopwords.words("arabic"))
clean = lambda t: " ".join(w for w in str(t).split() if w not in sw)
texts = [clean(t) for t in df.article]
labels = df.category.values

def p_at_k(sim, k):
    sim = sim.copy(); np.fill_diagonal(sim, -1)
    top = np.argsort(-sim, axis=1)[:, :k]
    return float((labels[top] == labels[:, None]).mean())

results = {}
# Baseline: TF-IDF
sim_tfidf = cosine_similarity(TfidfVectorizer(max_features=50000, sublinear_tf=True).fit_transform(texts))
results["tfidf"] = {f"p@{k}": p_at_k(sim_tfidf, k) for k in (1, 3, 5)}

# AraBERT: mean pooling over non-padding tokens, first MAX_LEN tokens only
tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
embs, t0 = [], time.time()
with torch.no_grad():
    for i in range(0, len(texts), BATCH):
        enc = tok(texts[i:i+BATCH], return_tensors="pt", truncation=True, max_length=MAX_LEN, padding=True)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1)
        embs.append(((h * m).sum(1) / m.sum(1)).numpy())
embs = np.vstack(embs)
sim_bert = cosine_similarity(embs)
results["arabert_mean_pool"] = {f"p@{k}": p_at_k(sim_bert, k) for k in (1, 3, 5)}
results["embed_seconds_cpu"] = round(time.time() - t0, 1)
results["n_articles"] = len(df); results["max_tokens"] = MAX_LEN
results["random_chance_p"] = float(sum((df.category.value_counts() / len(df)) ** 2))

# Example recommendations
ex = []
for q in (0, 1, 2):
    s = sim_bert[q].copy(); s[q] = -1
    ex.append({"query": {"category": labels[q], "text": df.article[q].strip()[:120]},
               "top3": [{"category": labels[j], "score": round(float(s[j]), 3), "text": df.article[j].strip()[:120]}
                        for j in np.argsort(-s)[:3]]})
results["examples"] = ex
json.dump(results, open("results.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in results.items() if k != "examples"}, indent=2))
