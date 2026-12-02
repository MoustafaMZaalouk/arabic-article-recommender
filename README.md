# Arabic Article Recommender (AraBERT vs TF-IDF)

Content-based "similar articles" recommender for Arabic news text. It embeds each article with AraBERT (mean pooling), ranks neighbours by cosine similarity, and compares this against a TF-IDF baseline.

*AI-assisted educational project.* Rebuilt in December 2026 from an earlier Colab notebook that had no saved results; every number below comes from running `recommend.py` in this repo.

## Data
SANAD Arabic news corpus (CC BY 4.0), Hugging Face `khalidalt/SANAD`, test split. `fetch_data.py` downloads a seeded sample of 1050 articles, 150 per category (Culture, Finance, Medical, Politics, Religion, Sports, Tech). The sample is included in `data/sample.csv`. Please cite and credit the SANAD authors if you reuse it.

## Method
1. Remove Arabic stopwords (NLTK list).
2. Baseline: TF-IDF (50k features, sublinear tf), cosine similarity.
3. AraBERT: `aubmindlab/bert-base-arabertv02`, mean over non-padding tokens of the last hidden state, first 128 tokens of each article, cosine similarity.
4. Evaluation: precision@k = share of the k nearest articles with the same SANAD category as the query (query excluded).

## Results (seed 42, 1050 articles, CPU, embedding took 186.3 s)
| Method | P@1 | P@3 | P@5 |
|---|---|---|---|
| TF-IDF | 0.861 | 0.847 | 0.838 |
| AraBERT mean-pool | 0.918 | 0.895 | 0.885 |

Random chance is about 0.143. Full numbers and example outputs: `results.json`.

Example top-3 neighbours (AraBERT):
```
Query (Medical): تعرف على 10 معلومات خطيرة عن الغدة الدرقية

دبي - غادة شكري

رغم أن الإصابة بها باتت تتزايد بشكل كبير في الآونة الخيرة، ...
  - (Medical, cos 0.862) لهذا السبب النساء يتألمن أكثر من الرجال

دبي - قناة العربية

تختلف #النساء عن #الرجال في أمور عدة، ومنها #الشعورُ_بالألم...
  - (Medical, cos 0.848) دهون البطن تهدد صحة القلب


هل تعلم أن الدهون حول منطقة البطن هي الأسوأ بالنسبة للقلب؟ تطلق دهون البطن بعض المركبات تحاك...
  - (Medical, cos 0.847) 10 فوائد مذهلة ستجعلك تعشق البامية

دبي - غادة شكري

رغم أن معظم الناس يتناولون #البامية إلا أن كثيرين لا يعرفون الفوائد...

Query (Religion): فتاوى الصيام.. بقلم: العلامة بن عثيمين 


البكاء في صلاة التراويح
بعض الأئمة يبكي بكاء شديدا وينحب ايضا، وهناك من يؤاخذه...
  - (Religion, cos 0.833) فتاوى الصيام.. بقلم: العلامة بن عثيمين 


هل لقيام رمضان عدد معين من الركعات؟
٭ ليس لقيام رمضان عدد معين على سبيل الوجوب...
  - (Religion, cos 0.798) حكم التشفي بالموت والمرض والمصائب


لا شك أن الموت من أعظم ما يقع بالمؤمنين من الابتلاء له ولمن يتركهم بعده، وعند المصائ...
  - (Religion, cos 0.789) همسات رمضانية.. بقلم: د.وليد العلي إمام وخطيب المسجد الكبير 


إن علامات تعظيم المناهي الحرص على التباعد من مظانها وأسبا...
```

## Limitations
- Category match is only a weak proxy for "relevant". Same-category articles can still be poor recommendations, and different-category ones can be good.
- Single run, single seed, 1,050 articles. No confidence intervals, so the gap between the methods is indicative, not proven.
- Only the first 128 tokens are embedded, and the AraBERT-specific text preprocessing was not applied.
- Mean-pooled embeddings of a non-fine-tuned model; no tuning of either method.

## Run
```
pip install -r requirements.txt
python fetch_data.py   # optional, sample.csv is included
python recommend.py
```
