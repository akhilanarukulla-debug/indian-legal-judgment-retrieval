# Semantic indexing pipeline (steps 1 to 3)

This builds the data side of the system: the judgments, the MongoDB store and the FAISS
index that semantic search will use. NER is not part of this pipeline, so it works even
while the OpenNyAI model download is blocked. Entities and citations can be added to the
same MongoDB documents later.

## One-time setup

1. Install the new requirements: `pip install -r requirements.txt`
   (adds pymongo, faiss-cpu and sentence-transformers).
2. Hugging Face access: log in, open
   https://huggingface.co/datasets/opennyaiorg/InJudgements_dataset, accept the conditions,
   and put a read token in `.env` as `HF_TOKEN` (the same token works for InLegalNER).
3. MongoDB: run one locally (MongoDB Community Server, or
   `docker run -d -p 27017:27017 mongo:7`) or use a free MongoDB Atlas cluster.
   Set `MONGODB_URI` and `MONGODB_DB` in `.env`.

## Run it

```powershell
python scripts/download_injudgements.py          # step 1: download (resumable)
python scripts/inspect_injudgements.py           # check the real column names
python scripts/load_judgments.py --dry-run       # check normalization, no MongoDB needed
python scripts/load_judgments.py                 # step 2: store in MongoDB
python scripts/build_index.py --limit 500        # step 3: small index first
python scripts/search_index.py "anticipatory bail in dowry harassment cases"
python scripts/build_index.py --all              # full index once the small one looks right
python -m pytest tests/test_indexing.py          # offline tests
```

## What each part does

| File | Job |
|---|---|
| `backend/services/injudgements_dataset.py` | Finds the dataset's splits, downloads the Parquet files (resumable), writes a manifest, reads rows |
| `backend/services/judgment_schema.py` | Turns a raw row into one record: case_id, court, case type, date, cleaned text |
| `backend/services/judgment_store.py` | Upserts records into MongoDB (`judgments` collection, `_id` = case_id) |
| `backend/services/chunking.py` | Splits judgments into overlapping word windows with character offsets |
| `backend/services/vector_index.py` | Embeds chunks, builds and saves the FAISS index, searches it |

## Design choices

- **case_id**: `ik:<number>` from the IndianKanoon URL when present. The same ID will be used
  for FAISS results, MongoDB records and graph nodes.
- **Schema check**: the dataset card does not list exact column names, so the loader looks
  for the usual names and stores which column it used in `field_map`. Run the inspect script
  once and add any missing column names to `judgment_schema.py`.
- **Chunking**: judgments are far longer than the model's input limit, so each judgment is
  split into 180-word chunks with a 30-word overlap. A judgment's score is its best chunk,
  and the matched passage's offsets are kept for the explanation step.
- **Model**: `sentence-transformers/all-MiniLM-L6-v2` as a fast baseline. Try a legal model
  (for example InLegalBERT with mean pooling) once the pipeline works, and compare results.
- **Index**: `IndexFlatIP` on normalized vectors (exact cosine search). That is fine for this
  dataset size; switch to an approximate index only if search gets slow.
- **Stable subsets**: `--limit` always takes the same judgments (sorted by case_id), so
  results can be compared across runs.
