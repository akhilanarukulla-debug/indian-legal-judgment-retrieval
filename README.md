# Citation Graph-Enhanced Semantic Retrieval and Explainable Exploration of Indian Court Judgments

An independently maintained prototype for processing Indian court judgments. OpenNyAI is used as an installed Python dependency; no OpenNyAI source, model weights, or judgment dataset is copied into this repository.

## Current prototype

- `POST /api/judgments/analyze` accepts JSON judgment text or a text-based PDF upload.
- Runs OpenNyAI NER and returns sentence-level annotations and recognized entities.
- Current prototype enables NER only; rhetorical-role prediction and summarization are not loaded and `summary` is `null`.
- Responds with original text, sentence annotations, flattened entities, summary, model name, and limitations.
- `GET /health` checks that the API process is available.
- `scripts/demo.py` runs a readable pipeline demo on synthetic text or a small local InLegalNER test sample.
- InLegalNER split status/examples and resumable NER evaluation are available through API routes; see `docs/inlegalner.md`.

The service loads OpenNyAI lazily. API validation and PDF extraction do not require a model to initialize. If the package or pretrained models cannot initialize, analysis returns HTTP 503 with the observed initialization error. Scanned PDFs are not supported because OCR is not included.

### Verification status in this workspace

The local InLegalNER Parquet files and manifest report 10,995 train, 1,074 dev, and 4,501 test records. Dataset status and browsing are wired into `/api/dataset/*`. A three-record InLegalNER test-split inference smoke test completed successfully; this confirms data-to-model integration, not model accuracy. No full-split evaluation has been run. The service adds a spaCy sentencizer after NER to meet OpenNyAI's sentence-level postprocessing requirement and configures NER to process judgment segments as whole docs, avoiding OpenNyAI 0.0.15's empty sentence-list combination failure. This changes its `ner_do_sentence_level` option from the package default; treat later scores as measured for this project configuration. The installed `en_legal_ner_sm` model warns that it was trained with spaCy 3.2.2 while the runtime uses spaCy 3.8.18.

## Setup

OpenNyAI's current repository metadata declares Python `>=3.13`; use Python 3.13. The repository's older ReadTheDocs page still mentions Python 3.8 and spaCy 3.2.4, so treat that installation guidance as stale relative to current package metadata. The current package declares MIT licensing. The linked NER and rhetorical-role repositories declare Apache-2.0; the extractive-summarizer repository declares MIT. Review licenses for the model artifacts and datasets actually used before redistribution or research dataset use.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first OpenNyAI analysis may download large pretrained model artifacts. Keep those artifacts outside version control. CPU inference is configured by default. The current installed PyTorch build is CPU-only and CuPy is absent, so this setup does not use the RTX GPU.

## Run

```powershell
uvicorn backend.main:app --reload
```

Text request:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/judgments/analyze `
  -ContentType 'application/json' `
  -Body (@{ title = 'Synthetic sample'; text = (Get-Content data/sample/synthetic_judgment.txt -Raw) } | ConvertTo-Json)
```

PDF request:

```powershell
curl.exe -F "file=@judgment.pdf" http://127.0.0.1:8000/api/judgments/analyze
```

Demo and tests:

```powershell
python scripts/demo.py
python scripts/demo.py --dataset-smoke --records 3
python scripts/demo.py --html-report reports/opennyai_ner_demo.html
python -m pytest
```

The first command shows entity labels and matches from the synthetic example. The second loads a few records from the local InLegalNER test split and runs the same OpenNyAI NER service on them. The HTML report combines a highlighted synthetic judgment with a small gold-versus-prediction table; open it with `Start-Process reports/opennyai_ner_demo.html`. InLegalNER is an annotated NER dataset; these routes do not yet provide semantic search over a full judgment collection or citation graph exploration.

## OpenNyAI integration

The adapter follows the documented `from opennyai import Pipeline`, `from opennyai.utils import Data` pattern and passes a `Data(texts)` batch to `Pipeline(components=['NER'], ...)`. The configured lightweight NER option is `en_legal_ner_sm`; OpenNyAI documents `en_legal_ner_trf` as more accurate but slower. OpenNyAI 0.0.15's NER spaCy model has no sentence-boundary component although postprocessing accesses `doc.sents`; the adapter installs an in-memory sentencizer after NER. It also sets `ner_do_sentence_level=False` because the package's sentence-splitting path fails when a judgment segment contains no sentences. Predictions remain research aids and should be checked against source judgments. The rhetorical-role and summary components are not active in this prototype.

Official references:

- [OpenNyAI repository and usage](https://github.com/OpenNyAI/Opennyai)
- [OpenNyAI installation and Pipeline/Data documentation](https://opennyai.readthedocs.io/en/latest/getting_started/Installation.html)
- [OpenNyAI legal NER entity categories](https://opennyai.readthedocs.io/en/latest/ner/legal_named_entities.html)
- [OpenNyAI NER model repository and license](https://github.com/Legal-NLP-EkStep/legal_NER)
- [OpenNyAI rhetorical role model repository](https://github.com/Legal-NLP-EkStep/rhetorical-role-baseline)
- [OpenNyAI extractive summarizer repository](https://github.com/Legal-NLP-EkStep/judgment_extractive_summarizer)

## Project layout

```text
backend/                 FastAPI app, schemas, routers, and service adapters
data/sample/             Non-confidential synthetic judgment
data/raw/                Local gated datasets; Git-ignored
data/processed/          Local evaluation outputs; InLegalNER Git-ignored
docs/                    Research and design notes
scripts/                 Demo, dataset download, and NER evaluation CLIs
tests/                   API, extraction, adapter, and dataset metric tests
requirements.txt         Python dependencies
```

## InLegalNER dataset and NER evaluation

The optional InLegalNER integration keeps this gated, annotated NER corpus separate from any future full-judgment retrieval corpus. The dataset is not bundled in Git. Its Hugging Face dataset card lists the `train`, `dev`, and `test` splits (10,995 / 1,074 / 4,501 records) and MIT metadata; those counts are reference metadata and are verified against the Parquet files after download. The card reports 5,441,938 compressed download bytes and 11,864,845 dataset bytes. These are published card sizes, not a measurement of a local download. Access requires accepting the Hugging Face dataset conditions, including sharing Hugging Face account information with the dataset owner. See [the dataset card and access conditions](https://huggingface.co/datasets/opennyaiorg/InLegalNER).

Create a read-scoped Hugging Face access token after accepting dataset access. Then create a local `.env` file from the placeholder template and edit it locally:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `HF_TOKEN` in `.env`. Do not paste the token into chat or commit `.env`; `.env` and dataset storage paths are ignored by Git. Install the added dataset tooling, then download the three Parquet splits:

```powershell
python -m pip install -r requirements.txt
python scripts/download_inlegalner.py
```

The downloader checks the Hub's split metadata, uses its Parquet API, downloads into `data/raw/inlegalner/{train,dev,test}/`, resumes partial `.part` files when the server supports byte ranges, and writes a local ignored `manifest.json` with downloaded byte sizes, SHA-256 hashes, and record counts read from Parquet metadata. Re-running it skips existing files that match the published size. To download selected splits only, for example:

```powershell
python scripts/download_inlegalner.py --splits test
```

The dataset's original annotation objects remain intact in Parquet. The loader reads `data.text` and parses the nested `annotations[].result[].value` spans, with support for flat annotation fixtures and optional metadata. It does not turn dataset records into complete judgments, use gold annotations as predictions, or create citation links.

Run the strict span-and-label evaluation on the held-out test split by default:

```powershell
python scripts/evaluate_inlegalner.py --split test --batch-size 4
```

The evaluation calls `analyze_batch` on the existing shared `OpenNyAIService`; it does not instantiate another OpenNyAI pipeline. It currently uses that service's configured full CPU pipeline (NER, rhetorical roles, and summarizer), then compares only predicted NER entities to gold entities. Strict true positives require matching start, end, and label. Reports include micro precision/recall/F1, per-label scores, false-positive predictions, missed entities, and same-span label mismatches. The report stores at most 100 example records per error category while aggregate counts include the full split.

Prediction checkpoints and reports are stored under ignored `data/processed/inlegalner/evaluations/`. Cache keys include the split's downloaded file hashes and OpenNyAI/model configuration. Interrupted runs reuse saved predictions; completed matching runs return the cached report unless `--force` is provided. Batch size is configurable from 1 to 32; the default is 4 for the current CPU configuration. The existing model adapter sets `use_gpu=False`, so the RTX GPU is not used or presumed compatible.

After download, the application exposes:

- `GET /api/dataset/status` — local availability, verified record/file counts, and byte totals.
- `GET /api/dataset/splits` — local split status.
- `GET /api/dataset/examples?split=test&offset=0&limit=10` — paginated original records and annotations.
- `POST /api/dataset/evaluate-ner` — queue a background evaluation. JSON body example: `{"split":"test","batch_size":4,"force":false}`.
- `GET /api/dataset/evaluation?split=test` — evaluation status, progress, or completed metrics.

The API does not download the gated dataset automatically. Download and evaluation can also be run from the CLI, which is the recommended workflow for long jobs. Unit tests use small fixtures and mocked model output; they do not download the dataset or run real inference. See [docs/inlegalner.md](docs/inlegalner.md) for details and the current verification boundary.

## Limitations and next milestone

This prototype does not OCR scans, validate legal conclusions, verify citations, build citation graphs, or implement semantic search. InLegalNER supports a separate NER evaluation workflow; it is not the retrieval corpus and the evaluation does not fine-tune a model. It must not invent graph edges: future citation links should retain the source text span and a verification status tied to an authoritative judgment record. Next milestone: complete InLegalNER evaluation after access approval, then persist normalized full judgments and verified citations before building a semantic retrieval baseline using Sentence Transformers and FAISS. Similarity explanations should cite shared extracted entities/issues and expose their source spans.

The included sample is synthetic and expressly not a real case. Do not add confidential documents, large corpora, credentials, or model files to this repository.
