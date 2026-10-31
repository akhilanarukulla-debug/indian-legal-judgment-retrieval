# Citation Graph-Enhanced Semantic Retrieval and Explainable Exploration of Indian Court Judgments

An independently maintained prototype for processing Indian court judgments. OpenNyAI is used as an installed Python dependency; no OpenNyAI source, model weights, or judgment dataset is copied into this repository.

## Current prototype

- `POST /api/judgments/analyze` accepts JSON judgment text or a text-based PDF upload.
- Runs OpenNyAI NER, sentence rhetorical-role prediction, and extractive summarization.
- Responds with original text, sentence annotations, flattened entities, summary, model name, and limitations.
- `GET /health` checks that the API process is available.
- `scripts/demo.py` runs the pipeline on a clearly labeled synthetic sample.

The service loads OpenNyAI lazily. API validation and PDF extraction do not require a model to initialize. If the package or pretrained models cannot initialize, analysis returns HTTP 503 with the observed initialization error. Scanned PDFs are not supported because OCR is not included.

### Verification status in this workspace

The API and service tests pass (`7 passed`) using mocked OpenNyAI outputs. OpenNyAI inference is **not verified in this workspace**: pip resolved and downloaded the dependency wheels, but stalled in the installation phase and was interrupted; `opennyai` is therefore absent from the local virtual environment. After installing `requirements.txt` successfully, run the demo and make a sample API request to trigger model downloads and verify inference on your machine.

## Setup

OpenNyAI's current repository metadata declares Python `>=3.13`; use Python 3.13. The repository's older ReadTheDocs page still mentions Python 3.8 and spaCy 3.2.4, so treat that installation guidance as stale relative to current package metadata. The current package declares MIT licensing. The linked NER and rhetorical-role repositories declare Apache-2.0; the extractive-summarizer repository declares MIT. Review licenses for the model artifacts and datasets actually used before redistribution or research dataset use.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first OpenNyAI analysis may download large pretrained model artifacts. Keep those artifacts outside version control. CPU inference is configured by default; GPU/CUDA is optional and requires a compatible CuPy/CUDA setup.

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
python -m pytest
```

## OpenNyAI integration

The adapter follows the documented `from opennyai import Pipeline`, `from opennyai.utils import Data` pattern and passes a one-item `Data([text])` batch to `Pipeline(components=['NER', 'Rhetorical_Role', 'Summarizer'], ...)`. The configured lightweight NER option is `en_legal_ner_sm`; OpenNyAI documents `en_legal_ner_trf` as more accurate but slower. Its output includes sentence-level `annotations` with entity and rhetorical labels and a `summary` field. These predictions are research aids and should be checked against source judgments.

Official references:

- [OpenNyAI repository and usage](https://github.com/OpenNyAI/Opennyai)
- [OpenNyAI installation and Pipeline/Data documentation](https://opennyai.readthedocs.io/en/latest/getting_started/Installation.html)
- [OpenNyAI legal NER entity categories](https://opennyai.readthedocs.io/en/latest/ner/legal_named_entities.html)
- [OpenNyAI NER model repository and license](https://github.com/Legal-NLP-EkStep/legal_NER)
- [OpenNyAI rhetorical role model repository](https://github.com/Legal-NLP-EkStep/rhetorical-role-baseline)
- [OpenNyAI extractive summarizer repository](https://github.com/Legal-NLP-EkStep/judgment_extractive_summarizer)

## Project layout

```text
backend/                 FastAPI app, schemas, and service adapters
data/sample/             Non-confidential synthetic judgment
docs/                    Research and design notes
scripts/                 Local demo workflow
tests/                   API, extraction, and adapter tests
requirements.txt         Python dependencies
```

## Limitations and next milestone

This prototype does not OCR scans, validate legal conclusions, verify citations, build citation graphs, or implement semantic search. It must not invent graph edges: future citation links should retain the source text span and a verification status tied to an authoritative judgment record. Next milestone: persist normalized judgments and verified citations, then build an evaluation set and semantic retrieval baseline using Sentence Transformers and FAISS. Similarity explanations should cite shared extracted entities/issues and expose their source spans.

The included sample is synthetic and expressly not a real case. Do not add confidential documents, large corpora, credentials, or model files to this repository.

