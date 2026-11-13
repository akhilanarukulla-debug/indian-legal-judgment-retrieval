# InLegalNER integration

## Purpose and separation

`opennyaiorg/InLegalNER` is used here as a labeled legal named-entity recognition resource for evaluation of the current OpenNyAI model. Keep it separate from a future collection of complete judgments for retrieval. The downloader retains `train`, `dev`, and `test` separately and does not train or fine-tune the OpenNyAI model. Evaluation defaults to `test`; selecting another split must be explicit. No citation graph is generated from entity annotations.

The Hugging Face card lists 10,995 train, 1,074 dev, and 4,501 test records (16,570 total), with MIT license metadata, 5,441,938 compressed download bytes, and 11,864,845 dataset bytes. These are card values, not verified local ingestion results. The integration records actual file sizes and counts from Parquet metadata in the local ignored manifest. Access is gated: the user must accept the Hugging Face conditions and configure a read token. Review the linked card's current terms and license before redistribution.

## Local setup and download

```powershell
Copy-Item .env.example .env
notepad .env
```

Put `HF_TOKEN=...` in `.env`, then:

```powershell
python -m pip install -r requirements.txt
python scripts/download_inlegalner.py
```

For a subset of splits:

```powershell
python scripts/download_inlegalner.py --splits test
```

Files are placed in `data/raw/inlegalner/{train,dev,test}/`. A local `manifest.json` stores file names, byte sizes, SHA-256 digests, and verified Parquet row counts. The `.part` file is retained after interrupted transfers and used for a Range request on retry. The local manifest avoids re-downloading unchanged files and validates existing cached files by recorded size and SHA-256. `data/raw/` is Git-ignored. The token is never printed or committed; `.env` is Git-ignored and `.env.example` contains only a placeholder.

The downloader uses the authenticated Hugging Face Dataset Viewer split endpoint and Hub Parquet endpoint. It refuses missing/unknown splits and reports a useful gated-access error for HTTP 401/403. Download access requires that the logged-in token's account has accepted the dataset conditions.

## Schema handling

The loader reads Parquet in Arrow record batches rather than materializing the whole split in memory. It reads `data.text`; `annotations` are preserved as-is for API examples. The evaluation parser supports the card's nested Label Studio shape `annotations[].result[].value` (with `start`, `end`, `text`, and `labels`) and a flat annotation shape for fixtures. Optional metadata such as `meta.source` may be absent. Every parsed span is checked against the Python string length. Each label in a list becomes one `(start, end, label)` entity for scoring.

The current installed `en_legal_ner_sm` exposes these 14 labels: `CASE_NUMBER`, `COURT`, `DATE`, `GPE`, `JUDGE`, `LAWYER`, `ORG`, `OTHER_PERSON`, `PETITIONER`, `PRECEDENT`, `PROVISION`, `RESPONDENT`, `STATUTE`, and `WITNESS`. Model output labels are compared as returned; no silent label remapping is applied.

## Evaluation and caching

```powershell
python scripts/evaluate_inlegalner.py --split test --batch-size 4
python scripts/evaluate_inlegalner.py --split dev --batch-size 2
python scripts/evaluate_inlegalner.py --split test --batch-size 4 --force
```

`OpenNyAIService.analyze_batch()` reuses the same lazily loaded OpenNyAI pipeline used by the judgment API. The current service loads NER only (`en_legal_ner_sm`) on CPU. It adds sentence boundaries for OpenNyAI's output postprocessing and sets `ner_do_sentence_level=False` to avoid an empty-segment failure seen with OpenNyAI 0.0.15. Evaluation extracts NER entities from each result and compares them to the dataset's gold spans; it does not use gold annotations as predictions. It does not load a second NER pipeline. The API background task receives the app's shared service instance; inference is serialized and processed in configurable batches to avoid duplicate model weights. CLI evaluation creates one service instance for that CLI process.

Primary metrics use strict exact-span-and-label set matching. Per-label and aggregate micro precision, recall, and F1 are reported. False positives and false negatives follow strict matching. Same-span label mismatches are separately identified. Relaxed matching is not implemented. Error detail is capped at 100 records per category to keep report size bounded; metric counts cover the full split.

Checkpoint JSONL and result/status JSON files live under `data/processed/inlegalner/evaluations/`, which is Git-ignored. Cache identity uses dataset revision when available, otherwise split file SHA-256 values, plus split and model configuration. Completed reports are reused unless `--force` is set. If inference is interrupted, predictions already written are reused and only missing record IDs are inferred. Running CLI evaluation and API evaluation simultaneously is not supported.

## API

Start FastAPI as usual with `uvicorn backend.main:app --reload`.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/dataset/status` | Local dataset availability, split counts, byte totals, and gate/setup message. |
| `GET /api/dataset/splits` | Local counts and availability for each split. |
| `GET /api/dataset/examples?split=test&offset=0&limit=10` | Paginated records including original annotation objects. Limit is 1–100. |
| `POST /api/dataset/evaluate-ner` | Queues evaluation in a FastAPI background task. Example body: `{"split":"test","batch_size":4,"force":false}`. |
| `GET /api/dataset/evaluation?split=test` | Queued/running/failed state or the completed report. |

The API reports `409` when a split is not local or an evaluation is already active. Evaluation errors and progress are persisted locally. Download remains a CLI workflow so a long transfer does not run in an API worker.

## Verification boundary

Unit tests use tiny local fixtures and mocked predictions. They verify parsing, split layout, strict metrics, cache reuse/resume, and API response behavior without network access or model inference. A real dataset download and full-split evaluation require approved Hugging Face access and are deliberately not part of unit tests. The OpenNyAI adapter is configured for CPU and the installed small spaCy model reports a training/runtime version warning; treat all scores as a measured baseline, not proof of legal correctness. Record the actual download manifest, runtime/model versions, and evaluation report before reporting results.
