"""Run a readable OpenNyAI NER demo on the synthetic judgment or InLegalNER."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.inlegalner_dataset import iter_raw_rows, parse_record
from backend.services.opennyai_service import OpenNyAIService


def _label_counts(entities: list[dict[str, Any]]) -> str:
    counts = Counter(label for entity in entities for label in entity.get("labels", []))
    return ", ".join(f"{label}={count}" for label, count in sorted(counts.items())) or "none detected"


def demo_synthetic(service: OpenNyAIService) -> None:
    sample = PROJECT_ROOT / "data" / "sample" / "synthetic_judgment.txt"
    text = sample.read_text(encoding="utf-8")
    result = service.analyze(text)
    print("OpenNyAI legal NER demo - synthetic text (not a real judgment)")
    print(f"Characters: {len(text):,} | sentence annotations: {len(result['annotations'])}")
    print(f"Entities: {_label_counts(result['entities'])}")
    for entity in result["entities"]:
        print(f"  {', '.join(entity.get('labels', []))}: {entity.get('text', '')}")
    print(f"Summary: {'not enabled' if result['summary'] is None else 'available'}")


def demo_dataset(service: OpenNyAIService, count: int) -> None:
    records = []
    for index, row in enumerate(iter_raw_rows("test", batch_size=count)):
        records.append(parse_record(row, fallback_id=f"test:{index}"))
        if len(records) == count:
            break
    if not records:
        raise RuntimeError("The local InLegalNER test split contains no records.")

    results = service.analyze_batch([record["text"] for record in records])
    print(f"OpenNyAI NER smoke test - InLegalNER test split ({len(results)} records)")
    print("This is a pipeline check, not a representative model evaluation.")
    for index, (record, result) in enumerate(zip(records, results, strict=True), start=1):
        print(
            f"  Record {index}: {len(record['text']):,} chars; "
            f"gold spans={len(record['entities'])}; predicted entities={len(result['entities'])}; "
            f"labels: {_label_counts(result['entities'])}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-smoke",
        action="store_true",
        help="run a small smoke test on locally downloaded InLegalNER test records",
    )
    parser.add_argument("--records", type=int, default=3, help="records for --dataset-smoke (1-16; default: 3)")
    args = parser.parse_args()
    if not 1 <= args.records <= 16:
        parser.error("--records must be between 1 and 16")

    service = OpenNyAIService()
    if args.dataset_smoke:
        demo_dataset(service, args.records)
    else:
        demo_synthetic(service)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
