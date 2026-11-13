"""Run a readable OpenNyAI NER demo on the synthetic judgment or InLegalNER."""
from __future__ import annotations

import argparse
import html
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


def _entity_key(entity: dict[str, Any], label: str) -> tuple[int, int, str]:
    return int(entity["start"]), int(entity["end"]), label


def _load_dataset_smoke(service: OpenNyAIService, count: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = []
    for index, row in enumerate(iter_raw_rows("test", batch_size=count)):
        records.append(parse_record(row, fallback_id=f"test:{index}"))
        if len(records) == count:
            break
    if not records:
        raise RuntimeError("The local InLegalNER test split contains no records.")
    return records, service.analyze_batch([record["text"] for record in records])


def _compare_entities(record: dict[str, Any], result: dict[str, Any]) -> tuple[dict, dict, set, set, set]:
    gold = {_entity_key(entity, entity["label"]): entity for entity in record["entities"]}
    predicted = {
        _entity_key(entity, label): entity
        for entity in result["entities"]
        for label in (entity.get("labels", []) if isinstance(entity.get("labels", []), list)
                      else [entity.get("labels")])
        if label
    }
    matches = gold.keys() & predicted.keys()
    extras = predicted.keys() - gold.keys()
    missed = gold.keys() - predicted.keys()
    return gold, predicted, matches, extras, missed


def _highlight_entities(text: str, entities: list[dict[str, Any]]) -> str:
    """Highlight entity surface strings, without implying offsets were aligned."""
    spans = []
    for entity in sorted(entities, key=lambda item: len(item.get("text", "")), reverse=True):
        surface = entity.get("text", "")
        start = text.find(surface)
        end = start + len(surface)
        if not surface or start < 0 or any(start < span_end and end > span_start for span_start, span_end, _ in spans):
            continue
        spans.append((start, end, entity))
    spans.sort(key=lambda item: item[0])
    pieces, cursor = [], 0
    for start, end, entity in spans:
        labels = ", ".join(entity.get("labels", []))
        pieces.append(html.escape(text[cursor:start]))
        pieces.append(
            f'<mark title="{html.escape(labels, quote=True)}">{html.escape(text[start:end])}'
            f'<sup>{html.escape(labels)}</sup></mark>'
        )
        cursor = end
    pieces.append(html.escape(text[cursor:]))
    return "".join(pieces)


def write_html_report(output_path: Path, service: OpenNyAIService, records_count: int) -> None:
    sample_path = PROJECT_ROOT / "data" / "sample" / "synthetic_judgment.txt"
    text = sample_path.read_text(encoding="utf-8")
    result = service.analyze(text)
    records, results = _load_dataset_smoke(service, records_count)

    rows, totals = [], Counter()
    for index, (record, prediction) in enumerate(zip(records, results, strict=True), start=1):
        gold, predicted, matches, extras, missed = _compare_entities(record, prediction)
        totals.update({"matches": len(matches), "extras": len(extras), "missed": len(missed)})
        rows.append(
            "<tr>"
            f"<td>{index}</td><td>{len(record['text']):,}</td><td>{len(gold)}</td>"
            f"<td>{len(predicted)}</td><td>{len(matches)}</td><td>{len(extras)}</td><td>{len(missed)}</td>"
            f"<td>{html.escape(_label_counts(prediction['entities']))}</td></tr>"
        )
    precision = totals["matches"] / (totals["matches"] + totals["extras"]) if totals["matches"] + totals["extras"] else 0.0
    recall = totals["matches"] / (totals["matches"] + totals["missed"]) if totals["matches"] + totals["missed"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    entity_cards = "".join(
        f'<div class="entity"><span class="tag">{html.escape(", ".join(e.get("labels", [])))}</span>'
        f'<strong>{html.escape(e.get("text", ""))}</strong>'
        f'<small>characters {e.get("start")}:{e.get("end")}</small></div>'
        for e in result["entities"]
    ) or '<p class="muted">No entities detected.</p>'
    annotation_rows = "".join(
        f'<li><span>{a.get("start")}:{a.get("end")}</span> '
        f'{html.escape(" ".join(a.get("text", "").split()))}</li>'
        for a in result["annotations"][:5]
    )
    if len(result["annotations"]) > 5:
        annotation_rows += f'<li class="muted">... {len(result["annotations"]) - 5} more spans</li>'

    report = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenNyAI Legal NER Prototype</title>
<style>
:root{{--ink:#17253b;--muted:#607086;--paper:#f4f7fb;--line:#dce4ee;--blue:#1c4f91;--gold:#ffe59a;--green:#176b52}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 Segoe UI,Arial,sans-serif}}
main{{max-width:1080px;margin:36px auto;padding:0 22px}}header{{background:#132b4a;color:white;padding:32px;border-radius:18px}}
h1{{margin:0 0 8px;font-size:30px}}header p{{margin:0;color:#dce8f7}}.badge{{display:inline-block;margin-top:18px;padding:5px 11px;border-radius:20px;background:#dff3ea;color:var(--green);font-weight:700;font-size:13px}}
section,.card{{background:white;border:1px solid var(--line);border-radius:14px;padding:22px;margin-top:18px}}h2{{margin:0 0 12px;font-size:21px}}h3{{margin:18px 0 8px;font-size:16px}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}.stat{{padding:14px;background:#f4f7fb;border-radius:10px}}.stat strong{{display:block;font-size:21px}}.muted,small{{color:var(--muted)}}.flow{{display:flex;gap:10px;flex-wrap:wrap}}.flow span{{padding:9px 13px;background:#edf3fa;border-radius:9px;font-weight:600}}
.text{{white-space:pre-wrap;background:#fbfcfe;border:1px solid var(--line);padding:18px;border-radius:10px;max-height:360px;overflow:auto}}mark{{background:var(--gold);border-radius:4px;padding:2px}}mark sup{{font-size:10px;color:#4d3b00;margin-left:5px}}.entities{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:9px}}.entity{{border:1px solid var(--line);border-radius:9px;padding:11px;display:grid;gap:5px}}.tag{{color:var(--blue);font-size:12px;font-weight:700;text-transform:uppercase}}.entity small{{font-size:12px}}ul{{padding-left:20px}}li{{margin:6px 0}}li span{{font:12px Consolas,monospace;color:var(--muted)}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:10px 8px;border-bottom:1px solid var(--line);text-align:left}}th{{color:var(--muted);font-size:12px;text-transform:uppercase}}.note{{border-left:4px solid #d69b20;padding:12px 15px;background:#fff8e6;border-radius:4px;color:#54461e}}footer{{padding:24px 4px;color:var(--muted);font-size:13px}}@media(max-width:700px){{.grid{{grid-template-columns:1fr}}section{{overflow-x:auto}}}}
</style></head><body><main>
<header><h1>Indian Judgment Legal NLP</h1><p>OpenNyAI named-entity recognition prototype</p><span class="badge">LIVE INFERENCE COMPLETED</span></header>
<section><h2>What the prototype does</h2><p>Processes English judgment text and identifies legal entity mentions. It returns sentence spans, entity labels, and character offsets.</p>
<div class="flow"><span>1. Judgment text</span><span>2. OpenNyAI preprocessing</span><span>3. Legal NER model</span><span>4. Structured annotations</span></div></section>
<section><h2>Example analysis</h2><p class="muted">Synthetic example only; it is not a real case. Highlighting marks the entity text found by the model.</p>
<div class="grid"><div class="stat"><strong>{len(text):,}</strong>input characters</div><div class="stat"><strong>{len(result['annotations'])}</strong>annotation spans</div><div class="stat"><strong>{len(result['entities'])}</strong>entities found</div></div>
<h3>Judgment text with detected entities</h3><div class="text">{_highlight_entities(text, result['entities'])}</div>
<h3>Extracted entities</h3><div class="entities">{entity_cards}</div>
<h3>Output annotation spans</h3><ul>{annotation_rows}</ul><p><strong>Summary:</strong> not enabled in this NER-only prototype.</p></section>
<section><h2>Connection to InLegalNER</h2><p>These rows were read from the local InLegalNER test split and passed through the same NER service. Gold spans are dataset annotations; predictions are OpenNyAI outputs.</p>
<table><thead><tr><th>Record</th><th>Chars</th><th>Gold</th><th>Predicted</th><th>Exact matches</th><th>Extra</th><th>Missed</th><th>Predicted labels</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<div class="grid"><div class="stat"><strong>{totals['matches']}</strong>exact span + label matches</div><div class="stat"><strong>{totals['extras']}</strong>model-only predictions</div><div class="stat"><strong>{totals['missed']}</strong>gold annotations missed</div></div>
<p><strong>Three-record micro P/R/F1:</strong> {precision:.3f} / {recall:.3f} / {f1:.3f} <span class="muted">(smoke sample only)</span></p>
<div class="note"><strong>Interpretation:</strong> this small sample demonstrates dataset loading and inference, not representative accuracy. OpenNyAI preprocessing can shift text offsets; offset alignment must be validated before reporting these exact-match figures as model performance.</div></section>
<section><h2>Current scope and limitations</h2><ul><li>NER only; rhetorical-role classification and summarization are disabled.</li><li>No semantic judgment search, citation graph, or knowledge graph is implemented yet.</li><li>Runs on CPU. The installed spaCy model reports it was trained with spaCy 3.2.2; this environment uses spaCy 3.8.18.</li></ul></section>
<footer>Generated locally by scripts/demo.py. No full-split evaluation was run.</footer></main></body></html>'''
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")


def _show_entity_examples(title: str, entities: list[dict[str, Any]], limit: int = 3) -> None:
    print(f"    {title}:")
    if not entities:
        print("      none")
        return
    for entity in entities[:limit]:
        labels = entity.get("labels", entity.get("label", []))
        labels = [labels] if isinstance(labels, str) else list(labels or [])
        label_text = "/".join(str(label) for label in labels)
        print(
            f"      [{label_text}] {entity.get('text', '')!r} "
            f"at characters {entity.get('start')}:{entity.get('end')}"
        )
    if len(entities) > limit:
        print(f"      ... and {len(entities) - limit} more")


def demo_synthetic(service: OpenNyAIService) -> None:
    sample = PROJECT_ROOT / "data" / "sample" / "synthetic_judgment.txt"
    text = sample.read_text(encoding="utf-8")
    result = service.analyze(text)
    print("OpenNyAI legal NER demo - synthetic text (not a real judgment)")
    print(f"Characters: {len(text):,} | sentence annotations: {len(result['annotations'])}")
    print(f"Entities: {_label_counts(result['entities'])}")
    _show_entity_examples("Detected entity spans", result["entities"], limit=8)
    print("  First annotation spans:")
    for annotation in result["annotations"][:4]:
        preview = " ".join(annotation.get("text", "").split())
        if len(preview) > 150:
            preview = preview[:147] + "..."
        print(f"    {annotation.get('start')}:{annotation.get('end')} {preview!r}")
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
    totals = Counter()
    for index, (record, result) in enumerate(zip(records, results, strict=True), start=1):
        gold_keys = {
            _entity_key(entity, entity["label"]): entity for entity in record["entities"]
        }
        predicted_entities = [
            {**entity, "labels": [label]}
            for entity in result["entities"]
            for label in (entity.get("labels", []) if isinstance(entity.get("labels", []), list)
                          else [entity.get("labels")])
            if label
        ]
        predicted_keys = {
            _entity_key(entity, label): entity
            for entity in predicted_entities
            for label in entity["labels"]
        }
        matches = gold_keys.keys() & predicted_keys.keys()
        extra_keys = predicted_keys.keys() - gold_keys.keys()
        missed_keys = gold_keys.keys() - predicted_keys.keys()
        totals.update({"exact_matches": len(matches), "model_only": len(extra_keys), "missed_gold": len(missed_keys)})
        excerpt = " ".join(record["text"].split())
        if len(excerpt) > 170:
            excerpt = excerpt[:167] + "..."
        print(
            f"  Record {index}: {len(record['text']):,} chars; "
            f"gold spans={len(gold_keys)}; predicted entities={len(predicted_keys)}; "
            f"exact span+label matches={len(matches)}"
        )
        print(f"    Text: {excerpt!r}")
        print(f"    Predicted labels: {_label_counts(result['entities'])}")
        _show_entity_examples("Model-only predictions", [predicted_keys[key] for key in sorted(extra_keys)], limit=2)
        _show_entity_examples("Missed gold annotations", [gold_keys[key] for key in sorted(missed_keys)], limit=2)

    precision = totals["exact_matches"] / (totals["exact_matches"] + totals["model_only"]) if totals["exact_matches"] + totals["model_only"] else 0.0
    recall = totals["exact_matches"] / (totals["exact_matches"] + totals["missed_gold"]) if totals["exact_matches"] + totals["missed_gold"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(
        "  Three-record exact-match smoke totals: "
        f"matches={totals['exact_matches']}, model-only={totals['model_only']}, "
        f"missed={totals['missed_gold']}; micro P/R/F1={precision:.3f}/{recall:.3f}/{f1:.3f}"
    )
    print("  Do not report these three-record figures as representative accuracy.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-smoke",
        action="store_true",
        help="run a small smoke test on locally downloaded InLegalNER test records",
    )
    parser.add_argument("--records", type=int, default=3, help="records for --dataset-smoke (1-16; default: 3)")
    parser.add_argument(
        "--html-report",
        type=Path,
        help="generate a browser-ready report using the synthetic sample and local InLegalNER records",
    )
    args = parser.parse_args()
    if not 1 <= args.records <= 16:
        parser.error("--records must be between 1 and 16")

    service = OpenNyAIService()
    if args.html_report:
        write_html_report(args.html_report, service, args.records)
        print(f"HTML report written to {args.html_report.resolve()}")
    elif args.dataset_smoke:
        demo_dataset(service, args.records)
    else:
        demo_synthetic(service)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
