"""Normalize raw judgment rows into one stable record shape.

The InJudgements dataset card does not list its exact column names, so this module
looks for the usual candidates and records which raw column each field came from.
Run scripts/inspect_injudgements.py after downloading to confirm the real columns,
then adjust the candidate lists below if needed.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

TEXT_FIELDS = ("text", "Text", "judgment_text", "judgement_text", "judgment", "judgement",
               "full_text", "content", "document")
URL_FIELDS = ("Doc_url", "doc_url", "url", "URL", "Url", "IndianKanoon_URL", "indiankanoon_url", "IK_URL", "link", "source_url")
TITLE_FIELDS = ("Titles", "title", "Title", "case_name", "Case_Name", "name", "Name")
COURT_FIELDS = ("Court_Name_Normalized", "court_name_normalized", "Court_Name", "court_name", "court", "Court")
CASE_TYPE_FIELDS = ("Case_Type", "case_type", "category", "Category")
DATE_FIELDS = ("date", "Date", "judgment_date", "Judgment_Date", "year", "Year")
ID_FIELDS = ("id", "ID", "doc_id", "case_id")

_MONTHS = {m: i for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july",
                                        "august", "september", "october", "november", "december"), 1)}
_TITLE_DATE = re.compile(r"\bon (\d{1,2}) ([A-Za-z]+),? (\d{4})\s*$")
# Extra InJudgements columns kept as-is under these names.
EXTRA_FIELDS = {"Court_Type": "court_type", "Court_Name": "court_name_raw", "Cites": "cites",
                "Cited_by": "cited_by", "Doc_size": "doc_size"}
_IK_DOC = re.compile(r"indiankanoon\.org/doc(?:fragment)?/(\d+)", re.IGNORECASE)
_SPACES = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")


class JudgmentSchemaError(ValueError):
    """A row has no usable judgment text."""


def _first(row: dict[str, Any], names: tuple[str, ...]) -> tuple[str | None, Any]:
    for name in names:
        value = row.get(name)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return name, value
    return None, None


def date_from_title(title: str | None) -> str | None:
    """IndianKanoon titles end with 'on 24 June, 2014'. Return that as 2014-06-24."""
    if not title:
        return None
    match = _TITLE_DATE.search(title.strip())
    if not match or match.group(2).lower() not in _MONTHS:
        return None
    day, month, year = int(match.group(1)), _MONTHS[match.group(2).lower()], int(match.group(3))
    return f"{year:04d}-{month:02d}-{day:02d}" if 1 <= day <= 31 else None


def clean_text(text: str) -> str:
    """Normalize whitespace only. Wording, case and punctuation are kept as published."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def case_id_for(url: str | None, raw_id: Any, text: str) -> str:
    """Stable ID: IndianKanoon doc number when present, else the dataset ID, else a text hash."""
    if url:
        match = _IK_DOC.search(str(url))
        if match:
            return f"ik:{match.group(1)}"
    if raw_id not in (None, ""):
        return f"injud:{raw_id}"
    return "sha1:" + hashlib.sha1(text[:5000].encode("utf-8")).hexdigest()[:16]


def normalize_row(row: dict[str, Any], *, source: str = "", row_index: int | None = None) -> dict[str, Any]:
    """Return a record ready for MongoDB. Raises JudgmentSchemaError when no text is found."""
    text_field, text = _first(row, TEXT_FIELDS)
    if not isinstance(text, str):
        # Fall back to the longest string column, which is almost always the judgment body.
        strings = [(k, v) for k, v in row.items() if isinstance(v, str)]
        if strings:
            text_field, text = max(strings, key=lambda kv: len(kv[1]))
    if not isinstance(text, str) or len(text.strip()) < 200:
        raise JudgmentSchemaError(f"Row {row_index} has no judgment text of at least 200 characters.")
    text = clean_text(text)

    url_field, url = _first(row, URL_FIELDS)
    _, raw_id = _first(row, ID_FIELDS)
    title_field, title = _first(row, TITLE_FIELDS)
    court_field, court = _first(row, COURT_FIELDS)
    type_field, case_type = _first(row, CASE_TYPE_FIELDS)
    date_field, date = _first(row, DATE_FIELDS)
    case_id = case_id_for(url if isinstance(url, str) else None, raw_id, text)
    if date is None:
        parsed = date_from_title(title if isinstance(title, str) else None)
        if parsed:
            date, date_field = parsed, "title"
    extras = {name: row[col] for col, name in EXTRA_FIELDS.items() if row.get(col) is not None}

    return {
        "_id": case_id,
        "case_id": case_id,
        "source_url": url if isinstance(url, str) else None,
        "title": str(title) if title is not None else None,
        "court": str(court) if court is not None else None,
        "case_type": str(case_type) if case_type is not None else None,
        "date": str(date) if date is not None else None,
        **extras,
        "text": text,
        "text_chars": len(text),
        "dataset": "opennyaiorg/InJudgements_dataset",
        "source_file": source or None,
        "row_index": row_index,
        "field_map": {
            "text": text_field, "url": url_field, "title": title_field,
            "court": court_field, "case_type": type_field, "date": date_field,
        },
    }
