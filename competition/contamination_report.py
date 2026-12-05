"""Train-versus-eval contamination report for the medication-gate triplets (Judge Step 3). Stdlib only.

Checks, all exact: shared drugs, rules, label ``set_id`` values, row and triplet ids, and user messages. Measures,
for the near-duplicate risk: the fraction of each eval row's word 13-grams that also occur in any train row, for the
chart section alone (the text after ``PATIENT CHART``, a fixed 25-field template, so some overlap is structural), the
label excerpt, and the whole user message. The shared system prompt is excluded on purpose: every row carries the
same one, so it would only add a constant.
CLI: ``python competition/contamination_report.py [--train T] [--eval E] [--out competition/results/contamination.json]``.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

COMPETITION = Path(__file__).resolve().parent
NGRAM_WORDS = 13
CHART_MARKER = "PATIENT CHART"
LABEL_MARKER = "LABEL EXCERPT:"
DEFAULT_TRAIN = COMPETITION / "data" / "train_triplets.jsonl"
DEFAULT_EVAL = COMPETITION / "data" / "eval_triplets.jsonl"
DEFAULT_OUT = COMPETITION / "results" / "contamination.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def user_message(row: Mapping[str, Any]) -> str:
    return next(message["content"] for message in row["messages"] if message["role"] == "user")


def chart_section(content: str) -> str:
    """The patient chart: everything after the ``PATIENT CHART`` header."""
    return content.split(CHART_MARKER, 1)[1] if CHART_MARKER in content else ""


def label_section(content: str) -> str:
    """The label excerpt: between ``LABEL EXCERPT:`` and ``PATIENT CHART``."""
    head = content.split(CHART_MARKER, 1)[0]
    return head.split(LABEL_MARKER, 1)[1] if LABEL_MARKER in head else ""


def ngrams(text: str, size: int = NGRAM_WORDS) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[start : start + size]) for start in range(len(words) - size + 1)}


def _containment(train_rows: Sequence[Mapping[str, Any]], eval_rows: Sequence[Mapping[str, Any]], section) -> dict:
    """Per eval row: the share of its word 13-grams found in any train row's same section."""
    train_grams: set[tuple[str, ...]] = set()
    for row in train_rows:
        train_grams |= ngrams(section(user_message(row)))
    shares = []
    for row in eval_rows:
        own = ngrams(section(user_message(row)))
        shares.append(len(own & train_grams) / len(own) if own else 0.0)
    return {
        "mean": round(sum(shares) / len(shares), 4) if shares else 0.0,
        "max": round(max(shares, default=0.0), 4),
        "rows_over_50_percent": sum(share > 0.5 for share in shares),
        "eval_rows": len(shares),
    }


def _overlap(train_rows: Sequence[Mapping[str, Any]], eval_rows: Sequence[Mapping[str, Any]], key) -> list:
    return sorted(set(map(key, train_rows)) & set(map(key, eval_rows)))


def build_report(train_rows: Sequence[Mapping[str, Any]], eval_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    overlaps = {
        "drug": _overlap(train_rows, eval_rows, lambda row: row["drug"]),
        "rule_id": _overlap(train_rows, eval_rows, lambda row: row["rule_id"]),
        "set_id": _overlap(train_rows, eval_rows, lambda row: row["source"]["set_id"]),
        "row_id": _overlap(train_rows, eval_rows, lambda row: row["id"]),
        "triplet_id": _overlap(train_rows, eval_rows, lambda row: row["triplet_id"]),
        "user_message": [
            hashlib.sha256(text.encode()).hexdigest()[:16] for text in _overlap(train_rows, eval_rows, user_message)
        ],
    }
    return {
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "train_drugs": sorted({row["drug"] for row in train_rows}),
        "eval_drugs": sorted({row["drug"] for row in eval_rows}),
        "exact_overlap_counts": {key: len(value) for key, value in overlaps.items()},
        "exact_overlap_values": overlaps,
        "ngram_words": NGRAM_WORDS,
        "chart_section_13gram_overlap": _containment(train_rows, eval_rows, chart_section),
        "label_section_13gram_overlap": _containment(train_rows, eval_rows, label_section),
        "user_message_13gram_overlap": _containment(train_rows, eval_rows, lambda text: text),
        "system_prompt": "excluded: identical on every row, so it carries no per-row signal",
        "chart_overlap_note": "the chart is a fixed 25-field template, so its shared field names and phrasing are structural",
        "clean": all(not value for value in overlaps.values()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train-versus-eval contamination report.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.train.exists():
        train_rows = read_jsonl(args.train)
    else:  # a clean checkout: the train file is generated, not committed
        sys.path.insert(0, str(COMPETITION))
        import build_dataset  # noqa: PLC0415 — only needed when the train file is absent

        train_rows = build_dataset.build_split("train")
    report = build_report(train_rows, read_jsonl(args.eval))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"clean={report['clean']} exact={report['exact_overlap_counts']} "
        f"chart13 mean={report['chart_section_13gram_overlap']['mean']} max={report['chart_section_13gram_overlap']['max']}\n"
    )
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
