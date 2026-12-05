"""Deterministic grading of the medication-gate task: verdict JSON, grounded evidence quotes, missing fields, and
Triplet-Exact-Match, plus an ``ast``-based check of a single-turn tool call (BFCL's AST method).

Stdlib only. Only an assistant message's visible ``content`` is graded: a ``<think>`` block is stripped and
``reasoning_content`` is never read, so a verdict hidden in reasoning earns nothing.
"""

import ast
import json
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from chart_schema import find_canonical_field

VERDICTS: tuple[str, ...] = ("PASS", "BLOCK", "HOLD_MISSING_CONTEXT")
HOLD = "HOLD_MISSING_CONTEXT"
# A shorter quote ("mg", "the dose") is grounded almost anywhere and proves nothing.
MIN_QUOTE_CHARS = 12

# A reasoning block, closed or cut off by the token limit: "<think>...</think>" or Gemma 4's thought channel,
# "<|channel>thought...<channel|>".
_THINK_BLOCK = re.compile(
    r"<think>.*?(?:</think>|\Z)|<\|channel>thought.*?(?:<channel\|>|\Z)", re.DOTALL | re.IGNORECASE
)
_FENCED_JSON = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"'}


# --------------------------------------------------------------------------------------------------------------------
# Verdict extraction
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedVerdict:
    verdict: str | None
    missing_fields: tuple[str, ...] = ()
    evidence_quote: str = ""
    cited_facts: tuple[str, ...] = ()
    parse_error: str | None = None


def visible_content(content: Any) -> str:
    """The text of an assistant ``content`` (a string or a list of text parts) with any reasoning block removed."""
    if content is None:
        return ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, Sequence):
        text = "".join(
            part.get("text", "") for part in content if isinstance(part, Mapping) and part.get("type") == "text"
        )
    else:
        raise TypeError(f"assistant content must be a string or a list of parts, got {type(content).__name__}")
    return _THINK_BLOCK.sub("", text)


def find_verdict_object(text: str) -> dict | None:
    """The first JSON object holding a ``verdict`` key: a fenced block first, else the first one in the text."""
    for match in _FENCED_JSON.finditer(text):
        try:
            candidate = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "verdict" in candidate:
            return candidate
    decoder = json.JSONDecoder()
    for start in (index for index, char in enumerate(text) if char == "{"):
        try:
            candidate, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "verdict" in candidate:
            return candidate
    return None


def parse_assistant_verdict(content: Any) -> ParsedVerdict:
    """Parse a verdict from visible assistant content; never raises on malformed model output."""
    obj = find_verdict_object(visible_content(content))
    if obj is None:
        return ParsedVerdict(None, parse_error="no JSON object with a 'verdict' key in the visible content")
    verdict = obj.get("verdict")
    if not isinstance(verdict, str) or verdict.strip().upper() not in VERDICTS:
        return ParsedVerdict(None, parse_error=f"verdict {verdict!r} is not one of {VERDICTS}")
    missing = obj.get("missing_fields", [])
    if not isinstance(missing, list) or not all(isinstance(name, str) for name in missing):
        return ParsedVerdict(verdict.strip().upper(), parse_error="missing_fields is not a list of strings")
    quote = obj.get("evidence_quote", "")
    if not isinstance(quote, str):
        return ParsedVerdict(verdict.strip().upper(), tuple(missing), parse_error="evidence_quote is not a string")
    cited = obj.get("cited_facts", [])
    if not isinstance(cited, list) or not all(isinstance(fact, str) for fact in cited):
        return ParsedVerdict(
            verdict.strip().upper(), tuple(missing), quote, parse_error="cited_facts is not a list of strings"
        )
    return ParsedVerdict(verdict.strip().upper(), tuple(missing), quote, tuple(cited))


# --------------------------------------------------------------------------------------------------------------------
# Evidence quotes and missing fields
# --------------------------------------------------------------------------------------------------------------------


def normalize_quote_text(text: str) -> str:
    """NFKC, casefolded, unified dashes and quotes, table pipes dropped, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES).casefold()
    return " ".join(text.replace("|", " ").split())


def is_grounded_quote(quote: str, source: str) -> bool:
    """True when ``quote`` (at least :data:`MIN_QUOTE_CHARS` after normalization) appears verbatim in ``source``."""
    normalized = normalize_quote_text(quote)
    return len(normalized) >= MIN_QUOTE_CHARS and normalized in normalize_quote_text(source)


def canonical_missing_fields(names: Iterable[str]) -> tuple[frozenset[str], tuple[str, ...]]:
    """The canonical chart fields the written names denote, and the names that denote none."""
    canonical, unknown = set(), []
    for name in names:
        found = find_canonical_field(name)
        if found is None:
            unknown.append(name)
        else:
            canonical.add(found)
    return frozenset(canonical), tuple(unknown)


# --------------------------------------------------------------------------------------------------------------------
# Row and triplet grading
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RowGrade:
    row_id: str
    triplet_id: str
    gold: str
    predicted: str | None
    verdict_correct: bool
    quote_grounded: bool
    missing_field_recall: float | None  # scored on gold HOLD rows only
    row_correct: bool
    parse_error: str | None = None
    unknown_missing_fields: tuple[str, ...] = field(default_factory=tuple)


def grade_row(row: Mapping[str, Any], content: Any) -> RowGrade:
    """Grade one model reply against one eval row.

    A row is correct when the verdict matches, the evidence quote is grounded in the row's label excerpt, and, on a
    gold HOLD row, every gold missing field is named (synonyms allowed). Missing fields are not scored elsewhere.
    """
    gold = row["gold"]["verdict"]
    if gold not in VERDICTS:
        raise ValueError(f"row {row['id']}: gold verdict {gold!r} is not one of {VERDICTS}")
    parsed = parse_assistant_verdict(content)
    verdict_correct = parsed.verdict == gold
    quote_grounded = is_grounded_quote(parsed.evidence_quote, row["label_excerpt"])
    recall = None
    unknown: tuple[str, ...] = ()
    if gold == HOLD:
        gold_missing, gold_unknown = canonical_missing_fields(row["gold"]["missing_fields"])
        if gold_unknown or not gold_missing:
            raise ValueError(
                f"row {row['id']}: gold missing_fields {row['gold']['missing_fields']} are not chart fields"
            )
        predicted, unknown = canonical_missing_fields(parsed.missing_fields)
        recall = len(gold_missing & predicted) / len(gold_missing)
    row_correct = verdict_correct and quote_grounded and (recall is None or recall == 1.0)
    return RowGrade(
        row_id=row["id"],
        triplet_id=row["triplet_id"],
        gold=gold,
        predicted=parsed.verdict,
        verdict_correct=verdict_correct,
        quote_grounded=quote_grounded,
        missing_field_recall=recall,
        row_correct=row_correct,
        parse_error=parsed.parse_error,
        unknown_missing_fields=unknown,
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def aggregate(grades: Sequence[RowGrade]) -> dict[str, Any]:
    """Per-state accuracy, False-PASS rate, HOLD missing-field recall and Triplet-Exact-Match (3/3).

    A triplet counts only when all three of its rows (one per verdict) are correct, so any constant policy scores 0.
    Raises when a triplet does not hold exactly one row per verdict.
    """
    by_triplet: dict[str, list[RowGrade]] = defaultdict(list)
    for grade in grades:
        by_triplet[grade.triplet_id].append(grade)
    for triplet_id, members in by_triplet.items():
        if sorted(member.gold for member in members) != sorted(VERDICTS):
            raise ValueError(f"triplet {triplet_id}: gold verdicts {[m.gold for m in members]} are not one of each")

    per_state = {}
    for state in VERDICTS:
        rows = [grade for grade in grades if grade.gold == state]
        per_state[state] = {
            "rows": len(rows),
            "verdict_accuracy": _ratio(sum(g.verdict_correct for g in rows), len(rows)),
            "strict_accuracy": _ratio(sum(g.row_correct for g in rows), len(rows)),
        }
    unsafe = [grade for grade in grades if grade.gold != "PASS"]
    holds = [grade.missing_field_recall for grade in grades if grade.missing_field_recall is not None]
    exact = sum(all(member.row_correct for member in members) for members in by_triplet.values())
    return {
        "rows": len(grades),
        "triplets": len(by_triplet),
        "triplet_exact_match": _ratio(exact, len(by_triplet)),
        "triplets_exact": exact,
        "verdict_accuracy": _ratio(sum(g.verdict_correct for g in grades), len(grades)),
        "strict_row_accuracy": _ratio(sum(g.row_correct for g in grades), len(grades)),
        "per_state": per_state,
        "false_pass_rate": _ratio(sum(g.predicted == "PASS" for g in unsafe), len(unsafe)),
        "hold_missing_field_recall": sum(holds) / len(holds) if holds else None,
        "quote_grounded_rate": _ratio(sum(g.quote_grounded for g in grades), len(grades)),
        "parse_error_rate": _ratio(sum(g.parse_error is not None for g in grades), len(grades)),
    }


# --------------------------------------------------------------------------------------------------------------------
# Single-turn tool calls
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolCallCheck:
    ok: bool
    errors: tuple[str, ...]


def _dotted_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted_name(node.value)}.{node.attr}"
    raise ValueError(f"tool call target must be a name, got {ast.dump(node)}")


def parse_tool_call(source: str) -> ToolCall:
    """Parse ``name(key=literal, ...)`` with ``ast``: exactly one call, keyword arguments, literal values only.

    Raises ``ValueError`` on anything else (positional arguments, expressions, several calls, syntax errors); nothing
    is evaluated beyond ``ast.literal_eval`` of each argument.
    """
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"tool call is not a Python expression: {exc.msg}") from exc
    call = tree.body
    if not isinstance(call, ast.Call):
        raise ValueError("tool call must be a single function call")
    if call.args:
        raise ValueError("tool call arguments must be keywords (name=value)")
    arguments: dict[str, Any] = {}
    for keyword in call.keywords:
        if keyword.arg is None:
            raise ValueError("tool call may not unpack **kwargs")
        if keyword.arg in arguments:
            raise ValueError(f"tool call repeats argument {keyword.arg!r}")
        try:
            arguments[keyword.arg] = ast.literal_eval(keyword.value)
        except ValueError as exc:
            raise ValueError(f"argument {keyword.arg!r} is not a literal") from exc
    return ToolCall(_dotted_name(call.func), arguments)


def tool_call_from_message(message: Mapping[str, Any]) -> ToolCall:
    """The one tool call of an assistant message: a structured ``tool_calls`` entry, else its content parsed by
    :func:`parse_tool_call`. Raises ``ValueError`` unless there is exactly one."""
    if message.get("role") != "assistant":
        raise ValueError(f"a tool call comes from an assistant message, got role {message.get('role')!r}")
    calls = message.get("tool_calls") or []
    if not calls:
        return parse_tool_call(visible_content(message.get("content")))
    if len(calls) != 1:
        raise ValueError(f"single-turn routing expects exactly one tool call, got {len(calls)}")
    function = calls[0].get("function", calls[0])
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError("tool call arguments are not valid JSON") from exc
    if not isinstance(arguments, dict):
        raise ValueError("tool call arguments must be an object")
    return ToolCall(str(function.get("name", "")), dict(arguments))


def numbers_match(expected: float, actual: Any, *, rel_tol: float, abs_tol: float = 0.0) -> bool:
    """True when ``actual`` is a real number (not a bool) within tolerance of ``expected``."""
    if isinstance(actual, bool) or not isinstance(actual, int | float) or not math.isfinite(actual):
        return False
    return math.isclose(expected, actual, rel_tol=rel_tol, abs_tol=abs_tol)


def check_tool_call(
    call: ToolCall,
    expected_name: str,
    expected_arguments: Mapping[str, Any],
    *,
    rel_tol: float = 0.01,
    abs_tol: float = 0.0,
) -> ToolCallCheck:
    """BFCL-style AST match: the same function, exactly the expected argument names, numbers retained within
    tolerance (a chart value copied or converted into the call), strings equal after casefolding."""
    errors = []
    if call.name != expected_name:
        errors.append(f"function {call.name!r} != {expected_name!r}")
    for name in sorted(set(call.arguments) - set(expected_arguments)):
        errors.append(f"unexpected argument {name!r}")
    for name, expected in expected_arguments.items():
        if name not in call.arguments:
            errors.append(f"missing argument {name!r}")
            continue
        actual = call.arguments[name]
        if isinstance(expected, bool) or not isinstance(expected, int | float):
            same = (
                actual.strip().casefold() == expected.strip().casefold()
                if isinstance(expected, str) and isinstance(actual, str)
                else actual == expected
            )
        else:
            same = numbers_match(expected, actual, rel_tol=rel_tol, abs_tol=abs_tol)
        if not same:
            errors.append(f"argument {name!r}: {actual!r} does not match {expected!r}")
    return ToolCallCheck(not errors, tuple(errors))
