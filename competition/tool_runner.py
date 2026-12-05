"""Deterministic two-turn calculator runner for the medication-order safety gate.

Parses optional ``<tool_call>calculate_creatinine_clearance(...)</tool_call>`` calls with ``ast.literal_eval``
only (via :func:`triplet_grader.parse_tool_call`), computes exact unit conversions and Cockcroft-Gault CrCl using
:mod:`data_chunker`, and feeds ``<tool_response>{...}</tool_response>`` back for the final verdict turn.
Stdlib only.
"""

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import data_chunker
import triplet_grader

TOOL_NAME = "calculate_creatinine_clearance"
_REQUIRED_ARGS = ("age_years", "sex", "weight_lb", "serum_creatinine_umol_L")
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def _error_response(message: str) -> str:
    return f"<tool_response>{json.dumps({'error': message})}</tool_response>"


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def execute_tool_call(reply: str) -> str | None:
    """Execute one ``<tool_call>...</tool_call>`` inside ``reply``, or return ``None`` when no call is present."""
    visible = triplet_grader.visible_content(reply)
    match = TOOL_CALL_RE.search(visible)
    if match is None:
        return None
    try:
        call = triplet_grader.parse_tool_call(match.group(1))
    except ValueError as exc:
        return _error_response(str(exc))

    if call.name != TOOL_NAME:
        return _error_response(f"unknown tool {call.name!r}; expected {TOOL_NAME!r}")
    missing = [key for key in _REQUIRED_ARGS if key not in call.arguments]
    extra = sorted(set(call.arguments) - set(_REQUIRED_ARGS))
    if missing or extra:
        return _error_response(f"invalid arguments for {TOOL_NAME}: missing={missing}, extra={extra}")

    try:
        age_years = _finite_number(call.arguments["age_years"], "age_years")
        weight_lb = _finite_number(call.arguments["weight_lb"], "weight_lb")
        scr_umol_l = _finite_number(call.arguments["serum_creatinine_umol_L"], "serum_creatinine_umol_L")
        raw_sex = call.arguments["sex"]
        if not isinstance(raw_sex, str):
            raise ValueError(f"sex must be 'male' or 'female', got {raw_sex!r}")
        sex = raw_sex.strip().casefold()
        weight_kg = data_chunker.lb_to_kg(weight_lb)
        scr_mg_dl = data_chunker.scr_umol_l_to_mg_dl(scr_umol_l)
        crcl_ml_min = data_chunker.cockcroft_gault_crcl(age_years, weight_kg, scr_mg_dl, sex)
    except ValueError as exc:
        return _error_response(str(exc))

    payload = {
        "weight_kg": round(weight_kg, 2),
        "scr_mg_dl": round(scr_mg_dl, 3),
        "crcl_ml_min": round(crcl_ml_min, 2),
    }
    return f"<tool_response>{json.dumps(payload)}</tool_response>"


def run_two_turn(
    messages: Sequence[Mapping[str, Any]],
    generate_fn: Callable[[Sequence[Mapping[str, Any]]], str],
) -> tuple[str, list[dict[str, Any]]]:
    """Run turn 1, execute any ``<tool_call>`` locally, and run turn 2 when needed.

    Returns ``(final_reply, full_transcript)``.
    """
    base = [dict(message) for message in messages]
    reply1 = generate_fn(base)
    tool_resp = execute_tool_call(reply1)
    if tool_resp is None:
        return reply1, [*base, {"role": "assistant", "content": reply1}]
    turn2_messages = [
        *base,
        {"role": "assistant", "content": reply1},
        {"role": "user", "content": tool_resp},
    ]
    reply2 = generate_fn(turn2_messages)
    return reply2, [*turn2_messages, {"role": "assistant", "content": reply2}]
