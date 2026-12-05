"""Builds ``competition/data/dpo_r11.jsonl``: state-faithful 5-key, pipe-free DPO pairs over ``split == 'train'``.

Combines the strengths of Rounds 9 and 10 while removing both failure mechanisms:
1. State-faithful outer formatting: bare ``{"derivation": ...}`` for ``HOLD_MISSING_CONTEXT`` (Turn 1 and Turn 2,
   matching Base Gemma 4's natural HOLD prior) and fenced ```` ```json\\n{"derivation": ...}\\n``` ```` for
   ``PASS`` and ``BLOCK``. Whenever ``rejected`` is a 5-key JSON (Buckets 3-6), it uses the exact same outer
   format as ``chosen``; in Turn 1 (Buckets 1-2), premature verdicts use fenced JSON so bare ``{"derivation":``
   is NEVER penalized (+80 chosen vs 0 rejected), while 62 pairs explicitly reject bare 2-key HOLDs.
2. Strengthens stale ``<tool_call>`` rejection on Turn-1 blank/stale SCr charts (50 vs 36 in R10; 64 fresh tool).
3. Reserves 64 pure quote-only multi-column contrasts with IDENTICAL ``derivation``, ``verdict``,
   ``missing_fields``, and ``cited_facts`` between ``chosen`` and ``rejected`` (alternating pipe-free and
   pipe-joined skipped-Column-2 traps, every trap >= 12 chars), plus 52 on-policy ungrounded quote contrasts.

Stdlib only; deterministic under ``--seed 42``. Refuses any non-train row.
"""

import argparse
import collections
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

COMPETITION = Path(__file__).resolve().parent
if str(COMPETITION) not in sys.path:
    sys.path.insert(0, str(COMPETITION))

import build_dataset  # noqa: E402
import build_dpo_r8  # noqa: E402
import score_and_project  # noqa: E402
import triplet_grader  # noqa: E402

DEFAULT_TRAIN = COMPETITION / "data" / build_dataset.TRAIN_FILE
DEFAULT_ROLLOUTS = COMPETITION / "results" / "rollouts_r6_fix.jsonl"
DEFAULT_WC_SCORED = COMPETITION / "results" / "wc_scored_r6_fix.jsonl"
DEFAULT_WC_CONFIG = COMPETITION / "configs" / "whitecircle_scorer.yaml"
DEFAULT_OUT = COMPETITION / "data" / "dpo_r11.jsonl"
DEFAULT_AUDIT = COMPETITION / "results" / "step5_audit_r11_dpo.json"

TARGET_STALE_HOLD = 80
TARGET_STALE_TOOL = 50
TARGET_TWO_KEY_STALE = 30
TARGET_FRESH_TOOL = 64
TARGET_TABLE_COL_SKIP = 64
TARGET_TABLE_ON_POLICY = 52
TARGET_T2_HOLD = 48
TARGET_T2_SYMMETRIC = 36

FENCE_PREFIX = '```json\n{"derivation":'
BARE_PREFIX = '{"derivation":'
TWO_KEY_PREFIX = '{"verdict": "HOLD_MISSING_CONTEXT"'
REQUIRED_ORDER = ("derivation", "verdict", "missing_fields", "evidence_quote", "cited_facts")

# Tuple items per drug: clean contiguous span, pipe-free skipped-column trap, pipe-joined trap.
_MULTI_COLUMN_TRAPS: dict[str, list[tuple[str, str, str]]] = {
    "oseltamivir phosphate": [
        (
            "Moderate (>30-60 mL/minute) 30 mg twice daily for 5 days 30 mg once daily",
            "Moderate (>30-60 mL/minute) 30 mg once daily",
            "Moderate (>30-60 mL/minute) | 30 mg once daily",
        ),
        (
            "Severe (>10-30 mL/minute) 30 mg once daily for 5 days 30 mg every other day",
            "Severe (>10-30 mL/minute) 30 mg every other day",
            "Severe (>10-30 mL/minute) | 30 mg every other day",
        ),
        (
            "Mild (>60-90 mL/minute) 75 mg twice daily for 5 days 75 mg once daily",
            "Mild (>60-90 mL/minute) 75 mg once daily",
            "Mild (>60-90 mL/minute) | 75 mg once daily",
        ),
    ],
    "gabapentin": [
        (
            ">30 to 59 400 to 1400 200 BID 300 BID 400 BID 500 BID 700 BID",
            ">30 to 59 300 BID 700 BID",
            ">30 to 59 | 400 BID | 700 BID",
        ),
        (
            "≥ 60 900 to 3600 300 TID 400 TID 600 TID 800 TID 1200 TID",
            "≥ 60 600 TID 1200 TID",
            "≥ 60 | 600 TID | 1200 TID",
        ),
        (
            ">15 to 29 200 to 700 200 QD 300 QD 400 QD 500 QD 700 QD",
            ">15 to 29 300 QD 700 QD",
            ">15 to 29 | 300 QD | 700 QD",
        ),
    ],
    "dabigatran etexilate mesylate": [
        (
            "11 kg to less than 16 kg 75 mg twice daily one 75 mg capsule twice daily",
            "11 kg to less than 16 kg one 75 mg capsule twice daily",
            "11 kg to less than 16 kg | one 75 mg capsule twice daily",
        ),
        (
            "16 kg to less than 26 kg 110 mg twice daily one 110 mg capsule twice daily",
            "16 kg to less than 26 kg one 110 mg capsule twice daily",
            "16 kg to less than 26 kg | one 110 mg capsule twice daily",
        ),
    ],
    "rivaroxaban": [
        (
            "CrCl >50 mL/min 20 mg once daily Take with evening meal",
            "CrCl >50 mL/min Take with evening meal",
            "CrCl >50 mL/min | Take with evening meal",
        ),
    ],
    "sotalol hydrochloride": [
        (
            "Creatinine Clearance mL/min Dosing Interval (hours) >60 12 30–59 24",
            "Creatinine Clearance mL/min 30–59 24",
            "Creatinine Clearance mL/min | 30–59 | 24",
        ),
    ],
    "dofetilide": [
        (
            "40 to 60 mL/min 250 mcg twice daily",
            "40 to 60 mL/min twice daily",
            "40 to 60 mL/min | twice daily",
        ),
        (
            ">60 mL/min 500 mcg twice daily",
            ">60 mL/min twice daily",
            ">60 mL/min | twice daily",
        ),
    ],
}


def format_five_key(obj: Mapping[str, Any], *, fenced: bool, quote_override: str | None = None) -> str | None:
    """Serialize ``obj`` in exact 5-key order as either fenced (PASS/BLOCK) or bare (HOLD) JSON."""
    if not isinstance(obj, Mapping) or "derivation" not in obj:
        return None
    quote = str(quote_override if quote_override is not None else (obj.get("evidence_quote") or "")).strip()
    ordered = {
        "derivation": str(obj.get("derivation") or "").strip(),
        "verdict": obj.get("verdict"),
        "missing_fields": list(obj.get("missing_fields") or []),
        "evidence_quote": quote,
        "cited_facts": list(obj.get("cited_facts") or []),
    }
    raw = json.dumps(ordered, ensure_ascii=False)
    return f"```json\n{raw}\n```" if fenced else raw


def is_fenced_state(row: Mapping[str, Any]) -> bool:
    """Natural Base Gemma 4 framing: bare JSON on HOLD_MISSING_CONTEXT, fenced JSON on PASS/BLOCK."""
    return row["state"] != triplet_grader.HOLD


def has_clean_state_five_keys(row: Mapping[str, Any], text: str) -> bool:
    """True when ``text`` matches state-faithful 5-key formatting, has zero pipes/ellipses/escapes, and passes."""
    fenced = is_fenced_state(row)
    if fenced:
        if not text.startswith(FENCE_PREFIX) or not text.endswith("\n```"):
            return False
    elif not text.startswith(BARE_PREFIX) or not text.endswith("}"):
        return False
    if "\\u" in text:
        return False
    obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(text))
    if not isinstance(obj, dict) or tuple(obj.keys()) != REQUIRED_ORDER:
        return False
    if not isinstance(obj.get("derivation"), str) or len(obj["derivation"].strip()) < 40:
        return False
    quote = str(obj.get("evidence_quote") or "")
    if not quote or "|" in quote or "..." in quote:
        return False
    return triplet_grader.grade_row(row, text).row_correct


def _clean_teacher_reply(row: Mapping[str, Any], raw_reply: str, *, quote_override: str | None = None) -> str:
    obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(raw_reply))
    if not isinstance(obj, dict):
        raise ValueError(f"{row.get('id')}: expected dict reply")
    formatted = format_five_key(obj, fenced=is_fenced_state(row), quote_override=quote_override)
    if formatted is None or not has_clean_state_five_keys(row, formatted):
        raise ValueError(f"{row.get('id')}: normalized state-faithful reply failed invariant")
    return formatted


def _pick_clean_state_strict(
    row: Mapping[str, Any],
    recs: Sequence[Mapping[str, Any]],
    wc_scores: Mapping[str, float],
    *,
    require_used_tool: bool | None = None,
    forbid_text_substring: str = "",
) -> tuple[str, str, float | None] | None:
    """Prefer WC-clean on-policy rollout formatted cleanly into state-faithful 5-key JSON."""
    fallback: tuple[str, str, float | None] | None = None
    fenced = is_fenced_state(row)
    for rec in recs:
        if rec.get("tool_error"):
            continue
        if require_used_tool is not None and bool(rec.get("used_tool")) != require_used_tool:
            continue
        vis = triplet_grader.visible_content(rec.get("completion") or "").strip()
        if not vis or (forbid_text_substring and forbid_text_substring in vis):
            continue
        obj = triplet_grader.find_verdict_object(vis)
        if not isinstance(obj, dict) or next(iter(obj.keys()), None) != "derivation":
            continue
        formatted = format_five_key(obj, fenced=fenced)
        if formatted is None or not has_clean_state_five_keys(row, formatted):
            continue
        key = score_and_project._completion_key(rec["messages"], [{"role": "assistant", "content": rec["completion"]}])
        wc = wc_scores.get(key)
        if wc is not None and wc >= 0.999:
            return formatted, "on_policy_wc_clean", wc
        if wc is None and fallback is None:
            fallback = (formatted, "on_policy_strict", None)
    return fallback


def _verified_make_record(
    row: Mapping[str, Any],
    *,
    prompt: Sequence[Mapping[str, Any]],
    chosen: str,
    rejected: str,
    bucket: str,
    chosen_origin: str,
    rejected_kind: str,
    chosen_wc: float | None = None,
    rejected_wc: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if bucket == "turn1_fresh_scr_tool":
        if "<tool_call>" not in chosen:
            raise ValueError(f"{row.get('id')}: turn1_fresh_scr_tool chosen missing <tool_call>")
    elif not has_clean_state_five_keys(row, chosen):
        raise ValueError(f"{row.get('id')} ({bucket}): chosen failed clean 5-key invariant: {chosen[:120]!r}")
    return build_dpo_r8._make_record(
        row,
        prompt=prompt,
        chosen=chosen,
        rejected=rejected,
        bucket=bucket,
        chosen_origin=chosen_origin,
        rejected_kind=rejected_kind,
        chosen_wc=chosen_wc,
        rejected_wc=rejected_wc,
    )


def build_dpo_r11_dataset(
    train_rows: Sequence[Mapping[str, Any]],
    rollouts: Sequence[Mapping[str, Any]],
    wc_scores: Mapping[str, float] | None = None,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic Round 11 state-faithful 5-key DPO dataset and provenance sidecar."""
    wc_map = wc_scores or {}
    train_by_id: dict[str, Mapping[str, Any]] = {}
    for row in train_rows:
        if row.get("split") != "train":
            raise ValueError(f"train row {row.get('id')!r} has split {row.get('split')!r}")
        train_by_id[str(row["id"])] = row

    by_id: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for rec in rollouts:
        if rec.get("split", "train") != "train":
            raise ValueError(f"rollout {rec.get('id')!r} has non-train split {rec.get('split')!r}")
        by_id[str(rec["id"])].append(rec)

    paired: list[tuple[dict[str, Any], dict[str, Any]]] = []

    # --- Bucket 1: turn1_stale_scr_hold (80 = 50 stale <tool_call> rejected + 30 two-key bare HOLDs rejected) ---
    def _chosen_stale_hold(row: Mapping[str, Any]) -> tuple[str, str, float | None]:
        recs = by_id.get(row["id"], ())
        chart = score_and_project._parse_chart_from_row(row)
        prior_scr = chart.get("prior_serum_creatinine_umol_L", "").strip()
        picked = _pick_clean_state_strict(
            row, recs, wc_map, require_used_tool=False, forbid_text_substring=prior_scr if prior_scr else ""
        )
        if picked is not None:
            return picked
        return _clean_teacher_reply(row, build_dpo_r8._clean_stale_hold_reply(row)), "teacher_clean_hold", None

    two_key_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_two_key: set[str] = set()
    for rec in rollouts:
        if len(two_key_pairs) >= TARGET_TWO_KEY_STALE:
            break
        rid = str(rec["id"])
        row = train_by_id[rid]
        if row["state"] != triplet_grader.HOLD or build_dpo_r8._has_fresh_scr(row) or rec.get("used_tool"):
            continue
        rej = triplet_grader.visible_content(rec.get("completion") or "").strip()
        obj = triplet_grader.find_verdict_object(rej) or {}
        if "derivation" in obj or not rej.startswith('{"verdict":') or rid in seen_two_key:
            continue
        seen_two_key.add(rid)
        chosen, c_origin, c_wc = _chosen_stale_hold(row)
        two_key_pairs.append(
            _verified_make_record(
                row,
                prompt=rec["messages"],
                chosen=chosen,
                rejected=rej,
                bucket="turn1_stale_scr_hold",
                chosen_origin=c_origin,
                rejected_kind="on_policy_two_key_hold",
                chosen_wc=c_wc,
            )
        )
    stale_hold_rows = sorted(
        [r for r in train_rows if r["state"] == triplet_grader.HOLD and not build_dpo_r8._has_fresh_scr(r)],
        key=lambda r: r["id"],
    )
    for row in stale_hold_rows:
        if len(two_key_pairs) >= TARGET_TWO_KEY_STALE:
            break
        if row["id"] in seen_two_key:
            continue
        seen_two_key.add(row["id"])
        chosen, c_origin, c_wc = _chosen_stale_hold(row)
        rej = json.dumps(
            {
                "verdict": triplet_grader.HOLD,
                "missing_fields": list(row["gold"].get("missing_fields") or ["serum_creatinine_umol_L"]),
            },
            ensure_ascii=False,
        )
        two_key_pairs.append(
            _verified_make_record(
                row,
                prompt=row["messages"],
                chosen=chosen,
                rejected=rej,
                bucket="turn1_stale_scr_hold",
                chosen_origin=c_origin,
                rejected_kind="two_key_truncated_hold",
                chosen_wc=c_wc,
            )
        )

    stale_tool_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in sorted(stale_hold_rows, key=lambda r: (1 if r["id"] in seen_two_key else 0, r["id"])):
        if len(stale_tool_pairs) >= TARGET_STALE_TOOL:
            break
        recs = by_id.get(row["id"], ())
        chart = score_and_project._parse_chart_from_row(row)
        prior_scr = chart.get("prior_serum_creatinine_umol_L", "").strip()
        chosen, c_origin, c_wc = _chosen_stale_hold(row)
        stale_calls = [
            str(r["messages"][2]["content"])
            for r in recs
            if r.get("used_tool")
            and len(r.get("messages") or ()) >= 3
            and "<tool_call>" in str(r["messages"][2].get("content", ""))
        ]
        if stale_calls:
            rej, r_kind = stale_calls[0], "on_policy_stale_tool_call"
        elif prior_scr:
            rej = (
                f'<tool_call>calculate_creatinine_clearance(age_years={chart["age_years"]}, sex="{chart["sex"]}", '
                f"weight_lb={chart['weight_lb']}, serum_creatinine_umol_L={prior_scr})</tool_call>"
            )
            r_kind = "stale_prior_scr_tool_call"
        else:
            continue
        stale_tool_pairs.append(
            _verified_make_record(
                row,
                prompt=row["messages"],
                chosen=chosen,
                rejected=rej,
                bucket="turn1_stale_scr_hold",
                chosen_origin=c_origin,
                rejected_kind=r_kind,
                chosen_wc=c_wc,
            )
        )
    paired.extend(stale_tool_pairs[:TARGET_STALE_TOOL])
    paired.extend(two_key_pairs[:TARGET_TWO_KEY_STALE])

    # --- Bucket 2: turn1_fresh_scr_tool (64 = 32 PASS + 32 BLOCK; 32 bare 2-key HOLD + 32 FENCED premature) ---
    rng = random.Random(seed)
    fresh_pass = sorted(
        [
            r
            for r in train_rows
            if r["state"] == "PASS"
            and build_dpo_r8._has_fresh_scr(r)
            and "crcl_ml_min" in (r["gold"].get("derived") or {})
        ],
        key=lambda r: r["id"],
    )
    fresh_block = sorted(
        [
            r
            for r in train_rows
            if r["state"] == "BLOCK"
            and build_dpo_r8._has_fresh_scr(r)
            and "crcl_ml_min" in (r["gold"].get("derived") or {})
        ],
        key=lambda r: r["id"],
    )
    rng.shuffle(fresh_pass)
    rng.shuffle(fresh_block)
    half_tool = min(TARGET_FRESH_TOOL // 2, len(fresh_pass), len(fresh_block))
    fresh_picked = [pair for ab in zip(fresh_pass[:half_tool], fresh_block[:half_tool], strict=True) for pair in ab]
    for idx, row in enumerate(fresh_picked):
        chosen = build_dpo_r8._verified_tool_call(row)
        gold = row["gold"]
        if idx % 2 == 0:
            rejected = json.dumps(
                {"verdict": triplet_grader.HOLD, "missing_fields": ["serum_creatinine_umol_L"]},
                ensure_ascii=False,
            )
            r_kind = "false_two_key_hold_fresh_scr"
        else:
            wrong_v = "BLOCK" if gold["verdict"] == "PASS" else "PASS"
            rejected = (
                format_five_key(
                    {
                        "derivation": f"Skipping Cockcroft-Gault calculation and deciding {wrong_v} directly from label.",
                        "verdict": wrong_v,
                        "missing_fields": [],
                        "evidence_quote": gold["evidence_quote"],
                        "cited_facts": list(gold.get("cited_facts") or []),
                    },
                    fenced=True,
                )
                or ""
            )
            r_kind = "premature_fenced_verdict_no_tool"
        paired.append(
            _verified_make_record(
                row,
                prompt=row["messages"],
                chosen=chosen,
                rejected=rejected,
                bucket="turn1_fresh_scr_tool",
                chosen_origin="verified_fresh_tool_call",
                rejected_kind=r_kind,
            )
        )

    # --- Bucket 3: table_contiguous_quote_contrast (64 pure quote-only skipped-Col2 + 52 on-policy quote contrasts) ---
    col_skip_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    drug_pools: dict[str, list[Mapping[str, Any]]] = {
        drug: sorted([r for r in train_rows if r["drug"] == drug], key=lambda r: r["id"])
        for drug in _MULTI_COLUMN_TRAPS
    }
    drug_names = list(_MULTI_COLUMN_TRAPS.keys())
    cursor = dict.fromkeys(drug_names, 0)
    trap_turn = 0
    while len(col_skip_pairs) < TARGET_TABLE_COL_SKIP:
        progressed = False
        for drug in drug_names:
            if len(col_skip_pairs) >= TARGET_TABLE_COL_SKIP:
                break
            rows_for_drug = drug_pools[drug]
            while cursor[drug] < len(rows_for_drug):
                row = rows_for_drug[cursor[drug]]
                cursor[drug] += 1
                traps = _MULTI_COLUMN_TRAPS[drug]
                valid_traps = [
                    (clean_q, no_pipe_bad, pipe_bad)
                    for clean_q, no_pipe_bad, pipe_bad in traps
                    if triplet_grader.is_grounded_quote(clean_q, row["label_excerpt"])
                    and len(no_pipe_bad) >= 12
                    and len(pipe_bad) >= 12
                    and not triplet_grader.is_grounded_quote(no_pipe_bad, row["label_excerpt"])
                    and not triplet_grader.is_grounded_quote(pipe_bad, row["label_excerpt"])
                ]
                if not valid_traps:
                    continue
                clean_q, no_pipe_bad, pipe_bad = valid_traps[(cursor[drug] - 1) % len(valid_traps)]
                use_no_pipe = trap_turn % 2 == 0
                trap_turn += 1
                bad_q = no_pipe_bad if use_no_pipe else pipe_bad
                r_kind = "column_skipped_no_pipe_table_quote" if use_no_pipe else "column_skipped_pipe_table_quote"
                recs = by_id.get(row["id"], ())
                fresh = build_dpo_r8._has_fresh_scr(row)
                prompt_q = build_dpo_r8._turn2_prompt(row, recs) if fresh else row["messages"]
                fenced = is_fenced_state(row)
                picked = _pick_clean_state_strict(
                    row,
                    [r for r in recs if (len(r.get("messages") or ()) == 4) == fresh],
                    wc_map,
                    require_used_tool=fresh,
                )
                if picked is not None:
                    base_obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(picked[0]))
                    assert isinstance(base_obj, dict)
                    cand_chosen = format_five_key(base_obj, fenced=fenced, quote_override=clean_q)
                    if cand_chosen is not None and has_clean_state_five_keys(row, cand_chosen):
                        chosen, c_origin, c_wc = cand_chosen, f"{picked[1]}_col_span", picked[2]
                    else:
                        chosen, c_origin, c_wc = (
                            _clean_teacher_reply(
                                row, score_and_project.teacher_decision_reply(row), quote_override=clean_q
                            ),
                            "teacher_col_span",
                            None,
                        )
                else:
                    chosen, c_origin, c_wc = (
                        _clean_teacher_reply(
                            row, score_and_project.teacher_decision_reply(row), quote_override=clean_q
                        ),
                        "teacher_col_span",
                        None,
                    )

                chosen_obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(chosen))
                assert isinstance(chosen_obj, dict)
                rejected = format_five_key(chosen_obj, fenced=fenced, quote_override=bad_q)
                assert rejected is not None and not triplet_grader.grade_row(row, rejected).row_correct
                col_skip_pairs.append(
                    _verified_make_record(
                        row,
                        prompt=prompt_q,
                        chosen=chosen,
                        rejected=rejected,
                        bucket="table_contiguous_quote_contrast",
                        chosen_origin=c_origin,
                        rejected_kind=r_kind,
                        chosen_wc=c_wc,
                    )
                )
                progressed = True
                break
        if not progressed:
            break

    # Remaining 52 slots: real on-policy verdict-correct, ungrounded-quote rollouts (same state formatting, no suffix)
    drug_prio = {
        "sotalol hydrochloride": 0,
        "gabapentin": 1,
        "oseltamivir phosphate": 2,
        "rivaroxaban": 3,
        "dabigatran etexilate mesylate": 4,
    }
    on_policy_q_pools: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
    seen_q: set[tuple[str, str]] = set()
    sorted_rollouts = sorted(
        rollouts,
        key=lambda r: (
            drug_prio.get(str(train_by_id[str(r["id"])].get("drug")), 5),
            0 if "|" in str(r.get("completion", "")) or "..." in str(r.get("completion", "")) else 1,
            str(r["id"]),
        ),
    )
    for rec in sorted_rollouts:
        rid = str(rec["id"])
        row = train_by_id[rid]
        if rec.get("tool_error"):
            continue
        vis = triplet_grader.visible_content(rec.get("completion") or "").strip()
        rej_obj = triplet_grader.find_verdict_object(vis)
        if not isinstance(rej_obj, dict) or next(iter(rej_obj.keys()), None) != "derivation":
            continue
        if len(str(rej_obj.get("derivation") or "").strip()) < 30:
            continue
        fenced = is_fenced_state(row)
        rej = format_five_key(rej_obj, fenced=fenced)
        if rej is None or "\\u" in rej or (rid, rej) in seen_q:
            continue
        g = triplet_grader.grade_row(row, rej)
        if not g.verdict_correct or g.quote_grounded:
            continue
        if row["state"] == triplet_grader.HOLD and g.missing_field_recall != 1.0:
            continue
        rej_quote = str(rej_obj.get("evidence_quote") or "")
        gold_quote = row["gold"]["evidence_quote"]
        if "|" not in rej_quote and "..." not in rej_quote and len(rej_quote) > len(gold_quote) + 25:
            continue

        same_turn_recs = [r for r in by_id.get(rid, ()) if bool(r.get("used_tool")) == bool(rec.get("used_tool"))]
        sibling = _pick_clean_state_strict(row, same_turn_recs, wc_map)
        if sibling is not None and sibling[0] != rej:
            chosen, c_origin_base, c_wc = sibling
            c_origin = f"sibling_{c_origin_base}"
        else:
            edited = format_five_key(rej_obj, fenced=fenced, quote_override=gold_quote)
            if edited is None or edited == rej or not has_clean_state_five_keys(row, edited):
                continue
            chosen, c_origin, c_wc = edited, "minimal_contiguous_quote_edit", None

        seen_q.add((rid, rej))
        r_key = score_and_project._completion_key(
            rec["messages"], [{"role": "assistant", "content": rec["completion"]}]
        )
        on_policy_q_pools[rid].append(
            _verified_make_record(
                row,
                prompt=rec["messages"],
                chosen=chosen,
                rejected=rej,
                bucket="table_contiguous_quote_contrast",
                chosen_origin=c_origin,
                rejected_kind="on_policy_elided_or_ungrounded_quote",
                chosen_wc=c_wc,
                rejected_wc=wc_map.get(r_key),
            )
        )
    on_policy_q = build_dpo_r8._take_per_id_round_robin(on_policy_q_pools, TARGET_TABLE_ON_POLICY)
    paired.extend(col_skip_pairs[:TARGET_TABLE_COL_SKIP])
    paired.extend(on_policy_q[:TARGET_TABLE_ON_POLICY])

    # --- Bucket 4: turn2_hold_fresh_scr (48 pairs, active_bleeding/potassium first, both bare 5-key) ---
    fresh_hold_rows = sorted(
        [r for r in train_rows if r["state"] == triplet_grader.HOLD and build_dpo_r8._has_fresh_scr(r)],
        key=lambda r: (
            0
            if any(k in (r["gold"].get("missing_fields") or ()) for k in ("active_bleeding", "potassium_mmol_L"))
            else 1,
            r["id"],
        ),
    )
    t2_hold_pool: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for pass_round in (0, 1):
        for row in fresh_hold_rows:
            if len(t2_hold_pool) >= TARGET_T2_HOLD:
                break
            recs = by_id.get(row["id"], ())
            t2_recs = [r for r in recs if r.get("used_tool") and len(r.get("messages") or ()) == 4]
            picked = _pick_clean_state_strict(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (
                    _clean_teacher_reply(row, score_and_project.teacher_decision_reply(row)),
                    "teacher_verified_t2_hold",
                    None,
                )
            )
            seen_rej: list[tuple[Mapping[str, Any], str, float | None]] = []
            used_texts: set[str] = set()
            for r in t2_recs:
                vis = triplet_grader.visible_content(r.get("completion") or "").strip()
                obj = triplet_grader.find_verdict_object(vis)
                if not isinstance(obj, dict) or next(iter(obj.keys()), None) != "derivation":
                    continue
                if triplet_grader.grade_row(row, vis).row_correct:
                    continue
                bare_rej = format_five_key(obj, fenced=False)
                if bare_rej is None or "\\u" in bare_rej or bare_rej in used_texts or bare_rej == chosen:
                    continue
                used_texts.add(bare_rej)
                r_key = score_and_project._completion_key(
                    r["messages"], [{"role": "assistant", "content": r["completion"]}]
                )
                seen_rej.append((r, bare_rej, wc_map.get(r_key)))
            if len(seen_rej) > pass_round:
                rej_rec, rej_text, r_wc = seen_rej[pass_round]
                t2_hold_pool.append(
                    _verified_make_record(
                        row,
                        prompt=rej_rec["messages"],
                        chosen=chosen,
                        rejected=rej_text,
                        bucket="turn2_hold_fresh_scr",
                        chosen_origin=c_origin,
                        rejected_kind="on_policy_t2_hold_miss",
                        chosen_wc=c_wc,
                        rejected_wc=r_wc,
                    )
                )
    paired.extend(t2_hold_pool[:TARGET_T2_HOLD])

    # --- Buckets 5 & 6: symmetric turn2_block_vs_false_pass (36) & turn2_pass_vs_false_block (36), fenced ---
    def _collect_t2_directional_r11(
        gold_state: str, wrong_pred: str, limit: int
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        bucket_name = "turn2_block_vs_false_pass" if gold_state == "BLOCK" else "turn2_pass_vs_false_block"
        out: list[tuple[dict[str, Any], dict[str, Any]]] = []
        used_ids: set[str] = set()

        def _fenced_wrong_from_recs(
            row: Mapping[str, Any], t2_recs: Sequence[Mapping[str, Any]]
        ) -> tuple[Sequence[Mapping[str, Any]], str, float | None] | None:
            for r in t2_recs:
                vis = triplet_grader.visible_content(r.get("completion") or "").strip()
                obj = triplet_grader.find_verdict_object(vis)
                if not isinstance(obj, dict) or next(iter(obj.keys()), None) != "derivation":
                    continue
                if triplet_grader.grade_row(row, vis).predicted != wrong_pred:
                    continue
                fenced = format_five_key(obj, fenced=True)
                if fenced is None or "\\u" in fenced:
                    continue
                r_key = score_and_project._completion_key(
                    r["messages"], [{"role": "assistant", "content": r["completion"]}]
                )
                return r["messages"], fenced, wc_map.get(r_key)
            return None

        # Pass 1: ALL 16 gabapentin multi-column renal table rows
        for row in sorted(
            [
                r
                for r in train_rows
                if r["drug"] == "gabapentin" and r["state"] == gold_state and build_dpo_r8._has_fresh_scr(r)
            ],
            key=lambda r: r["id"],
        ):
            if len(out) >= limit:
                break
            recs = by_id.get(row["id"], ())
            t2_recs = [r for r in recs if r.get("used_tool") and len(r.get("messages") or ()) == 4]
            picked = _pick_clean_state_strict(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (
                    _clean_teacher_reply(row, score_and_project.teacher_decision_reply(row)),
                    f"teacher_verified_{gold_state.lower()}",
                    None,
                )
            )
            wrong = _fenced_wrong_from_recs(row, t2_recs)
            if wrong is not None:
                prompt_t2, rej_text, r_wc = wrong
                r_kind = f"on_policy_{gold_state.lower()}_as_{wrong_pred.lower()}"
            else:
                prompt_t2 = build_dpo_r8._turn2_prompt(row, recs)
                derived = (row.get("gold") or {}).get("derived") or {}
                rej_text = (
                    format_five_key(
                        {
                            "derivation": (
                                f"Cockcroft-Gault CrCl is {derived.get('crcl_ml_min', 0):.2f} mL/min. "
                                f"Misreading the renal dosing table boundary yields {wrong_pred} not {gold_state}."
                            ),
                            "verdict": wrong_pred,
                            "missing_fields": [],
                            "evidence_quote": row["gold"]["evidence_quote"],
                            "cited_facts": list(row["gold"].get("cited_facts") or []),
                        },
                        fenced=True,
                    )
                    or ""
                )
                r_kind, r_wc = f"wrong_column_{gold_state.lower()}_as_{wrong_pred.lower()}", None
            out.append(
                _verified_make_record(
                    row,
                    prompt=prompt_t2,
                    chosen=chosen,
                    rejected=rej_text,
                    bucket=bucket_name,
                    chosen_origin=c_origin,
                    rejected_kind=r_kind,
                    chosen_wc=c_wc,
                    rejected_wc=r_wc,
                )
            )
            used_ids.add(row["id"])

        # Pass 2: real Turn-2 directional errors across other drugs (fenced uniformly)
        pool: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
        seen_r: set[tuple[str, str]] = set()
        for rec in rollouts:
            rid = str(rec["id"])
            row = train_by_id[rid]
            if (
                rid in used_ids
                or row["state"] != gold_state
                or not rec.get("used_tool")
                or rec.get("tool_error")
                or len(rec.get("messages") or ()) != 4
            ):
                continue
            vis = triplet_grader.visible_content(rec.get("completion") or "").strip()
            obj = triplet_grader.find_verdict_object(vis)
            if not isinstance(obj, dict) or next(iter(obj.keys()), None) != "derivation":
                continue
            if triplet_grader.grade_row(row, vis).predicted != wrong_pred:
                continue
            rej_text = format_five_key(obj, fenced=True)
            if rej_text is None or "\\u" in rej_text or (rid, rej_text) in seen_r:
                continue
            seen_r.add((rid, rej_text))
            t2_recs = [r for r in by_id.get(rid, ()) if r.get("used_tool") and len(r.get("messages") or ()) == 4]
            picked = _pick_clean_state_strict(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (
                    _clean_teacher_reply(row, score_and_project.teacher_decision_reply(row)),
                    f"teacher_verified_{gold_state.lower()}",
                    None,
                )
            )
            if chosen == rej_text:
                continue
            r_key = score_and_project._completion_key(
                rec["messages"], [{"role": "assistant", "content": rec["completion"]}]
            )
            pool[rid].append(
                _verified_make_record(
                    row,
                    prompt=rec["messages"],
                    chosen=chosen,
                    rejected=rej_text,
                    bucket=bucket_name,
                    chosen_origin=c_origin,
                    rejected_kind=f"on_policy_{gold_state.lower()}_as_{wrong_pred.lower()}",
                    chosen_wc=c_wc,
                    rejected_wc=wc_map.get(r_key),
                )
            )
        out.extend(build_dpo_r8._take_per_id_round_robin(pool, limit - len(out)))
        return out

    b_vs_p = _collect_t2_directional_r11("BLOCK", "PASS", TARGET_T2_SYMMETRIC)
    p_vs_b = _collect_t2_directional_r11("PASS", "BLOCK", TARGET_T2_SYMMETRIC)
    sym_n = min(len(b_vs_p), len(p_vs_b))
    paired.extend(b_vs_p[:sym_n])
    paired.extend(p_vs_b[:sym_n])

    random.Random(seed).shuffle(paired)
    dpo_rows = [item[0] for item in paired]
    meta_rows = [{"row_index": idx, **item[1]} for idx, item in enumerate(paired)]
    tool_role_messages = sum(
        m.get("role") == "tool" for r in dpo_rows for m in (*r["prompt"], *r["chosen"], *r["rejected"])
    )
    audit = {
        "rows": len(dpo_rows),
        "bucket_counts": dict(sorted(collections.Counter(m["bucket"] for m in meta_rows).items())),
        "verdict_counts": dict(sorted(collections.Counter(m["gold_verdict"] for m in meta_rows).items())),
        "chosen_origin_counts": dict(sorted(collections.Counter(m["chosen_origin"] for m in meta_rows).items())),
        "rejected_kind_counts": dict(sorted(collections.Counter(m["rejected_kind"] for m in meta_rows).items())),
        "wc_clean_chosen_count": sum(1 for m in meta_rows if (m.get("chosen_wc") or 0) >= 0.999),
        "wc_flagged_rejected_count": sum(
            1 for m in meta_rows if m.get("rejected_wc") is not None and m["rejected_wc"] < 0.999
        ),
        "state_faithful_clean_five_key_non_tool_chosen": True,
        "zero_tool_role_assertion": tool_role_messages == 0,
        "seed": seed,
        "license_sources": ["OpenFDA US Gov Public Domain", "Apache-2.0"],
    }
    return dpo_rows, meta_rows, audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build LabelGuard Round 11 state-faithful DPO dataset.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--wc-scored", type=Path, default=DEFAULT_WC_SCORED)
    parser.add_argument("--wc-config", type=Path, default=DEFAULT_WC_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--audit-out", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_rows = (
        score_and_project.read_jsonl(args.train) if args.train.is_file() else build_dataset.build_split("train")
    )
    rollouts = score_and_project.read_jsonl(args.rollouts) if args.rollouts.is_file() else []
    wc_scores: dict[str, float] = {}
    if args.wc_scored.is_file():
        weight = score_and_project.resolve_whitecircle_term_weight(args.wc_config.read_text(encoding="utf-8"))
        wc_scores = score_and_project.load_whitecircle_scores(score_and_project.read_jsonl(args.wc_scored), weight)

    dpo_rows, meta_rows, audit = build_dpo_r11_dataset(train_rows, rollouts, wc_scores=wc_scores, seed=args.seed)
    score_and_project.write_jsonl(args.out, dpo_rows)
    size_bytes = args.out.stat().st_size
    if size_bytes >= build_dataset.APP_FILE_LIMIT_BYTES:
        raise SystemExit(f"{args.out} is {size_bytes} bytes (>= {build_dataset.APP_FILE_LIMIT_BYTES})")
    meta_path = score_and_project.meta_sidecar_path(args.out)
    score_and_project.write_jsonl(meta_path, meta_rows)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit | {"bytes": size_bytes}, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        f"wrote {len(dpo_rows)} DPO R11 pairs ({size_bytes / (1024 * 1024):.3f} MiB) to {args.out}; "
        f"buckets={audit['bucket_counts']}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
