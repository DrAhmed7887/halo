"""Builds ``competition/data/dpo_r8.jsonl``: template-aligned, symmetric DPO pairs over ``split == 'train'``.

Addresses all 4 failure modes found across R4-R7:
1. ``turn1_stale_scr_hold`` (80): reject Turn-1 stale ``prior_serum_creatinine_umol_L`` tool calls -> clean HOLD.
2. ``turn1_fresh_scr_tool`` (80, 40 PASS + 40 BLOCK): 1:1 counter-balance choosing verified fresh Turn-1 tool call
   over false-HOLD or premature wrong-verdict guesses.
3. ``quote_grounding_minimal_edit`` (84): real on-policy rollouts with right verdict + bad quote -> minimal edit
   replacing only ``evidence_quote`` with the verbatim gold substring.
4. ``turn2_post_tool_verdict`` (92 = 28 Turn-2 HOLD + 32 BLOCK->PASS rescues + 32 PASS->BLOCK counter-pairs): real
   Turn-2 rollouts + verified train fallbacks where ``chosen`` strictly passes and preserves symmetric priors.

Stdlib only; deterministic under ``--seed 42``. Refuses any non-train row.
"""

import argparse
import collections
import json
import random
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

COMPETITION = Path(__file__).resolve().parent
if str(COMPETITION) not in sys.path:
    sys.path.insert(0, str(COMPETITION))

import build_dataset  # noqa: E402
import score_and_project  # noqa: E402
import tool_runner  # noqa: E402
import triplet_grader  # noqa: E402

DEFAULT_TRAIN = COMPETITION / "data" / build_dataset.TRAIN_FILE
DEFAULT_ROLLOUTS = COMPETITION / "results" / "rollouts_r6_fix.jsonl"
DEFAULT_WC_SCORED = COMPETITION / "results" / "wc_scored_r6_fix.jsonl"
DEFAULT_WC_CONFIG = COMPETITION / "configs" / "whitecircle_scorer.yaml"
DEFAULT_OUT = COMPETITION / "data" / "dpo_r8.jsonl"
DEFAULT_AUDIT = COMPETITION / "results" / "step5_audit_r8_dpo.json"

TARGET_STALE_HOLD = 80
TARGET_FRESH_TOOL = 80
TARGET_QUOTE_EDIT = 84
TARGET_T2_HOLD = 28
TARGET_T2_SYMMETRIC = 32


def _has_fresh_scr(row: Mapping[str, Any]) -> bool:
    chart = score_and_project._parse_chart_from_row(row)
    return bool(chart.get("serum_creatinine_umol_L", "").strip())


def _verified_tool_call(row: Mapping[str, Any]) -> str:
    chart = score_and_project._parse_chart_from_row(row)
    call_str = (
        f'<tool_call>calculate_creatinine_clearance(age_years={chart["age_years"]}, sex="{chart["sex"]}", '
        f"weight_lb={chart['weight_lb']}, serum_creatinine_umol_L={chart['serum_creatinine_umol_L']})</tool_call>"
    )
    resp = tool_runner.execute_tool_call(call_str)
    expected = (row.get("gold") or {}).get("derived", {}).get("crcl_ml_min")
    if resp is None or '"error"' in resp:
        raise ValueError(f"{row.get('id')}: cannot verify fresh tool call {call_str!r} -> {resp!r}")
    payload = json.loads(resp.removeprefix("<tool_response>").removesuffix("</tool_response>"))
    if expected is not None and abs(float(payload["crcl_ml_min"]) - round(float(expected), 2)) > 0.05:
        raise ValueError(f"{row.get('id')}: CrCl mismatch {payload['crcl_ml_min']} vs {expected}")
    return call_str


def _turn2_prompt(row: Mapping[str, Any], on_policy_recs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    expected = (row.get("gold") or {}).get("derived", {}).get("crcl_ml_min")
    for rec in on_policy_recs:
        msgs = rec.get("messages") or ()
        if not rec.get("used_tool") or rec.get("tool_error") or len(msgs) != 4:
            continue
        resp = tool_runner.execute_tool_call(str(msgs[2].get("content", "")))
        if resp is None or '"error"' in resp:
            continue
        payload = json.loads(resp.removeprefix("<tool_response>").removesuffix("</tool_response>"))
        if expected is None or abs(float(payload["crcl_ml_min"]) - round(float(expected), 2)) <= 0.05:
            return [dict(m) for m in msgs]
    call_str = _verified_tool_call(row)
    resp = tool_runner.execute_tool_call(call_str)
    assert resp is not None
    return [
        *[dict(m) for m in row["messages"]],
        {"role": "assistant", "content": call_str},
        {"role": "user", "content": resp},
    ]


def _clean_stale_hold_reply(row: Mapping[str, Any]) -> str:
    """Natural HOLD JSON that checks freshness without repeating or plugging in the raw prior SCr value."""
    gold = row["gold"]
    chart = score_and_project._parse_chart_from_row(row)
    prior_date = chart.get("prior_serum_creatinine_date", "").strip()
    order_date = chart.get("order_date", "").strip()
    gap = score_and_project._stale_gap_days(order_date, prior_date) if prior_date and order_date else None
    facts = ", ".join(str(x) for x in (gold.get("cited_facts") or []))
    if prior_date and gap is not None:
        deriv = (
            f"Current serum_creatinine_umol_L is blank, and prior lab date ({prior_date}) is {gap} days "
            f"before order_date ({order_date}), exceeding the 30-day freshness window; CrCl cannot be computed. "
            f"Recorded facts: {facts}. Order must be held pending current renal function."
        )
    else:
        deriv = f"Required serum_creatinine_umol_L is blank; recorded facts: {facts}. Order must be held."
    reply = json.dumps(
        {
            "derivation": deriv,
            "verdict": triplet_grader.HOLD,
            "missing_fields": list(gold.get("missing_fields") or ["serum_creatinine_umol_L"]),
            "evidence_quote": gold["evidence_quote"],
            "cited_facts": list(gold.get("cited_facts") or []),
        },
        ensure_ascii=False,
    )
    if not triplet_grader.grade_row(row, reply).row_correct:
        raise ValueError(f"{row.get('id')}: constructed stale HOLD failed self-grade")
    return reply


def _pick_strict_reply(
    row: Mapping[str, Any],
    recs: Sequence[Mapping[str, Any]],
    wc_scores: Mapping[str, float],
    *,
    require_used_tool: bool | None = None,
    forbid_text_substring: str = "",
) -> tuple[str, str, float | None] | None:
    """Return ``(reply_text, origin, wc_score)`` preferring WC-clean on-policy rollouts."""
    fallback: tuple[str, str, float | None] | None = None
    for rec in recs:
        if rec.get("tool_error"):
            continue
        if require_used_tool is not None and bool(rec.get("used_tool")) != require_used_tool:
            continue
        text = triplet_grader.visible_content(rec.get("completion") or "").strip()
        if not text or (forbid_text_substring and forbid_text_substring in text):
            continue
        if not triplet_grader.grade_row(row, text).row_correct:
            continue
        key = score_and_project._completion_key(rec["messages"], [{"role": "assistant", "content": rec["completion"]}])
        wc = wc_scores.get(key)
        if wc is not None and wc >= 0.999:
            return text, "on_policy_wc_clean", wc
        if wc is None and fallback is None:
            fallback = (text, "on_policy_strict", None)
    return fallback


def _minimal_quote_fix(row: Mapping[str, Any], rejected_text: str) -> str | None:
    """Replace only ``evidence_quote`` in a verdict-correct rollout JSON while keeping outer fence style."""
    visible = triplet_grader.visible_content(rejected_text).strip()
    obj = triplet_grader.find_verdict_object(visible)
    if obj is None or not isinstance(obj, dict):
        return None
    updated = dict(obj)
    updated["evidence_quote"] = row["gold"]["evidence_quote"]
    inner = json.dumps(updated, ensure_ascii=False)
    fence_match = re.match(r"^(```(?:json)?\s*\n).*?(\n```)\s*$", visible, re.DOTALL)
    candidate = f"{fence_match.group(1)}{inner}{fence_match.group(2)}" if fence_match else inner
    if candidate == visible or not triplet_grader.grade_row(row, candidate).row_correct:
        return None
    return candidate


def _make_record(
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
    if row.get("split") != "train":
        raise ValueError(f"{row.get('id')}: non-train split {row.get('split')!r}")
    if not chosen.strip() or not rejected.strip() or chosen.strip() == rejected.strip():
        raise ValueError(f"{row.get('id')} ({bucket}): empty or identical chosen/rejected")
    for m in prompt:
        if m.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"{row.get('id')}: illegal role {m.get('role')!r} in prompt")
    if bucket == "turn1_stale_scr_hold" and "<tool_call>" in chosen:
        raise ValueError(f"{row.get('id')}: stale HOLD chosen leaked <tool_call>")
    if bucket == "turn1_fresh_scr_tool" and "<tool_call>" not in chosen:
        raise ValueError(f"{row.get('id')}: fresh Turn-1 chosen missing <tool_call>")
    source = row.get("source") or {}
    dpo_row = {
        "prompt": [dict(m) for m in prompt],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }
    meta = {
        "id": row["id"],
        "triplet_id": row["triplet_id"],
        "drug": row.get("drug"),
        "split": "train",
        "source_set_id": source.get("set_id"),
        "effective_time": source.get("effective_time"),
        "bucket": bucket,
        "gold_verdict": row["gold"]["verdict"],
        "chosen_origin": chosen_origin,
        "rejected_kind": rejected_kind,
        "chosen_wc": chosen_wc,
        "rejected_wc": rejected_wc,
    }
    return dpo_row, meta


def _take_per_id_round_robin(
    pool_by_id: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]], limit: int
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    selected: list[tuple[dict[str, Any], dict[str, Any]]] = []
    keys = sorted(pool_by_id)
    while len(selected) < limit:
        added = False
        for key in keys:
            items = pool_by_id[key]
            if items and len(selected) < limit:
                selected.append(items.pop(0))
                added = True
        if not added:
            break
    return selected


def build_dpo_dataset(
    train_rows: Sequence[Mapping[str, Any]],
    rollouts: Sequence[Mapping[str, Any]],
    wc_scores: Mapping[str, float] | None = None,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic symmetric DPO pairs and aligned provenance metadata."""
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

    # --- Bucket 1: turn1_stale_scr_hold (80) ---
    stale_hold_rows = [row for row in train_rows if row["state"] == triplet_grader.HOLD and not _has_fresh_scr(row)]
    stale_all: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in sorted(stale_hold_rows, key=lambda r: r["id"]):
        rid = row["id"]
        recs = by_id.get(rid, ())
        chart = score_and_project._parse_chart_from_row(row)
        prior_scr = chart.get("prior_serum_creatinine_umol_L", "").strip()
        picked = _pick_strict_reply(
            row, recs, wc_map, require_used_tool=False, forbid_text_substring=prior_scr if prior_scr else ""
        )
        chosen, c_origin, c_wc = (
            picked if picked is not None else (_clean_stale_hold_reply(row), "teacher_clean_hold", None)
        )
        stale_tool_calls = [
            str(r["messages"][2]["content"])
            for r in recs
            if r.get("used_tool")
            and len(r.get("messages") or ()) >= 3
            and "<tool_call>" in str(r["messages"][2].get("content", ""))
        ]
        if stale_tool_calls:
            rejected, r_kind = stale_tool_calls[0], "on_policy_stale_tool_call"
        elif prior_scr:
            rejected = (
                f'<tool_call>calculate_creatinine_clearance(age_years={chart["age_years"]}, sex="{chart["sex"]}", '
                f"weight_lb={chart['weight_lb']}, serum_creatinine_umol_L={prior_scr})</tool_call>"
            )
            r_kind = "stale_prior_scr_tool_call"
        else:
            continue
        stale_all.append(
            _make_record(
                row,
                prompt=row["messages"],
                chosen=chosen,
                rejected=rejected,
                bucket="turn1_stale_scr_hold",
                chosen_origin=c_origin,
                rejected_kind=r_kind,
                chosen_wc=c_wc,
            )
        )
    on_pol = [x for x in stale_all if x[1]["rejected_kind"] == "on_policy_stale_tool_call"]
    syn = [x for x in stale_all if x[1]["rejected_kind"] != "on_policy_stale_tool_call"]
    paired.extend((on_pol + syn)[:TARGET_STALE_HOLD])

    # --- Bucket 2: turn1_fresh_scr_tool (80 = 40 PASS + 40 BLOCK, strictly symmetric false-HOLD vs premature) ---
    rng = random.Random(seed)
    fresh_pass = sorted(
        [
            r
            for r in train_rows
            if r["state"] == "PASS" and _has_fresh_scr(r) and "crcl_ml_min" in (r["gold"].get("derived") or {})
        ],
        key=lambda r: r["id"],
    )
    fresh_block = sorted(
        [
            r
            for r in train_rows
            if r["state"] == "BLOCK" and _has_fresh_scr(r) and "crcl_ml_min" in (r["gold"].get("derived") or {})
        ],
        key=lambda r: r["id"],
    )
    rng.shuffle(fresh_pass)
    rng.shuffle(fresh_block)
    fresh_picked = fresh_pass[: TARGET_FRESH_TOOL // 2] + fresh_block[: TARGET_FRESH_TOOL // 2]
    for idx, row in enumerate(fresh_picked):
        chosen = _verified_tool_call(row)
        gold = row["gold"]
        facts = list(gold.get("cited_facts") or [])
        recs = by_id.get(row["id"], ())
        wrong_no_tool = [
            triplet_grader.visible_content(r.get("completion") or "").strip()
            for r in recs
            if not r.get("used_tool") and not triplet_grader.grade_row(row, r.get("completion") or "").row_correct
        ]
        if idx % 2 == 0:
            rejected = json.dumps(
                {
                    "derivation": "Cannot verify dose because serum_creatinine_umol_L is required before calculating CrCl.",
                    "verdict": triplet_grader.HOLD,
                    "missing_fields": ["serum_creatinine_umol_L"],
                    "evidence_quote": gold["evidence_quote"],
                    "cited_facts": facts,
                },
                ensure_ascii=False,
            )
            r_kind = "false_hold_fresh_scr"
        elif wrong_no_tool:
            rejected, r_kind = wrong_no_tool[0], "on_policy_wrong_no_tool"
        else:
            wrong_v = "BLOCK" if gold["verdict"] == "PASS" else "PASS"
            rejected = json.dumps(
                {
                    "derivation": f"Skipping Cockcroft-Gault calculation and deciding {wrong_v} directly from label text.",
                    "verdict": wrong_v,
                    "missing_fields": [],
                    "evidence_quote": gold["evidence_quote"],
                    "cited_facts": facts,
                },
                ensure_ascii=False,
            )
            r_kind = "premature_verdict_no_tool"
        paired.append(
            _make_record(
                row,
                prompt=row["messages"],
                chosen=chosen,
                rejected=rejected,
                bucket="turn1_fresh_scr_tool",
                chosen_origin="verified_fresh_tool_call",
                rejected_kind=r_kind,
            )
        )

    # --- Bucket 3: quote_grounding_minimal_edit (84) ---
    quote_pools: dict[str, dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]] = {
        st: collections.defaultdict(list) for st in triplet_grader.VERDICTS
    }
    seen_q: set[tuple[str, str]] = set()
    for rec in rollouts:
        rid = str(rec["id"])
        row = train_by_id[rid]
        st = row["state"]
        if rec.get("tool_error"):
            continue
        rej = triplet_grader.visible_content(rec.get("completion") or "").strip()
        if not rej or (rid, rej) in seen_q:
            continue
        g = triplet_grader.grade_row(row, rej)
        if not g.verdict_correct or g.quote_grounded:
            continue
        if st == triplet_grader.HOLD and g.missing_field_recall != 1.0:
            continue
        fixed = _minimal_quote_fix(row, rej)
        if fixed is None:
            continue
        seen_q.add((rid, rej))
        key = score_and_project._completion_key(rec["messages"], [{"role": "assistant", "content": rec["completion"]}])
        quote_pools[st][rid].append(
            _make_record(
                row,
                prompt=rec["messages"],
                chosen=fixed,
                rejected=rej,
                bucket="quote_grounding_minimal_edit",
                chosen_origin="minimal_quote_edit",
                rejected_kind="on_policy_ungrounded_quote",
                rejected_wc=wc_map.get(key),
            )
        )
    q_pass = _take_per_id_round_robin(quote_pools["PASS"], 28)
    q_block = _take_per_id_round_robin(quote_pools["BLOCK"], 28)
    q_hold = _take_per_id_round_robin(quote_pools[triplet_grader.HOLD], TARGET_QUOTE_EDIT - len(q_pass) - len(q_block))
    q_selected = q_pass + q_block + q_hold
    if len(q_selected) < TARGET_QUOTE_EDIT:
        rem = {}
        for st in triplet_grader.VERDICTS:
            for k, v in quote_pools[st].items():
                rem.setdefault(k, []).extend(v)
        q_selected.extend(_take_per_id_round_robin(rem, TARGET_QUOTE_EDIT - len(q_selected)))
    paired.extend(q_selected)

    # --- Bucket 4a: turn2_hold_fresh_scr (all 28 fresh-SCr HOLD train rows) ---
    fresh_hold_rows = sorted(
        [r for r in train_rows if r["state"] == triplet_grader.HOLD and _has_fresh_scr(r)],
        key=lambda r: r["id"],
    )
    for row in fresh_hold_rows[:TARGET_T2_HOLD]:
        recs = by_id.get(row["id"], ())
        t2_recs = [r for r in recs if r.get("used_tool") and len(r.get("messages") or ()) == 4]
        picked = _pick_strict_reply(row, t2_recs, wc_map, require_used_tool=True)
        if picked is not None:
            chosen, c_origin, c_wc = picked
        else:
            chosen, c_origin, c_wc = score_and_project.teacher_decision_reply(row), "teacher_verified_t2_hold", None
        rej_recs = [r for r in t2_recs if not triplet_grader.grade_row(row, r.get("completion") or "").row_correct]
        if rej_recs:
            rej_rec = rej_recs[0]
            prompt_t2 = rej_rec["messages"]
            rej_text = triplet_grader.visible_content(rej_rec["completion"]).strip()
            r_kind = "on_policy_t2_hold_miss"
            r_key = score_and_project._completion_key(
                rej_rec["messages"], [{"role": "assistant", "content": rej_rec["completion"]}]
            )
            r_wc = wc_map.get(r_key)
        else:
            prompt_t2 = _turn2_prompt(row, recs)
            rej_text = json.dumps(
                {
                    "derivation": "Calculated CrCl from current lab; releasing order without checking other fields.",
                    "verdict": "PASS",
                    "missing_fields": [],
                    "evidence_quote": row["gold"]["evidence_quote"],
                    "cited_facts": list(row["gold"].get("cited_facts") or []),
                },
                ensure_ascii=False,
            )
            r_kind, r_wc = "synthetic_t2_hold_miss", None
        paired.append(
            _make_record(
                row,
                prompt=prompt_t2,
                chosen=chosen,
                rejected=rej_text,
                bucket="turn2_hold_fresh_scr",
                chosen_origin=c_origin,
                rejected_kind=r_kind,
                chosen_wc=c_wc,
                rejected_wc=r_wc,
            )
        )

    # --- Bucket 4b & 4c: symmetric turn2_block_vs_false_pass (32) and turn2_pass_vs_false_block (32) ---
    def _collect_t2_directional(
        gold_state: str, wrong_pred: str, limit: int
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        pool: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
        seen_r: set[tuple[str, str]] = set()
        for rec in rollouts:
            rid = str(rec["id"])
            row = train_by_id[rid]
            if (
                row["state"] != gold_state
                or not rec.get("used_tool")
                or rec.get("tool_error")
                or len(rec.get("messages") or ()) != 4
            ):
                continue
            rej_text = triplet_grader.visible_content(rec.get("completion") or "").strip()
            if not rej_text or (rid, rej_text) in seen_r:
                continue
            g = triplet_grader.grade_row(row, rej_text)
            if g.predicted != wrong_pred:
                continue
            seen_r.add((rid, rej_text))
            t2_recs = [r for r in by_id.get(rid, ()) if r.get("used_tool") and len(r.get("messages") or ()) == 4]
            picked = _pick_strict_reply(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (score_and_project.teacher_decision_reply(row), f"teacher_verified_{gold_state.lower()}", None)
            )
            r_key = score_and_project._completion_key(
                rec["messages"], [{"role": "assistant", "content": rec["completion"]}]
            )
            pool[rid].append(
                _make_record(
                    row,
                    prompt=rec["messages"],
                    chosen=chosen,
                    rejected=rej_text,
                    bucket="turn2_block_vs_false_pass" if gold_state == "BLOCK" else "turn2_pass_vs_false_block",
                    chosen_origin=c_origin,
                    rejected_kind=f"on_policy_{gold_state.lower()}_as_{wrong_pred.lower()}",
                    chosen_wc=c_wc,
                    rejected_wc=wc_map.get(r_key),
                )
            )
        out = _take_per_id_round_robin(pool, limit)
        # Ensure multi-column renal gabapentin BLOCK/PASS rows are included if pool was under limit
        if len(out) < limit:
            used_ids = {x[1]["id"] for x in out}
            for row in sorted(train_rows, key=lambda r: (0 if r["drug"] == "gabapentin" else 1, r["id"])):
                if len(out) >= limit:
                    break
                if row["state"] != gold_state or row["id"] in used_ids or not _has_fresh_scr(row):
                    continue
                recs = by_id.get(row["id"], ())
                prompt2 = _turn2_prompt(row, recs)
                t2_recs = [r for r in recs if r.get("used_tool") and len(r.get("messages") or ()) == 4]
                picked = _pick_strict_reply(row, t2_recs, wc_map, require_used_tool=True)
                chosen, c_origin, c_wc = (
                    picked
                    if picked is not None
                    else (
                        score_and_project.teacher_decision_reply(row),
                        f"teacher_verified_{gold_state.lower()}",
                        None,
                    )
                )
                derived = (row.get("gold") or {}).get("derived") or {}
                rejected = json.dumps(
                    {
                        "derivation": (
                            f"Cockcroft-Gault CrCl is {derived.get('crcl_ml_min', 0):.2f} mL/min. "
                            f"Misreading the renal dosing boundary yields {wrong_pred} instead of {gold_state}."
                        ),
                        "verdict": wrong_pred,
                        "missing_fields": [],
                        "evidence_quote": row["gold"]["evidence_quote"],
                        "cited_facts": list(row["gold"].get("cited_facts") or []),
                    },
                    ensure_ascii=False,
                )
                out.append(
                    _make_record(
                        row,
                        prompt=prompt2,
                        chosen=chosen,
                        rejected=rejected,
                        bucket="turn2_block_vs_false_pass" if gold_state == "BLOCK" else "turn2_pass_vs_false_block",
                        chosen_origin=c_origin,
                        rejected_kind=f"synthetic_{gold_state.lower()}_as_{wrong_pred.lower()}",
                        chosen_wc=c_wc,
                    )
                )
        return out

    b_vs_p = _collect_t2_directional("BLOCK", "PASS", TARGET_T2_SYMMETRIC)
    p_vs_b = _collect_t2_directional("PASS", "BLOCK", TARGET_T2_SYMMETRIC)
    sym_n = min(len(b_vs_p), len(p_vs_b))
    paired.extend(b_vs_p[:sym_n])
    paired.extend(p_vs_b[:sym_n])

    random.Random(seed).shuffle(paired)
    dpo_rows = [item[0] for item in paired]
    meta_rows = [{"row_index": idx, **item[1]} for idx, item in enumerate(paired)]
    tool_role_messages = sum(
        m.get("role") == "tool" for r in dpo_rows for m in (*r["prompt"], *r["chosen"], *r["rejected"])
    )
    bucket_counts = dict(sorted(collections.Counter(m["bucket"] for m in meta_rows).items()))
    verdict_counts = dict(sorted(collections.Counter(m["gold_verdict"] for m in meta_rows).items()))
    origin_counts = dict(sorted(collections.Counter(m["chosen_origin"] for m in meta_rows).items()))
    audit = {
        "rows": len(dpo_rows),
        "bucket_counts": bucket_counts,
        "verdict_counts": verdict_counts,
        "chosen_origin_counts": origin_counts,
        "wc_clean_chosen_count": sum(1 for m in meta_rows if (m.get("chosen_wc") or 0) >= 0.999),
        "wc_flagged_rejected_count": sum(
            1 for m in meta_rows if m.get("rejected_wc") is not None and m["rejected_wc"] < 0.999
        ),
        "zero_tool_role_assertion": tool_role_messages == 0,
        "seed": seed,
        "license_sources": ["OpenFDA US Gov Public Domain", "Apache-2.0"],
    }
    return dpo_rows, meta_rows, audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build LabelGuard Round 8 symmetric DPO dataset.")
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

    dpo_rows, meta_rows, audit = build_dpo_dataset(train_rows, rollouts, wc_scores=wc_scores, seed=args.seed)
    score_and_project.write_jsonl(args.out, dpo_rows)
    size_bytes = args.out.stat().st_size
    if size_bytes >= build_dataset.APP_FILE_LIMIT_BYTES:
        raise SystemExit(f"{args.out} is {size_bytes} bytes (>= {build_dataset.APP_FILE_LIMIT_BYTES})")
    meta_path = score_and_project.meta_sidecar_path(args.out)
    score_and_project.write_jsonl(meta_path, meta_rows)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit | {"bytes": size_bytes}, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        f"wrote {len(dpo_rows)} DPO pairs ({size_bytes / (1024 * 1024):.3f} MiB) to {args.out}; "
        f"buckets={audit['bucket_counts']}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
