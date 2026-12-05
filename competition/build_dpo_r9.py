"""Builds ``competition/data/dpo_r9.jsonl``: 5-key strict, table-quote anchored DPO pairs over ``split == 'train'``.

Fixes all three remaining ``--backend hf`` failure modes from ``r8_dpo``:
1. Eliminates 2-key/truncated ``HOLD``s by enforcing 5-key ``{"derivation": ..., ...}`` on every non-tool ``chosen``
   and explicitly rejecting all 9 real 2-key ``HOLD`` rollouts from ``rollouts_r6_fix.jsonl``.
2. Replaces short-quote-favoring minimal edits with full-strength contiguous table-row contrasts (108 pairs).
3. Scales up Turn-2 fresh-SCr ``HOLD`` (48 pairs, prioritizing ``active_bleeding``) and all ``16`` multi-column
   ``gabapentin`` ``BLOCK`` vs ``PASS`` contrasts (36:36 symmetric Turn-2).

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
import build_dpo_r8  # noqa: E402
import score_and_project  # noqa: E402
import triplet_grader  # noqa: E402

DEFAULT_TRAIN = COMPETITION / "data" / build_dataset.TRAIN_FILE
DEFAULT_ROLLOUTS = COMPETITION / "results" / "rollouts_r6_fix.jsonl"
DEFAULT_WC_SCORED = COMPETITION / "results" / "wc_scored_r6_fix.jsonl"
DEFAULT_WC_CONFIG = COMPETITION / "configs" / "whitecircle_scorer.yaml"
DEFAULT_OUT = COMPETITION / "data" / "dpo_r9.jsonl"
DEFAULT_AUDIT = COMPETITION / "results" / "step5_audit_r9_dpo.json"

TARGET_STALE_HOLD = 72
TARGET_FRESH_TOOL = 72
TARGET_QUOTE_CONTRAST = 108
TARGET_T2_HOLD = 48
TARGET_T2_SYMMETRIC = 36

REQUIRED_KEYS = frozenset({"derivation", "verdict", "missing_fields", "evidence_quote", "cited_facts"})


def has_strict_five_keys(row: Mapping[str, Any], text: str) -> bool:
    """True when ``text`` parses cleanly, starts with a substantive ``derivation`` (>= 40 chars), and strictly passes."""
    visible = triplet_grader.visible_content(text).strip()
    obj = triplet_grader.find_verdict_object(visible)
    if not isinstance(obj, dict) or not obj:
        return False
    if next(iter(obj.keys())) != "derivation":
        return False
    if not REQUIRED_KEYS.issubset(obj.keys()):
        return False
    if not isinstance(obj.get("derivation"), str) or len(obj["derivation"].strip()) < 40:
        return False
    return triplet_grader.grade_row(row, visible).row_correct


def _pick_five_key_strict_reply(
    row: Mapping[str, Any],
    recs: Sequence[Mapping[str, Any]],
    wc_scores: Mapping[str, float],
    *,
    require_used_tool: bool | None = None,
    forbid_text_substring: str = "",
) -> tuple[str, str, float | None] | None:
    """Prefer WC-clean on-policy rollout matching all 5 keys starting with ``derivation``."""
    fallback: tuple[str, str, float | None] | None = None
    for rec in recs:
        if rec.get("tool_error"):
            continue
        if require_used_tool is not None and bool(rec.get("used_tool")) != require_used_tool:
            continue
        text = triplet_grader.visible_content(rec.get("completion") or "").strip()
        if not text or (forbid_text_substring and forbid_text_substring in text):
            continue
        if not has_strict_five_keys(row, text):
            continue
        key = score_and_project._completion_key(rec["messages"], [{"role": "assistant", "content": rec["completion"]}])
        wc = wc_scores.get(key)
        if wc is not None and wc >= 0.999:
            return text, "on_policy_wc_clean", wc
        if wc is None and fallback is None:
            fallback = (text, "on_policy_strict", None)
    return fallback


def _canonical_five_key_json(obj: Mapping[str, Any], row: Mapping[str, Any], derivation_text: str) -> str:
    gold = row["gold"]
    ordered = {
        "derivation": derivation_text.strip(),
        "verdict": obj.get("verdict", gold["verdict"]),
        "missing_fields": obj.get("missing_fields", list(gold.get("missing_fields") or [])),
        "evidence_quote": gold["evidence_quote"],
        "cited_facts": obj.get("cited_facts", list(gold.get("cited_facts") or [])),
    }
    return json.dumps(ordered, ensure_ascii=False)


def _anchored_contiguous_edit(row: Mapping[str, Any], rejected_text: str) -> str | None:
    """Upgrade a 5-key verdict-correct rollout with ungrounded quote into a multi-token contiguous quote contrast."""
    visible = triplet_grader.visible_content(rejected_text).strip()
    obj = triplet_grader.find_verdict_object(visible)
    if not isinstance(obj, dict) or next(iter(obj.keys()), None) != "derivation":
        return None
    deriv = str(obj.get("derivation") or "").strip()
    if len(deriv) < 30:
        return None
    gold_quote = row["gold"]["evidence_quote"]
    anchored_deriv = f'{deriv} Exact contiguous label span (without skipping table columns): "{gold_quote}".'
    inner = _canonical_five_key_json(obj, row, anchored_deriv)
    fence_match = re.match(r"^(```(?:json)?\s*\n).*?(\n```)\s*$", visible, re.DOTALL)
    candidate = f"{fence_match.group(1)}{inner}{fence_match.group(2)}" if fence_match else inner
    if candidate == visible or not has_strict_five_keys(row, candidate):
        return None
    return candidate


def _elide_table_quote(quote: str) -> str | None:
    """Create a realistic column-skipping flattened-table quote that breaks contiguous substring matching."""
    tokens = quote.split()
    if len(tokens) < 6:
        return None
    elided = f"{' '.join(tokens[:2])} | {' '.join(tokens[-3:])}"
    return elided if elided != quote else None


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
    if bucket != "turn1_fresh_scr_tool" and not has_strict_five_keys(row, chosen):
        raise ValueError(f"{row.get('id')} ({bucket}): chosen failed 5-key strict invariant")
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


def build_dpo_r9_dataset(
    train_rows: Sequence[Mapping[str, Any]],
    rollouts: Sequence[Mapping[str, Any]],
    wc_scores: Mapping[str, float] | None = None,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic Round 9 symmetric 5-key DPO pairs and aligned provenance metadata."""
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

    # --- Bucket 1: turn1_stale_scr_hold (72 = real 2-key HOLDs rejected + stale tool calls rejected) ---
    bucket1: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_two_key: set[tuple[str, str]] = set()
    for rec in rollouts:
        rid = str(rec["id"])
        row = train_by_id[rid]
        if row["state"] != triplet_grader.HOLD or build_dpo_r8._has_fresh_scr(row) or rec.get("used_tool"):
            continue
        rej = triplet_grader.visible_content(rec.get("completion") or "").strip()
        obj = triplet_grader.find_verdict_object(rej) or {}
        if "derivation" in obj or not rej or (rid, rej) in seen_two_key:
            continue
        seen_two_key.add((rid, rej))
        chosen = build_dpo_r8._clean_stale_hold_reply(row)
        bucket1.append(
            _verified_make_record(
                row,
                prompt=rec["messages"],
                chosen=chosen,
                rejected=rej,
                bucket="turn1_stale_scr_hold",
                chosen_origin="teacher_clean_hold",
                rejected_kind="on_policy_two_key_hold",
            )
        )
    two_key_ids = {m["id"] for _, m in bucket1}

    stale_hold_rows = sorted(
        [r for r in train_rows if r["state"] == triplet_grader.HOLD and not build_dpo_r8._has_fresh_scr(r)],
        key=lambda r: (0 if r["id"] not in two_key_ids else 1, r["id"]),
    )
    on_pol_stale: list[tuple[dict[str, Any], dict[str, Any]]] = []
    syn_stale: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in stale_hold_rows:
        rid = row["id"]
        recs = by_id.get(rid, ())
        chart = score_and_project._parse_chart_from_row(row)
        prior_scr = chart.get("prior_serum_creatinine_umol_L", "").strip()
        picked = _pick_five_key_strict_reply(
            row, recs, wc_map, require_used_tool=False, forbid_text_substring=prior_scr if prior_scr else ""
        )
        chosen, c_origin, c_wc = (
            picked if picked is not None else (build_dpo_r8._clean_stale_hold_reply(row), "teacher_clean_hold", None)
        )
        stale_calls = [
            str(r["messages"][2]["content"])
            for r in recs
            if r.get("used_tool")
            and len(r.get("messages") or ()) >= 3
            and "<tool_call>" in str(r["messages"][2].get("content", ""))
        ]
        if stale_calls:
            item = _verified_make_record(
                row,
                prompt=row["messages"],
                chosen=chosen,
                rejected=stale_calls[0],
                bucket="turn1_stale_scr_hold",
                chosen_origin=c_origin,
                rejected_kind="on_policy_stale_tool_call",
                chosen_wc=c_wc,
            )
            on_pol_stale.append(item)
        elif prior_scr:
            syn_call = (
                f'<tool_call>calculate_creatinine_clearance(age_years={chart["age_years"]}, sex="{chart["sex"]}", '
                f"weight_lb={chart['weight_lb']}, serum_creatinine_umol_L={prior_scr})</tool_call>"
            )
            syn_stale.append(
                _verified_make_record(
                    row,
                    prompt=row["messages"],
                    chosen=chosen,
                    rejected=syn_call,
                    bucket="turn1_stale_scr_hold",
                    chosen_origin=c_origin,
                    rejected_kind="stale_prior_scr_tool_call",
                    chosen_wc=c_wc,
                )
            )
    bucket1.extend((on_pol_stale + syn_stale)[: TARGET_STALE_HOLD - len(bucket1)])
    paired.extend(bucket1[:TARGET_STALE_HOLD])

    # --- Bucket 2: turn1_fresh_scr_tool (72 = 36 PASS + 36 BLOCK, exact counter-balance) ---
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
    half_tool = min(TARGET_STALE_HOLD // 2, len(fresh_pass), len(fresh_block))
    fresh_picked = fresh_pass[:half_tool] + fresh_block[:half_tool]
    for idx, row in enumerate(fresh_picked):
        chosen = build_dpo_r8._verified_tool_call(row)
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

    # --- Bucket 3: table_contiguous_quote_contrast (108 pairs, zero short-quote inversions, zero 2-key JSONs) ---
    drug_prio = {
        "sotalol hydrochloride": 0,
        "gabapentin": 1,
        "rivaroxaban": 2,
        "oseltamivir phosphate": 3,
        "dabigatran etexilate mesylate": 4,
    }
    quote_pools: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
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
        rej = triplet_grader.visible_content(rec.get("completion") or "").strip()
        if not rej or (rid, rej) in seen_q:
            continue
        g = triplet_grader.grade_row(row, rej)
        if not g.verdict_correct or g.quote_grounded:
            continue
        if row["state"] == triplet_grader.HOLD and g.missing_field_recall != 1.0:
            continue
        rej_obj = triplet_grader.find_verdict_object(rej) or {}
        if next(iter(rej_obj.keys()), None) != "derivation" or len(str(rej_obj.get("derivation") or "")) < 30:
            continue
        rej_quote = str(rej_obj.get("evidence_quote") or "")
        gold_quote = row["gold"]["evidence_quote"]
        # Never train short-quote inversions that punish complete verbatim excerpts.
        if "|" not in rej_quote and "..." not in rej_quote and len(rej_quote) > len(gold_quote) + 25:
            continue
        same_turn_recs = [r for r in by_id.get(rid, ()) if bool(r.get("used_tool")) == bool(rec.get("used_tool"))]
        sibling = _pick_five_key_strict_reply(row, same_turn_recs, wc_map)
        if sibling is not None and sibling[0] != rej:
            chosen, c_origin_base, c_wc = sibling
            c_origin = f"sibling_{c_origin_base}"
        else:
            edited = _anchored_contiguous_edit(row, rej)
            if edited is None:
                continue
            chosen, c_origin, c_wc = edited, "contiguous_span_anchored_edit", None
        seen_q.add((rid, rej))
        r_key = score_and_project._completion_key(
            rec["messages"], [{"role": "assistant", "content": rec["completion"]}]
        )
        quote_pools[rid].append(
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
    q_selected = build_dpo_r8._take_per_id_round_robin(quote_pools, TARGET_QUOTE_CONTRAST)
    if len(q_selected) < TARGET_QUOTE_CONTRAST:
        for row in sorted(
            [r for r in train_rows if r["drug"] in {"gabapentin", "oseltamivir phosphate"}],
            key=lambda r: r["id"],
        ):
            if len(q_selected) >= TARGET_QUOTE_CONTRAST:
                break
            elided = _elide_table_quote(row["gold"]["evidence_quote"])
            if not elided or triplet_grader.is_grounded_quote(elided, row["label_excerpt"]):
                continue
            recs = by_id.get(row["id"], ())
            picked = _pick_five_key_strict_reply(
                row, recs, wc_map, require_used_tool=bool(recs and recs[0].get("used_tool"))
            )
            if picked is not None:
                chosen, c_origin, c_wc = picked
                prompt_q = next(r["messages"] for r in recs if r.get("completion") and chosen in r["completion"])
            else:
                chosen = score_and_project.teacher_decision_reply(row)
                c_origin, c_wc = "teacher_verified_table_quote", None
                prompt_q = (
                    build_dpo_r8._turn2_prompt(row, recs) if build_dpo_r8._has_fresh_scr(row) else row["messages"]
                )
            obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(chosen))
            if not isinstance(obj, dict):
                continue
            rej_obj = dict(obj)
            rej_obj["evidence_quote"] = elided
            rej = json.dumps(rej_obj, ensure_ascii=False)
            q_selected.append(
                _verified_make_record(
                    row,
                    prompt=prompt_q,
                    chosen=chosen,
                    rejected=rej,
                    bucket="table_contiguous_quote_contrast",
                    chosen_origin=c_origin,
                    rejected_kind="column_skipped_table_quote",
                    chosen_wc=c_wc,
                )
            )
    paired.extend(q_selected[:TARGET_QUOTE_CONTRAST])

    # --- Bucket 4: turn2_hold_fresh_scr (48 pairs from fresh-SCr HOLD rows, active_bleeding first) ---
    fresh_hold_rows = sorted(
        [r for r in train_rows if r["state"] == triplet_grader.HOLD and build_dpo_r8._has_fresh_scr(r)],
        key=lambda r: (0 if "active_bleeding" in (r["gold"].get("missing_fields") or ()) else 1, r["id"]),
    )
    t2_hold_pool: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for pass_round in (0, 1):
        for row in fresh_hold_rows:
            if len(t2_hold_pool) >= TARGET_T2_HOLD:
                break
            recs = by_id.get(row["id"], ())
            t2_recs = [r for r in recs if r.get("used_tool") and len(r.get("messages") or ()) == 4]
            picked = _pick_five_key_strict_reply(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (score_and_project.teacher_decision_reply(row), "teacher_verified_t2_hold", None)
            )
            rej_recs = [
                r
                for r in t2_recs
                if not triplet_grader.grade_row(row, r.get("completion") or "").row_correct
                and triplet_grader.visible_content(r.get("completion") or "").strip()
            ]
            # Deduplicate rejected completions per id across pass_round 0 & 1
            seen_rej: list[tuple[Mapping[str, Any], str]] = []
            used_texts: set[str] = set()
            for r in rej_recs:
                txt = triplet_grader.visible_content(r["completion"]).strip()
                if txt not in used_texts:
                    used_texts.add(txt)
                    seen_rej.append((r, txt))
            if len(seen_rej) > pass_round:
                rej_rec, rej_text = seen_rej[pass_round]
                r_key = score_and_project._completion_key(
                    rej_rec["messages"], [{"role": "assistant", "content": rej_rec["completion"]}]
                )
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
                        rejected_wc=wc_map.get(r_key),
                    )
                )
    paired.extend(t2_hold_pool[:TARGET_T2_HOLD])

    # --- Bucket 5 & 6: symmetric turn2_block_vs_false_pass (36) & turn2_pass_vs_false_block (36) ---
    def _collect_t2_directional_r9(
        gold_state: str, wrong_pred: str, limit: int
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        bucket_name = "turn2_block_vs_false_pass" if gold_state == "BLOCK" else "turn2_pass_vs_false_block"
        out: list[tuple[dict[str, Any], dict[str, Any]]] = []
        used_ids: set[str] = set()

        # Pass 1: prioritize ALL 16 gabapentin multi-column renal table rows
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
            picked = _pick_five_key_strict_reply(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (score_and_project.teacher_decision_reply(row), f"teacher_verified_{gold_state.lower()}", None)
            )
            wrong_rollouts = [
                r for r in t2_recs if triplet_grader.grade_row(row, r.get("completion") or "").predicted == wrong_pred
            ]
            if wrong_rollouts:
                rej_rec = wrong_rollouts[0]
                prompt_t2 = rej_rec["messages"]
                rej_text = triplet_grader.visible_content(rej_rec["completion"]).strip()
                r_kind = f"on_policy_{gold_state.lower()}_as_{wrong_pred.lower()}"
                r_key = score_and_project._completion_key(
                    rej_rec["messages"], [{"role": "assistant", "content": rej_rec["completion"]}]
                )
                r_wc = wc_map.get(r_key)
            else:
                prompt_t2 = build_dpo_r8._turn2_prompt(row, recs)
                derived = (row.get("gold") or {}).get("derived") or {}
                rej_text = json.dumps(
                    {
                        "derivation": (
                            f"Cockcroft-Gault CrCl is {derived.get('crcl_ml_min', 0):.2f} mL/min. "
                            f"Misreading the Table 2 renal dosing boundary yields {wrong_pred} instead of {gold_state}."
                        ),
                        "verdict": wrong_pred,
                        "missing_fields": [],
                        "evidence_quote": row["gold"]["evidence_quote"],
                        "cited_facts": list(row["gold"].get("cited_facts") or []),
                    },
                    ensure_ascii=False,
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

        # Pass 2: real Turn-2 directional errors across other drugs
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
            rej_text = triplet_grader.visible_content(rec.get("completion") or "").strip()
            if not rej_text or (rid, rej_text) in seen_r:
                continue
            if triplet_grader.grade_row(row, rej_text).predicted != wrong_pred:
                continue
            seen_r.add((rid, rej_text))
            t2_recs = [r for r in by_id.get(rid, ()) if r.get("used_tool") and len(r.get("messages") or ()) == 4]
            picked = _pick_five_key_strict_reply(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (score_and_project.teacher_decision_reply(row), f"teacher_verified_{gold_state.lower()}", None)
            )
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

    b_vs_p = _collect_t2_directional_r9("BLOCK", "PASS", TARGET_T2_SYMMETRIC)
    p_vs_b = _collect_t2_directional_r9("PASS", "BLOCK", TARGET_T2_SYMMETRIC)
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
        "strict_five_key_non_tool_chosen": True,
        "zero_tool_role_assertion": tool_role_messages == 0,
        "seed": seed,
        "license_sources": ["OpenFDA US Gov Public Domain", "Apache-2.0"],
    }
    return dpo_rows, meta_rows, audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build LabelGuard Round 9 5-key symmetric DPO dataset.")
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

    dpo_rows, meta_rows, audit = build_dpo_r9_dataset(train_rows, rollouts, wc_scores=wc_scores, seed=args.seed)
    score_and_project.write_jsonl(args.out, dpo_rows)
    size_bytes = args.out.stat().st_size
    if size_bytes >= build_dataset.APP_FILE_LIMIT_BYTES:
        raise SystemExit(f"{args.out} is {size_bytes} bytes (>= {build_dataset.APP_FILE_LIMIT_BYTES})")
    meta_path = score_and_project.meta_sidecar_path(args.out)
    score_and_project.write_jsonl(meta_path, meta_rows)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit | {"bytes": size_bytes}, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        f"wrote {len(dpo_rows)} DPO R9 pairs ({size_bytes / (1024 * 1024):.3f} MiB) to {args.out}; "
        f"buckets={audit['bucket_counts']}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
