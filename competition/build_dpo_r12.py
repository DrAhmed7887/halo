"""Builds ``competition/data/dpo_r12.jsonl``: Round 9's exact data distribution with Round 11's prefix/quote hygiene.

Combines:
- 100% of Round 9's high-signal real on-policy distribution (372 pairs = [72, 72, 108, 48, 36, 36], preserving all
  40 ``on_policy_stale_tool_call`` + all 25 ``on_policy_two_key_hold`` pairs and 108/108 real on-policy
  ``table_contiguous_quote_contrast`` pairs with zero synthetic table traps).
- 100% of Round 11's prefix/fence/quote hygiene: bare ``{"derivation": ...}`` on HOLD, fenced ```` ```json ````
  on PASS/BLOCK, identical outer formatting between ``chosen`` and 5-key ``rejected`` (0 bare ``{"derivation":``
  penalties), 61 bare 2-key HOLD rejections, and zero ``|``, ``...``, or ``\\uXXXX`` escapes in any non-tool ``chosen``.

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
import build_dpo_r11  # noqa: E402
import score_and_project  # noqa: E402
import triplet_grader  # noqa: E402

DEFAULT_TRAIN = COMPETITION / "data" / build_dataset.TRAIN_FILE
DEFAULT_ROLLOUTS = COMPETITION / "results" / "rollouts_r6_fix.jsonl"
DEFAULT_WC_SCORED = COMPETITION / "results" / "wc_scored_r6_fix.jsonl"
DEFAULT_WC_CONFIG = COMPETITION / "configs" / "whitecircle_scorer.yaml"
DEFAULT_OUT = COMPETITION / "data" / "dpo_r12.jsonl"
DEFAULT_AUDIT = COMPETITION / "results" / "step5_audit_r12_dpo.json"

TARGET_STALE_HOLD = 72
TARGET_FRESH_TOOL = 72
TARGET_QUOTE_CONTRAST = 108
TARGET_T2_HOLD = 48
TARGET_T2_SYMMETRIC = 36

FENCE_PREFIX = build_dpo_r11.FENCE_PREFIX
BARE_PREFIX = build_dpo_r11.BARE_PREFIX
TWO_KEY_PREFIX = build_dpo_r11.TWO_KEY_PREFIX
REQUIRED_ORDER = build_dpo_r11.REQUIRED_ORDER


def format_five_key(
    obj: Mapping[str, Any],
    *,
    fenced: bool,
    quote_override: str | None = None,
    deriv_override: str | None = None,
) -> str | None:
    """Serialize ``obj`` in exact 5-key order with optional ``deriv_override`` / ``quote_override``."""
    if not isinstance(obj, Mapping) or "derivation" not in obj:
        return None
    deriv = str(deriv_override if deriv_override is not None else (obj.get("derivation") or "")).strip()
    quote = str(quote_override if quote_override is not None else (obj.get("evidence_quote") or "")).strip()
    ordered = {
        "derivation": deriv,
        "verdict": obj.get("verdict"),
        "missing_fields": list(obj.get("missing_fields") or []),
        "evidence_quote": quote,
        "cited_facts": list(obj.get("cited_facts") or []),
    }
    raw = json.dumps(ordered, ensure_ascii=False)
    return f"```json\n{raw}\n```" if fenced else raw


def _anchored_contiguous_edit_state(row: Mapping[str, Any], rej_obj: Mapping[str, Any]) -> str | None:
    """Upgrade an ungrounded 5-key rollout to a clean state-faithful contiguous quote contrast."""
    deriv = str(rej_obj.get("derivation") or "").strip()
    if len(deriv) < 30:
        return None
    gold_quote = row["gold"]["evidence_quote"]
    anchored_deriv = f'{deriv} Exact contiguous label span (without skipping table columns): "{gold_quote}".'
    fenced = build_dpo_r11.is_fenced_state(row)
    candidate = format_five_key(rej_obj, fenced=fenced, quote_override=gold_quote, deriv_override=anchored_deriv)
    if candidate is None or not build_dpo_r11.has_clean_state_five_keys(row, candidate):
        return None
    return candidate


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
    elif not build_dpo_r11.has_clean_state_five_keys(row, chosen):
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


def build_dpo_r12_dataset(
    train_rows: Sequence[Mapping[str, Any]],
    rollouts: Sequence[Mapping[str, Any]],
    wc_scores: Mapping[str, float] | None = None,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic Round 12 dataset: R9 distribution + R11 prefix/quote hygiene."""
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

    # --- Bucket 1: turn1_stale_scr_hold (72 = all 25 real 2-key HOLDs + all 40 real stale tools + 7 syn tools) ---
    def _chosen_stale_hold(row: Mapping[str, Any]) -> tuple[str, str, float | None]:
        recs = by_id.get(row["id"], ())
        chart = score_and_project._parse_chart_from_row(row)
        prior_scr = chart.get("prior_serum_creatinine_umol_L", "").strip()
        picked = build_dpo_r11._pick_clean_state_strict(
            row, recs, wc_map, require_used_tool=False, forbid_text_substring=prior_scr if prior_scr else ""
        )
        if picked is not None:
            return picked
        return (
            build_dpo_r11._clean_teacher_reply(row, build_dpo_r8._clean_stale_hold_reply(row)),
            "teacher_clean_hold",
            None,
        )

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
        chosen, c_origin, c_wc = _chosen_stale_hold(row)
        r_kind = (
            "on_policy_stale_tool_call"
            if "<tool_call>" in rej or "calculate_creatinine_clearance" in rej
            else "on_policy_two_key_hold"
        )
        bucket1.append(
            _verified_make_record(
                row,
                prompt=rec["messages"],
                chosen=chosen,
                rejected=rej,
                bucket="turn1_stale_scr_hold",
                chosen_origin=c_origin,
                rejected_kind=r_kind,
                chosen_wc=c_wc,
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
        chosen, c_origin, c_wc = _chosen_stale_hold(row)
        stale_calls = [
            str(r["messages"][2]["content"])
            for r in recs
            if r.get("used_tool")
            and len(r.get("messages") or ()) >= 3
            and "<tool_call>" in str(r["messages"][2].get("content", ""))
        ]
        if stale_calls:
            on_pol_stale.append(
                _verified_make_record(
                    row,
                    prompt=row["messages"],
                    chosen=chosen,
                    rejected=stale_calls[0],
                    bucket="turn1_stale_scr_hold",
                    chosen_origin=c_origin,
                    rejected_kind="on_policy_stale_tool_call",
                    chosen_wc=c_wc,
                )
            )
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

    # --- Bucket 2: turn1_fresh_scr_tool (72 = 36 PASS + 36 BLOCK; 36 bare 2-key HOLD + 36 FENCED premature) ---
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
    fresh_picked = fresh_pass[:half_tool] + fresh_block[:half_tool]
    for idx, row in enumerate(fresh_picked):
        chosen = build_dpo_r8._verified_tool_call(row)
        gold = row["gold"]
        facts = list(gold.get("cited_facts") or [])
        recs = by_id.get(row["id"], ())
        wrong_no_tool_fenced: list[str] = []
        for r in recs:
            if r.get("used_tool") or triplet_grader.grade_row(row, r.get("completion") or "").row_correct:
                continue
            vis = triplet_grader.visible_content(r.get("completion") or "").strip()
            obj = triplet_grader.find_verdict_object(vis)
            if isinstance(obj, dict) and next(iter(obj.keys()), None) == "derivation":
                fenced = format_five_key(obj, fenced=True)
                if fenced is not None:
                    wrong_no_tool_fenced.append(fenced)
        if idx % 2 == 0:
            rejected = json.dumps(
                {"verdict": triplet_grader.HOLD, "missing_fields": ["serum_creatinine_umol_L"]},
                ensure_ascii=False,
            )
            r_kind = "false_two_key_hold_fresh_scr"
        elif wrong_no_tool_fenced:
            rejected, r_kind = wrong_no_tool_fenced[0], "on_policy_wrong_fenced_no_tool"
        else:
            wrong_v = "BLOCK" if gold["verdict"] == "PASS" else "PASS"
            rejected = (
                format_five_key(
                    {
                        "derivation": (
                            f"Skipping Cockcroft-Gault calculation and deciding {wrong_v} directly from label text."
                        ),
                        "verdict": wrong_v,
                        "missing_fields": [],
                        "evidence_quote": gold["evidence_quote"],
                        "cited_facts": facts,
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

    # --- Bucket 3: table_contiguous_quote_contrast (108 real on-policy pairs, zero synthetic traps) ---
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
        vis = triplet_grader.visible_content(rec.get("completion") or "").strip()
        if not vis:
            continue
        g = triplet_grader.grade_row(row, vis)
        if not g.verdict_correct or g.quote_grounded:
            continue
        if row["state"] == triplet_grader.HOLD and g.missing_field_recall != 1.0:
            continue
        rej_obj = triplet_grader.find_verdict_object(vis) or {}
        if next(iter(rej_obj.keys()), None) != "derivation" or len(str(rej_obj.get("derivation") or "")) < 30:
            continue
        rej_quote = str(rej_obj.get("evidence_quote") or "")
        gold_quote = row["gold"]["evidence_quote"]
        if "|" not in rej_quote and "..." not in rej_quote and len(rej_quote) > len(gold_quote) + 25:
            continue
        fenced = build_dpo_r11.is_fenced_state(row)
        rej = format_five_key(rej_obj, fenced=fenced)
        if rej is None or "\\u" in rej or (rid, rej) in seen_q:
            continue

        same_turn_recs = [r for r in by_id.get(rid, ()) if bool(r.get("used_tool")) == bool(rec.get("used_tool"))]
        sibling = build_dpo_r11._pick_clean_state_strict(row, same_turn_recs, wc_map)
        if sibling is not None and sibling[0] != rej:
            chosen, c_origin_base, c_wc = sibling
            c_origin = f"sibling_{c_origin_base}"
        else:
            edited = _anchored_contiguous_edit_state(row, rej_obj)
            if edited is None or edited == rej:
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
    paired.extend(q_selected[:TARGET_QUOTE_CONTRAST])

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
            picked = build_dpo_r11._pick_clean_state_strict(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (
                    build_dpo_r11._clean_teacher_reply(row, score_and_project.teacher_decision_reply(row)),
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

    # --- Buckets 5 & 6: symmetric turn2_block_vs_false_pass (36) & turn2_pass_vs_false_block (36) ---
    def _collect_t2_directional_r12(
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
            picked = build_dpo_r11._pick_clean_state_strict(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (
                    build_dpo_r11._clean_teacher_reply(row, score_and_project.teacher_decision_reply(row)),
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
                                f"Misreading the Table 2 renal dosing boundary yields {wrong_pred} not {gold_state}."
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
            picked = build_dpo_r11._pick_clean_state_strict(row, t2_recs, wc_map, require_used_tool=True)
            chosen, c_origin, c_wc = (
                picked
                if picked is not None
                else (
                    build_dpo_r11._clean_teacher_reply(row, score_and_project.teacher_decision_reply(row)),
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

    b_vs_p = _collect_t2_directional_r12("BLOCK", "PASS", TARGET_T2_SYMMETRIC)
    p_vs_b = _collect_t2_directional_r12("PASS", "BLOCK", TARGET_T2_SYMMETRIC)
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
    parser = argparse.ArgumentParser(description="Build LabelGuard Round 12 DPO dataset.")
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

    dpo_rows, meta_rows, audit = build_dpo_r12_dataset(train_rows, rollouts, wc_scores=wc_scores, seed=args.seed)
    score_and_project.write_jsonl(args.out, dpo_rows)
    size_bytes = args.out.stat().st_size
    if size_bytes >= build_dataset.APP_FILE_LIMIT_BYTES:
        raise SystemExit(f"{args.out} is {size_bytes} bytes (>= {build_dataset.APP_FILE_LIMIT_BYTES})")
    meta_path = score_and_project.meta_sidecar_path(args.out)
    score_and_project.write_jsonl(meta_path, meta_rows)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit | {"bytes": size_bytes}, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        f"wrote {len(dpo_rows)} DPO R12 pairs ({size_bytes / (1024 * 1024):.3f} MiB) to {args.out}; "
        f"buckets={audit['bucket_counts']}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
