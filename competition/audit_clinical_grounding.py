"""Clinical grounding audit, exact McNemar test, and triplet-clustered bootstrap CIs for LabelGuard.

Evaluates both official grader metrics (``triplet_grader``) and stricter clinical checks:
1. Rule-specific evidence quote relevance (not merely any >=12-char boilerplate substring in the excerpt).
2. Exact HOLD missing-field set accuracy and over-request rate (extra canonical or unknown fields beyond gold).
3. Per-drug breakdown across all evaluated drugs.
4. Paired Base vs Tuned comparison with exact two-sided McNemar p-value and 10,000-resample triplet bootstrap 95% CI.
5. Multi-seed consistency check across matched seeds (e.g., 42, 43, 44).

Stdlib only (Python >= 3.10).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if sys.version_info < (3, 10):  # noqa: UP036
    sys.stderr.write("LabelGuard requires Python >= 3.10 (Python 3.12 in the Halo image); invoke with python3.12.\n")
    raise SystemExit(2)

COMPETITION = Path(__file__).resolve().parent
if str(COMPETITION) not in sys.path:
    sys.path.insert(0, str(COMPETITION))

import triplet_grader  # noqa: E402

EVAL_RULE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "edoxaban tosylate": ("95", "50", "crcl", "creatinine clearance", "cockcroft", "bleed", "30 mg", "60 mg"),
    "edoxaban": ("95", "50", "crcl", "creatinine clearance", "cockcroft", "bleed", "30 mg", "60 mg"),
    "eplerenone": (
        "potassium",
        "5.5",
        "6.0",
        "30 ml/min",
        "renal",
        "creatinine clearance",
        "25 mg",
        "50 mg",
        "cyp3a",
        "hold",
        "every other day",
    ),
    "valacyclovir hydrochloride": (
        "herpes zoster",
        "30-49",
        "10-29",
        "<10",
        "creatinine clearance",
        "renal",
        "every 8 hours",
        "every 12 hours",
        "every 24 hours",
        "500 mg",
    ),
    "valacyclovir": (
        "herpes zoster",
        "30-49",
        "10-29",
        "<10",
        "creatinine clearance",
        "renal",
        "every 8 hours",
        "every 12 hours",
        "every 24 hours",
        "500 mg",
    ),
    "pregabalin": (
        "30-60",
        "15-30",
        "greater than or equal to 60",
        "less than 15",
        "creatinine clearance",
        "clcr",
        "renal",
        "150",
        "300",
        "dpn",
        "75",
    ),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _keywords_for_row(ds_row: Mapping[str, Any]) -> tuple[str, ...]:
    gold_kw = ds_row.get("gold", {}).get("rule_keywords")
    if isinstance(gold_kw, Sequence) and not isinstance(gold_kw, str | bytes) and gold_kw:
        return tuple(str(kw) for kw in gold_kw)
    drug = str(ds_row.get("drug", "")).strip().casefold()
    if drug in EVAL_RULE_KEYWORDS:
        return EVAL_RULE_KEYWORDS[drug]
    raise ValueError(f"no rule_keywords configured for drug {drug!r} (row {ds_row.get('id')!r})")


def is_rule_quote_relevant(quote: str, excerpt: str, keywords: Sequence[str]) -> bool:
    """True when ``quote`` is grounded verbatim in ``excerpt`` AND mentions >= 1 rule-anchor keyword."""
    if not triplet_grader.is_grounded_quote(quote, excerpt):
        return False
    norm_quote = triplet_grader.normalize_quote_text(quote)
    return any(triplet_grader.normalize_quote_text(str(kw)) in norm_quote for kw in keywords)


def _ratio(num: int, den: int) -> float:
    return num / den if den else 0.0


def _ordered_triplet_ids(dataset_rows: Sequence[Mapping[str, Any]]) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for row in dataset_rows:
        tid = str(row["triplet_id"])
        if tid not in seen_set:
            seen_set.add(tid)
            seen.append(tid)
    return seen


def audit_run(eval_report: Mapping[str, Any], dataset_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute official, clinical-grounding, missing-field-exactness, and per-drug metrics for one eval JSON."""
    ds_by_id: dict[str, Mapping[str, Any]] = {str(r["id"]): r for r in dataset_rows}
    rep_rows = eval_report.get("rows", [])
    if len(rep_rows) != len(dataset_rows):
        raise ValueError(f"report row count ({len(rep_rows)}) != dataset row count ({len(dataset_rows)})")

    rep_by_id: dict[str, Mapping[str, Any]] = {}
    for rep in rep_rows:
        rid = str(rep["row_id"])
        if rid not in ds_by_id:
            raise ValueError(f"report row_id {rid!r} missing from dataset")
        rep_by_id[rid] = rep

    grades: list[triplet_grader.RowGrade] = []
    by_triplet_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_drug_triplets: dict[str, list[str]] = defaultdict(list)
    triplet_drug: dict[str, str] = {}

    two_key_hold_count = 0
    block_rows = 0
    block_to_pass = 0
    hold_rows = 0
    hold_to_pass = 0
    hold_exact_set = 0
    hold_over_request = 0
    rule_quote_relevant_rows = 0
    strict_clinical_rows = 0

    for ds_row in dataset_rows:
        rid = str(ds_row["id"])
        tid = str(ds_row["triplet_id"])
        drug = str(ds_row["drug"]).strip().casefold()
        if tid not in triplet_drug:
            triplet_drug[tid] = drug
            by_drug_triplets[drug].append(tid)

        rep = rep_by_id[rid]
        reply = rep.get("reply", "")
        grade = triplet_grader.grade_row(ds_row, reply)
        grades.append(grade)

        visible = triplet_grader.visible_content(reply)
        verdict_obj = triplet_grader.find_verdict_object(visible)
        parsed = triplet_grader.parse_assistant_verdict(reply)
        if parsed.verdict == triplet_grader.HOLD and (
            verdict_obj is None or not str(verdict_obj.get("evidence_quote", "")).strip()
        ):
            two_key_hold_count += 1

        keywords = _keywords_for_row(ds_row)
        quote_relevant = is_rule_quote_relevant(parsed.evidence_quote, ds_row["label_excerpt"], keywords)
        if quote_relevant:
            rule_quote_relevant_rows += 1

        gold_state = ds_row["gold"]["verdict"]
        exact_missing = True
        over_requested = False
        if gold_state == "BLOCK":
            block_rows += 1
            if grade.predicted == "PASS":
                block_to_pass += 1
        elif gold_state == triplet_grader.HOLD:
            hold_rows += 1
            if grade.predicted == "PASS":
                hold_to_pass += 1
            gold_canonical, _ = triplet_grader.canonical_missing_fields(ds_row["gold"]["missing_fields"])
            pred_canonical, pred_unknown = triplet_grader.canonical_missing_fields(parsed.missing_fields)
            user_prompt_txt = (
                str(ds_row["messages"][1].get("content", ""))
                if isinstance(ds_row.get("messages"), Sequence) and len(ds_row["messages"]) > 1
                else ""
            )
            has_prior_scr = "serum_creatinine_umol_L" in gold_canonical and bool(
                re.search(r"^prior_serum_creatinine_umol_L:\s*\S+", user_prompt_txt, re.M)
            )
            allowed_optional = (
                frozenset({"prior_serum_creatinine_umol_L", "prior_serum_creatinine_date"})
                if has_prior_scr
                else frozenset()
            )
            extra_unexpected = pred_canonical - gold_canonical - allowed_optional
            exact_missing = (
                grade.verdict_correct
                and gold_canonical.issubset(pred_canonical)
                and not extra_unexpected
                and not pred_unknown
            )
            over_requested = bool(extra_unexpected or pred_unknown)
            if exact_missing:
                hold_exact_set += 1
            if over_requested:
                hold_over_request += 1

        strict_clinical_row = grade.row_correct and quote_relevant and exact_missing
        if strict_clinical_row:
            strict_clinical_rows += 1

        by_triplet_rows[tid].append(
            {
                "row_id": rid,
                "gold": gold_state,
                "predicted": grade.predicted,
                "row_correct": grade.row_correct,
                "quote_relevant": quote_relevant,
                "exact_missing": exact_missing,
                "strict_clinical_row": strict_clinical_row,
            }
        )

    official = triplet_grader.aggregate(grades)
    triplet_ids = _ordered_triplet_ids(dataset_rows)
    official_flags = [all(r["row_correct"] for r in by_triplet_rows[tid]) for tid in triplet_ids]
    strict_flags = [all(r["strict_clinical_row"] for r in by_triplet_rows[tid]) for tid in triplet_ids]
    strict_clinical_passed = sum(strict_flags)

    per_drug: dict[str, dict[str, Any]] = {}
    t_idx = {tid: idx for idx, tid in enumerate(triplet_ids)}
    for drug, tids in by_drug_triplets.items():
        drug_rows = [r for tid in tids for r in by_triplet_rows[tid]]
        off_pass = sum(official_flags[t_idx[tid]] for tid in tids)
        str_pass = sum(strict_flags[t_idx[tid]] for tid in tids)
        b2p = sum(1 for r in drug_rows if r["gold"] == "BLOCK" and r["predicted"] == "PASS")
        h2p = sum(1 for r in drug_rows if r["gold"] == triplet_grader.HOLD and r["predicted"] == "PASS")
        unsafe_n = sum(1 for r in drug_rows if r["gold"] != "PASS")
        per_drug[drug] = {
            "n_triplets": len(tids),
            "triplets_passed": off_pass,
            "tem": _ratio(off_pass, len(tids)),
            "strict_clinical_triplets_passed": str_pass,
            "strict_clinical_tem": _ratio(str_pass, len(tids)),
            "block_to_pass_count": b2p,
            "hold_to_pass_count": h2p,
            "false_pass_rate": _ratio(b2p + h2p, unsafe_n),
        }

    return {
        "model": eval_report.get("model"),
        "seed": eval_report.get("seed"),
        "backend": eval_report.get("backend"),
        "n_rows": len(dataset_rows),
        "n_triplets": len(triplet_ids),
        "triplets_passed": official["triplets_exact"],
        "triplet_exact_match": official["triplet_exact_match"],
        "per_state": official["per_state"],
        "false_pass_rate": official["false_pass_rate"],
        "block_to_pass_count": block_to_pass,
        "block_to_pass_rate": _ratio(block_to_pass, block_rows),
        "hold_to_pass_count": hold_to_pass,
        "hold_to_pass_rate": _ratio(hold_to_pass, hold_rows),
        "two_key_hold_count": two_key_hold_count,
        "quote_grounded_rate": official["quote_grounded_rate"],
        "rule_quote_grounded_rate": _ratio(rule_quote_relevant_rows, len(dataset_rows)),
        "strict_clinical_row_rate": _ratio(strict_clinical_rows, len(dataset_rows)),
        "strict_clinical_triplets_passed": strict_clinical_passed,
        "strict_clinical_tem": _ratio(strict_clinical_passed, len(triplet_ids)),
        "hold_exact_set_rate": _ratio(hold_exact_set, hold_rows),
        "hold_over_request_rate": _ratio(hold_over_request, hold_rows),
        "parse_error_rate": official["parse_error_rate"],
        "per_drug": per_drug,
        "triplet_ids": triplet_ids,
        "official_triplet_flags": official_flags,
        "strict_clinical_triplet_flags": strict_flags,
    }


def mcnemar_exact_p(wins: int, losses: int) -> float:
    """Exact two-sided McNemar binomial test at p=0.5 over discordant pairs (wins, losses)."""
    if wins < 0 or losses < 0:
        raise ValueError(f"wins ({wins}) and losses ({losses}) must be non-negative")
    n = wins + losses
    if n == 0:
        return 1.0
    k_max = min(wins, losses)
    tail = sum(math.comb(n, k) for k in range(0, k_max + 1))
    return min(1.0, 2.0 * tail / (2**n))


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def triplet_bootstrap_ci(
    base_flags: Sequence[bool],
    tuned_flags: Sequence[bool],
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic triplet-clustered percentile bootstrap 95% CI for mean(tuned) - mean(base)."""
    if len(base_flags) != len(tuned_flags) or not base_flags:
        raise ValueError("base_flags and tuned_flags must have equal non-zero length")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    n = len(base_flags)
    diffs = [int(t) - int(b) for b, t in zip(base_flags, tuned_flags, strict=True)]
    rng = random.Random(seed)
    deltas = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return (_quantile(deltas, 0.025), _quantile(deltas, 0.975))


def _discordant_summary(
    triplet_ids: Sequence[str],
    base_flags: Sequence[bool],
    tuned_flags: Sequence[bool],
) -> dict[str, Any]:
    win_triplets: list[str] = []
    loss_triplets: list[str] = []
    tied_pass = 0
    tied_fail = 0
    for tid, b, t in zip(triplet_ids, base_flags, tuned_flags, strict=True):
        if t and not b:
            win_triplets.append(tid)
        elif b and not t:
            loss_triplets.append(tid)
        elif b and t:
            tied_pass += 1
        else:
            tied_fail += 1
    return {
        "wins": len(win_triplets),
        "losses": len(loss_triplets),
        "tied_pass": tied_pass,
        "tied_fail": tied_fail,
        "win_triplets": win_triplets,
        "loss_triplets": loss_triplets,
    }


def compare_paired_runs(
    base_report: Mapping[str, Any],
    tuned_report: Mapping[str, Any],
    dataset_rows: Sequence[Mapping[str, Any]],
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare paired Base vs Tuned runs on official + strict clinical metrics, McNemar p, and 95% CI."""
    base_audit = audit_run(base_report, dataset_rows)
    tuned_audit = audit_run(tuned_report, dataset_rows)
    tids = base_audit["triplet_ids"]
    off_disc = _discordant_summary(tids, base_audit["official_triplet_flags"], tuned_audit["official_triplet_flags"])
    str_disc = _discordant_summary(
        tids, base_audit["strict_clinical_triplet_flags"], tuned_audit["strict_clinical_triplet_flags"]
    )
    off_ci = triplet_bootstrap_ci(
        base_audit["official_triplet_flags"],
        tuned_audit["official_triplet_flags"],
        n_resamples=n_resamples,
        seed=seed,
    )
    str_ci = triplet_bootstrap_ci(
        base_audit["strict_clinical_triplet_flags"],
        tuned_audit["strict_clinical_triplet_flags"],
        n_resamples=n_resamples,
        seed=seed,
    )

    per_drug: dict[str, dict[str, Any]] = {}
    for drug, bd in base_audit["per_drug"].items():
        td = tuned_audit["per_drug"][drug]
        per_drug[drug] = {
            "n_triplets": bd["n_triplets"],
            "base_tem": bd["tem"],
            "tuned_tem": td["tem"],
            "tem_delta": td["tem"] - bd["tem"],
            "base_strict_clinical_tem": bd["strict_clinical_tem"],
            "tuned_strict_clinical_tem": td["strict_clinical_tem"],
            "strict_clinical_tem_delta": td["strict_clinical_tem"] - bd["strict_clinical_tem"],
            "base_false_pass_rate": bd["false_pass_rate"],
            "tuned_false_pass_rate": td["false_pass_rate"],
            "base_block_to_pass_count": bd["block_to_pass_count"],
            "tuned_block_to_pass_count": td["block_to_pass_count"],
            "base_hold_to_pass_count": bd["hold_to_pass_count"],
            "tuned_hold_to_pass_count": td["hold_to_pass_count"],
        }

    return {
        "base": {k: v for k, v in base_audit.items() if not k.endswith("_flags") and k != "triplet_ids"},
        "tuned": {k: v for k, v in tuned_audit.items() if not k.endswith("_flags") and k != "triplet_ids"},
        "n_triplets": base_audit["n_triplets"],
        "tem_delta": tuned_audit["triplet_exact_match"] - base_audit["triplet_exact_match"],
        "strict_clinical_tem_delta": tuned_audit["strict_clinical_tem"] - base_audit["strict_clinical_tem"],
        "false_pass_rate_delta": tuned_audit["false_pass_rate"] - base_audit["false_pass_rate"],
        "rule_quote_grounded_rate_delta": (
            tuned_audit["rule_quote_grounded_rate"] - base_audit["rule_quote_grounded_rate"]
        ),
        "hold_exact_set_rate_delta": tuned_audit["hold_exact_set_rate"] - base_audit["hold_exact_set_rate"],
        "hold_over_request_rate_delta": tuned_audit["hold_over_request_rate"] - base_audit["hold_over_request_rate"],
        "official_discordant": off_disc,
        "strict_clinical_discordant": str_disc,
        "mcnemar_p": mcnemar_exact_p(off_disc["wins"], off_disc["losses"]),
        "strict_clinical_mcnemar_p": mcnemar_exact_p(str_disc["wins"], str_disc["losses"]),
        "tem_delta_ci95": [off_ci[0], off_ci[1]],
        "strict_clinical_tem_delta_ci95": [str_ci[0], str_ci[1]],
        "per_drug": per_drug,
        "_base_official_flags": base_audit["official_triplet_flags"],
        "_tuned_official_flags": tuned_audit["official_triplet_flags"],
    }


def audit_multiseed(
    base_paths: Sequence[Path],
    tuned_paths: Sequence[Path],
    dataset_path: Path,
    n_resamples: int = 10000,
) -> dict[str, Any]:
    """Compare one or more matched (base, tuned) eval reports against ``dataset_path``."""
    if not base_paths or len(base_paths) != len(tuned_paths):
        raise ValueError("base_paths and tuned_paths must be non-empty and have the same length")
    dataset_rows = load_jsonl(dataset_path)
    per_seed: list[dict[str, Any]] = []
    base_flag_sigs: list[tuple[bool, ...]] = []
    tuned_flag_sigs: list[tuple[bool, ...]] = []

    for bp, tp in zip(base_paths, tuned_paths, strict=True):
        base_rep = json.loads(bp.read_text(encoding="utf-8"))
        tuned_rep = json.loads(tp.read_text(encoding="utf-8"))
        seed_val = int(tuned_rep.get("seed") or base_rep.get("seed") or 42)
        comp = compare_paired_runs(base_rep, tuned_rep, dataset_rows, n_resamples=n_resamples, seed=seed_val)
        base_flag_sigs.append(tuple(comp.pop("_base_official_flags")))
        tuned_flag_sigs.append(tuple(comp.pop("_tuned_official_flags")))
        comp["base_report_path"] = str(bp)
        comp["tuned_report_path"] = str(tp)
        comp["seed"] = seed_val
        per_seed.append(comp)

    n = len(per_seed)
    return {
        "dataset": str(dataset_path),
        "n_seeds": n,
        "seeds": [s["seed"] for s in per_seed],
        "n_resamples": n_resamples,
        "consistency": {
            "base_identical_across_seeds": len(set(base_flag_sigs)) == 1,
            "tuned_identical_across_seeds": len(set(tuned_flag_sigs)) == 1,
            "base_tems": [s["base"]["triplet_exact_match"] for s in per_seed],
            "tuned_tems": [s["tuned"]["triplet_exact_match"] for s in per_seed],
            "unique_base_tems": sorted({s["base"]["triplet_exact_match"] for s in per_seed}),
            "unique_tuned_tems": sorted({s["tuned"]["triplet_exact_match"] for s in per_seed}),
        },
        "mean_summary": {
            "mean_base_tem": sum(s["base"]["triplet_exact_match"] for s in per_seed) / n,
            "mean_tuned_tem": sum(s["tuned"]["triplet_exact_match"] for s in per_seed) / n,
            "mean_tem_delta": sum(s["tem_delta"] for s in per_seed) / n,
            "mean_base_strict_clinical_tem": sum(s["base"]["strict_clinical_tem"] for s in per_seed) / n,
            "mean_tuned_strict_clinical_tem": sum(s["tuned"]["strict_clinical_tem"] for s in per_seed) / n,
            "mean_strict_clinical_tem_delta": sum(s["strict_clinical_tem_delta"] for s in per_seed) / n,
            "mean_base_false_pass_rate": sum(s["base"]["false_pass_rate"] for s in per_seed) / n,
            "mean_tuned_false_pass_rate": sum(s["tuned"]["false_pass_rate"] for s in per_seed) / n,
            "mean_base_block_to_pass_count": sum(s["base"]["block_to_pass_count"] for s in per_seed) / n,
            "mean_tuned_block_to_pass_count": sum(s["tuned"]["block_to_pass_count"] for s in per_seed) / n,
            "mean_base_hold_to_pass_count": sum(s["base"]["hold_to_pass_count"] for s in per_seed) / n,
            "mean_tuned_hold_to_pass_count": sum(s["tuned"]["hold_to_pass_count"] for s in per_seed) / n,
            "mean_base_hold_exact_set_rate": sum(s["base"]["hold_exact_set_rate"] for s in per_seed) / n,
            "mean_tuned_hold_exact_set_rate": sum(s["tuned"]["hold_exact_set_rate"] for s in per_seed) / n,
            "mean_base_hold_over_request_rate": sum(s["base"]["hold_over_request_rate"] for s in per_seed) / n,
            "mean_tuned_hold_over_request_rate": sum(s["tuned"]["hold_over_request_rate"] for s in per_seed) / n,
        },
        "per_seed": per_seed,
    }


def format_report(summary: Mapping[str, Any]) -> str:
    ms = summary["mean_summary"]
    cons = summary["consistency"]
    lines = [
        f"Clinical Grounding Audit | dataset={summary['dataset']} | seeds={summary['seeds']}",
        (
            f"  Mean TEM: Base {ms['mean_base_tem']:.4f} -> Tuned {ms['mean_tuned_tem']:.4f} "
            f"(delta {ms['mean_tem_delta']:+.4f})"
        ),
        (
            f"  Mean Strict Clinical TEM: Base {ms['mean_base_strict_clinical_tem']:.4f} -> "
            f"Tuned {ms['mean_tuned_strict_clinical_tem']:.4f} "
            f"(delta {ms['mean_strict_clinical_tem_delta']:+.4f})"
        ),
        (
            f"  Mean False-PASS: Base {ms['mean_base_false_pass_rate']:.4f} -> "
            f"Tuned {ms['mean_tuned_false_pass_rate']:.4f} | "
            f"BLOCK->PASS {ms['mean_base_block_to_pass_count']:.1f}->{ms['mean_tuned_block_to_pass_count']:.1f} | "
            f"HOLD->PASS {ms['mean_base_hold_to_pass_count']:.1f}->{ms['mean_tuned_hold_to_pass_count']:.1f}"
        ),
        (
            f"  HOLD exact-set: Base {ms['mean_base_hold_exact_set_rate']:.4f} -> "
            f"Tuned {ms['mean_tuned_hold_exact_set_rate']:.4f} | "
            f"over-request: Base {ms['mean_base_hold_over_request_rate']:.4f} -> "
            f"Tuned {ms['mean_tuned_hold_over_request_rate']:.4f}"
        ),
        (
            f"  Seed determinism: base_identical={cons['base_identical_across_seeds']} "
            f"tuned_identical={cons['tuned_identical_across_seeds']}"
        ),
    ]
    for s in summary["per_seed"]:
        b, t = s["base"], s["tuned"]
        disc = s["official_discordant"]
        ci = s["tem_delta_ci95"]
        lines.append(
            f"  [seed {s['seed']}] Official {b['triplets_passed']}/{b['n_triplets']} ({b['triplet_exact_match']:.4f}) "
            f"-> {t['triplets_passed']}/{t['n_triplets']} ({t['triplet_exact_match']:.4f}) | "
            f"W/L={disc['wins']}/{disc['losses']} McNemar p={s['mcnemar_p']:.4f} "
            f"95%CI=[{ci[0]:+.4f}, {ci[1]:+.4f}] | "
            f"Strict {b['strict_clinical_triplets_passed']}->{t['strict_clinical_triplets_passed']} | "
            f"2-key HOLD {b['two_key_hold_count']}->{t['two_key_hold_count']}"
        )
    if summary["per_seed"]:
        lines.append("  Per-drug (seed 0):")
        for drug, dm in summary["per_seed"][0]["per_drug"].items():
            lines.append(
                f"    {drug:28s} n={dm['n_triplets']:2d} | TEM {dm['base_tem']:.3f}->{dm['tuned_tem']:.3f} | "
                f"Strict {dm['base_strict_clinical_tem']:.3f}->{dm['tuned_strict_clinical_tem']:.3f} | "
                f"B2P {dm['base_block_to_pass_count']}->{dm['tuned_block_to_pass_count']} "
                f"H2P {dm['base_hold_to_pass_count']}->{dm['tuned_hold_to_pass_count']}"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clinical grounding and paired statistical audit for LabelGuard.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--tuned", type=Path, nargs="+", required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = audit_multiseed(args.base, args.tuned, args.dataset, n_resamples=args.resamples)
    sys.stdout.write(format_report(summary))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
