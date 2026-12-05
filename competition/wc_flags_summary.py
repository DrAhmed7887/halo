"""White Circle scoring summary, computed only from the files on disk (no number is typed in). Stdlib only.

Reads ``results/wc_scored_round1.jsonl`` (and ``_round2`` when present) and ``results/step5_audit_round{2,3,4,5}.json``
and writes ``results/wc_flags_summary.json``: completions scored per round, drops, the raw score distribution where the
scored file survives, and the reward term's configuration. Per-completion scores of rounds 2 to 5 were overwritten on
the Modal volume; the summary says so rather than inventing them.
CLI: ``python competition/wc_flags_summary.py [--results competition/results] [--out ...]``.
"""

import argparse
import collections
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

COMPETITION = Path(__file__).resolve().parent
REPLAY_COMPLETIONS_PER_ROW = 2  # a replay row holds a gold and a wrong reply and is never sent to White Circle
SCORER_CONFIG = COMPETITION / "configs" / "whitecircle_scorer.yaml"
POLICIES = COMPETITION / "whitecircle_policies.json"
_WROTE = re.compile(r"Wrote (\d+) of (\d+) rows to \S+; (\d+) unscored completion\(s\) dropped")


def _weight(config_text: str) -> float:
    (weight,) = re.findall(r"^\s+weight:\s*([0-9.]+)\s*$", config_text, re.M)
    return float(weight)


def scored_file_summary(path: Path, weight: float) -> dict[str, Any] | None:
    """Group and completion counts and the distribution of ``reward / weight`` in a White Circle scored file."""
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scores = [round(reward / weight, 4) for row in rows for reward in row["rewards"]]
    return {
        "file": path.name,
        "groups": len(rows),
        "completions_scored": len(scores),
        "score_counts": {str(score): count for score, count in sorted(collections.Counter(scores).items())},
    }


def audit_round_summary(path: Path) -> dict[str, Any]:
    audit = json.loads(path.read_text(encoding="utf-8"))
    band = audit["pass_rate_band"]
    deduped = band.get("deduped_completions_after")
    scored = (
        deduped
        if isinstance(deduped, int)
        else audit["completions"] - REPLAY_COMPLETIONS_PER_ROW * audit["replay_rows"]
    )
    return {
        "audit": path.name,
        "training_rows": audit["rows"],
        "task_rows": audit["task_rows"],
        "replay_rows": audit["replay_rows"],
        "completions_in_training_file": audit["completions"],
        "completions_scored_by_whitecircle": scored,
        "whitecircle_dropped_completions": audit["whitecircle_dropped_completions"],
        "groups_graded": band["groups_graded"],
        "groups_in_band": band["groups_kept"],
        "kept_pass_rate_mean": round(band["kept_pass_rate_mean"], 4),
        "reward_mode": audit["reward_mode"],
    }


def log_drop_attempts(path: Path) -> list[dict[str, int]]:
    """Every ``Wrote N of M rows ...; D unscored completion(s) dropped`` line of a local Modal log (not committed)."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    return [
        {"rows_written": int(a), "rows_total": int(b), "completions_dropped": int(c)}
        for a, b, c in _WROTE.findall(text)
    ]


def build_summary(results: Path) -> dict[str, Any]:
    weight = _weight(SCORER_CONFIG.read_text(encoding="utf-8"))
    policies = json.loads(POLICIES.read_text(encoding="utf-8"))
    rounds: dict[str, Any] = {}
    for number in (1, 2):
        summary = scored_file_summary(results / f"wc_scored_round{number}.jsonl", weight)
        rounds[f"R{number}"] = {"scored_file": summary} if summary else {"scored_file": None}
    for number in (2, 3, 4, 5):
        path = results / f"step5_audit_round{number}.json"
        entry = rounds.setdefault(f"R{number}", {"scored_file": None})
        if path.is_file():
            entry["audit"] = audit_round_summary(path)
        attempts = log_drop_attempts(results / f"round{number}_modal.log")
        if attempts:
            entry["scoring_attempts_from_local_log"] = attempts
    r6_audit = results / "step5_audit_r6_fix.json"
    if r6_audit.is_file():
        rounds["R6"] = {"scored_file": None, "audit": audit_round_summary(r6_audit)}
    scored = {
        name: entry["audit"]["completions_scored_by_whitecircle"]
        if "audit" in entry
        else (entry["scored_file"] or {}).get("completions_scored")
        for name, entry in rounds.items()
    }
    return {
        "reward_term": {
            "source": "whitecircle",
            "name": "labelguard_trace",
            "view": "full",
            "weight": weight,
            "checklist_items": [item["name"] for item in policies["labelguard_trace"]["items"]],
        },
        "rounds": dict(sorted(rounds.items())),
        "completions_scored_by_round": dict(sorted(scored.items())),
        "completions_scored_total": sum(value for value in scored.values() if value),
        "per_policy_flag_rates": None,
        "per_policy_flag_rates_note": (
            "not computable from the committed files: the scored files of rounds 2 to 5 were overwritten on the Modal "
            "volume, and a scored file holds one blended score per completion, not one flag per policy"
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="White Circle scoring summary from the files on disk.")
    parser.add_argument("--results", type=Path, default=COMPETITION / "results")
    parser.add_argument("--out", type=Path, default=COMPETITION / "results" / "wc_flags_summary.json")
    args = parser.parse_args(argv)
    summary = build_summary(args.results)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(f"{summary['completions_scored_by_round']} total {summary['completions_scored_total']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
