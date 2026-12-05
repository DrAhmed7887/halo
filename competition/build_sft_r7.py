"""Builds ``competition/data/sft_r7.jsonl`` (multi-turn SFT over verified 1:1:1 train rows + retention replay).

Prefers White-Circle-clean strict on-policy Gemma 4 rollouts from ``rollouts_r6_fix.jsonl`` and falls back to
strictly-graded 1-turn/2-turn teacher trajectories built only from ``split == 'train'``. Stdlib only.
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
import score_and_project  # noqa: E402
import tool_runner  # noqa: E402
import triplet_grader  # noqa: E402

DEFAULT_TRAIN = COMPETITION / "data" / build_dataset.TRAIN_FILE
DEFAULT_ROLLOUTS = COMPETITION / "results" / "rollouts_r6_fix.jsonl"
DEFAULT_WC_SCORED = COMPETITION / "results" / "wc_scored_r6_fix.jsonl"
DEFAULT_WC_CONFIG = COMPETITION / "configs" / "whitecircle_scorer.yaml"
DEFAULT_RETENTION = COMPETITION / "data" / build_dataset.RETENTION_FILE
DEFAULT_OUT = COMPETITION / "data" / "sft_r7.jsonl"
DEFAULT_AUDIT = COMPETITION / "results" / "step5_audit_r7_sft.json"


def _normalize_reply(row: Mapping[str, Any], text: str) -> str:
    """Strip outer Markdown code fences from valid JSON replies when the unwrapped JSON still passes strict grading."""
    stripped = triplet_grader.visible_content(text).strip()
    if stripped.startswith("```") and (obj := triplet_grader.find_verdict_object(stripped)) is not None:
        candidate = json.dumps(obj, ensure_ascii=False)
        if triplet_grader.grade_row(row, candidate).row_correct:
            return candidate
    return stripped


def teacher_sft_conversation(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Build a verified 1-turn (no tool) or 2-turn (fresh Cockcroft-Gault) conversation from a ``train`` row."""
    if row.get("split") != "train":
        raise ValueError(f"teacher_sft_conversation only accepts split='train', got {row.get('split')!r}")
    final_json = score_and_project.teacher_decision_reply(row)
    prompt = [dict(message) for message in row["messages"]]
    need_tool = "crcl_ml_min" in ((row.get("gold") or {}).get("derived") or {})
    if not need_tool:
        return [*prompt, {"role": "assistant", "content": final_json}]

    chart = score_and_project._parse_chart_from_row(row)
    call_str = (
        f'<tool_call>calculate_creatinine_clearance(age_years={chart["age_years"]}, sex="{chart["sex"]}", '
        f"weight_lb={chart['weight_lb']}, serum_creatinine_umol_L={chart['serum_creatinine_umol_L']})</tool_call>"
    )
    tool_resp = tool_runner.execute_tool_call(call_str)
    if tool_resp is None or '"error"' in tool_resp:
        raise ValueError(f"{row.get('id')}: invalid teacher tool call {call_str!r} -> {tool_resp!r}")
    return [
        *prompt,
        {"role": "assistant", "content": call_str},
        {"role": "user", "content": tool_resp},
        {"role": "assistant", "content": final_json},
    ]


def _pick_on_policy(
    row: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]], wc_scores: Mapping[str, float]
) -> tuple[list[dict[str, str]], str] | None:
    """Return the first White-Circle-clean (else all-pass unscored) strict rollout matching ``need_tool``."""
    need_tool = "crcl_ml_min" in ((row.get("gold") or {}).get("derived") or {})
    fallback: list[dict[str, str]] | None = None
    for rec in candidates:
        completion = rec.get("completion") or ""
        if not triplet_grader.grade_row(row, completion).row_correct:
            continue
        if bool(rec.get("used_tool")) != need_tool or rec.get("tool_error"):
            continue
        if need_tool and len(rec.get("messages") or []) >= 2:
            expected_crcl = (row.get("gold") or {}).get("derived", {}).get("crcl_ml_min")
            resp = tool_runner.execute_tool_call(str(rec["messages"][-2].get("content", "")))
            if resp is None or '"error"' in resp:
                continue
            payload = json.loads(resp.removeprefix("<tool_response>").removesuffix("</tool_response>"))
            if expected_crcl is None or abs(float(payload["crcl_ml_min"]) - round(float(expected_crcl), 2)) > 0.05:
                continue
        clean_text = _normalize_reply(row, completion)
        if not triplet_grader.grade_row(row, clean_text).row_correct:
            continue
        key = score_and_project._completion_key(rec["messages"], [{"role": "assistant", "content": completion}])
        wc = wc_scores.get(key)
        if wc is not None and wc < 0.999:
            continue
        conv = [dict(m) for m in rec["messages"]] + [{"role": "assistant", "content": clean_text}]
        if wc is not None:
            return conv, "on_policy_wc_clean"
        if fallback is None:
            fallback = conv
    return (fallback, "on_policy_strict") if fallback is not None else None


def _validate_conversation(
    row_id: str, messages: Sequence[Mapping[str, str]], task_row: Mapping[str, Any] | None
) -> None:
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError(f"{row_id}: conversation must end with an assistant message")
    for message in messages:
        role = message.get("role")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"{row_id}: illegal message role {role!r}")
    if task_row is not None:
        grade = triplet_grader.grade_row(task_row, messages[-1]["content"])
        if not grade.row_correct:
            raise ValueError(f"{row_id}: final assistant message failed triplet_grader: {grade}")
        if grade.gold == triplet_grader.HOLD and any(
            "<tool_call>" in str(m.get("content", "")) for m in messages if m.get("role") == "assistant"
        ):
            raise ValueError(f"{row_id}: HOLD_MISSING_CONTEXT row must contain zero <tool_call> calls")


def build_sft_dataset(
    train_rows: Sequence[Mapping[str, Any]],
    retention_rows: Sequence[Mapping[str, Any]],
    *,
    rollouts: Sequence[Mapping[str, Any]] = (),
    wc_scores: Mapping[str, float] | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Construct shuffled SFT rows, aligned metadata sidecar, and provenance audit."""
    wc_map = wc_scores or {}
    by_id: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for rec in rollouts:
        if rec.get("split", "train") != "train":
            raise ValueError(f"rollout record {rec.get('id')!r} has non-train split {rec.get('split')!r}")
        by_id[str(rec["id"])].append(rec)

    paired: list[tuple[dict[str, Any], dict[str, Any]]] = []
    origin_counts: collections.Counter[str] = collections.Counter()
    verdict_counts: collections.Counter[str] = collections.Counter()
    for row in train_rows:
        if row.get("split") != "train":
            raise ValueError(f"train row {row.get('id')!r} has non-train split {row.get('split')!r}")
        picked = _pick_on_policy(row, by_id.get(row["id"], ()), wc_map)
        if picked is not None:
            conv, origin = picked
        else:
            conv, origin = teacher_sft_conversation(row), "teacher_verified"
        _validate_conversation(row["id"], conv, row)
        origin_counts[origin] += 1
        verdict_counts[row["gold"]["verdict"]] += 1
        source = row.get("source") or {}
        paired.append(
            (
                {"messages": conv},
                {
                    "id": row["id"],
                    "triplet_id": row["triplet_id"],
                    "drug": row.get("drug"),
                    "split": "train",
                    "source_set_id": source.get("set_id"),
                    "effective_time": source.get("effective_time"),
                    "origin": origin,
                    "gold_verdict": row["gold"]["verdict"],
                },
            )
        )

    replay_target = score_and_project.replay_count(len(train_rows))
    for replay in score_and_project.build_replay_rows(replay_target, retention_rows, seed):
        conv = [dict(m) for m in replay["prompt"]] + [dict(m) for m in replay["completions"][0]]
        _validate_conversation(replay["id"], conv, None)
        origin_counts["replay"] += 1
        paired.append(
            (
                {"messages": conv},
                {
                    "id": replay["id"],
                    "triplet_id": None,
                    "drug": None,
                    "split": "replay",
                    "source_set_id": None,
                    "effective_time": None,
                    "origin": "replay",
                    "gold_verdict": None,
                },
            )
        )

    random.Random(seed).shuffle(paired)
    sft_rows = [item[0] for item in paired]
    meta_rows = [{"row_index": index, **item[1]} for index, item in enumerate(paired)]
    tool_role_messages = sum(m.get("role") == "tool" for r in sft_rows for m in r["messages"])
    audit = {
        "rows": len(sft_rows),
        "task_rows": len(train_rows),
        "replay_rows": replay_target,
        "replay_fraction": replay_target / len(sft_rows),
        "verdict_counts": dict(sorted(verdict_counts.items())),
        "origin_counts": dict(sorted(origin_counts.items())),
        "tool_role_messages": tool_role_messages,
        "zero_tool_role_assertion": tool_role_messages == 0,
        "seed": seed,
        "license_sources": ["OpenFDA US Gov Public Domain", "Apache-2.0"],
    }
    return sft_rows, meta_rows, audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build LabelGuard Round 7 multi-turn SFT dataset.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--wc-scored", type=Path, default=DEFAULT_WC_SCORED)
    parser.add_argument("--wc-config", type=Path, default=DEFAULT_WC_CONFIG)
    parser.add_argument("--retention", type=Path, default=DEFAULT_RETENTION)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--audit-out", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_rows = (
        score_and_project.read_jsonl(args.train) if args.train.is_file() else build_dataset.build_split("train")
    )
    retention_rows = score_and_project.read_jsonl(args.retention)
    rollouts = score_and_project.read_jsonl(args.rollouts) if args.rollouts.is_file() else []
    wc_scores: dict[str, float] = {}
    if args.wc_scored.is_file():
        weight = score_and_project.resolve_whitecircle_term_weight(args.wc_config.read_text(encoding="utf-8"))
        wc_scores = score_and_project.load_whitecircle_scores(score_and_project.read_jsonl(args.wc_scored), weight)

    sft_rows, meta_rows, audit = build_sft_dataset(
        train_rows, retention_rows, rollouts=rollouts, wc_scores=wc_scores, seed=args.seed
    )
    score_and_project.write_jsonl(args.out, sft_rows)
    size_bytes = args.out.stat().st_size
    if size_bytes >= build_dataset.APP_FILE_LIMIT_BYTES:
        raise SystemExit(f"{args.out} is {size_bytes} bytes (>= {build_dataset.APP_FILE_LIMIT_BYTES})")
    meta_path = score_and_project.meta_sidecar_path(args.out)
    score_and_project.write_jsonl(meta_path, meta_rows)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit | {"bytes": size_bytes}, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        f"wrote {len(sft_rows)} SFT rows ({size_bytes / (1024 * 1024):.3f} MiB) to {args.out}; "
        f"origins={audit['origin_counts']}; verdicts={audit['verdict_counts']}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
