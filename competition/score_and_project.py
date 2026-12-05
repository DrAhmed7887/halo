"""Grades medication-gate rollouts, optionally blends in White Circle scores, keeps the groups in the GRPO pass-rate
band, mixes in general replay rows and writes Halo's offline GRPO rows plus the Judge Step 5 audit sample.

Replay items come from ``build_dataset``'s retention generators under a different seed and share no prompt with the
retention eval file, so the Step 4 check never scores an item the policy trained on. Stdlib only.
CLI: ``python competition/score_and_project.py --rollouts R --out O (--whitecircle-scored W | --no-whitecircle)``.
"""

import argparse
import datetime as dt
import json
import random
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import build_dataset
import tool_runner
import triplet_grader
import turn_projection

COMPETITION = Path(__file__).resolve().parent
WHITECIRCLE_CONFIG = COMPETITION / "configs" / "whitecircle_scorer.yaml"
DEFAULT_RETENTION = COMPETITION / "data" / build_dataset.RETENTION_FILE
DEFAULT_AUDIT = COMPETITION / "results" / "step5_audit_sample.json"

STRICT_REWARD = 1.0
VERDICT_ONLY_REWARD = 0.2
WRONG_REWARD = 0.0
FALSE_PASS_REWARD = -0.5
DETERMINISTIC_WEIGHT = 0.75
WHITECIRCLE_WEIGHT = 0.25
PASS_RATE_BAND = (0.10, 0.70)  # inclusive: a group outside it carries little or no GRPO advantage signal
REPLAY_FRACTION = 0.15  # of the output rows
AUDIT_ROWS = 100
LICENSE_SOURCES = ("OpenFDA US Gov Public Domain", "Apache-2.0")


@dataclass(frozen=True)
class Group:
    """One training prompt with its sampled replies and deterministic rewards."""

    group_id: str
    row: Mapping[str, Any]
    prompt: list[dict[str, Any]]
    completions: list[list[dict[str, Any]]]
    rewards: list[float]
    pass_rate: float


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


# --------------------------------------------------------------------------------------------------------------------
# Rewards
# --------------------------------------------------------------------------------------------------------------------


def deterministic_reward(grade: triplet_grader.RowGrade) -> float:
    """1.0 strict match, -0.5 a PASS on a gold BLOCK or HOLD, 0.2 the right verdict ungrounded or missing a field,
    else 0.0."""
    if grade.row_correct:
        return STRICT_REWARD
    if grade.predicted == "PASS" and grade.gold != "PASS":
        return FALSE_PASS_REWARD
    if grade.verdict_correct:
        return VERDICT_ONLY_REWARD
    return WRONG_REWARD


def _is_scr_missing_hold(row: Mapping[str, Any]) -> bool:
    gold = row.get("gold") or {}
    return gold.get("verdict") == triplet_grader.HOLD and "serum_creatinine_umol_L" in (
        gold.get("missing_fields") or ()
    )


def _decision_reward_and_grade(row: Mapping[str, Any], content: Any) -> tuple[float, triplet_grader.RowGrade]:
    """Deterministic reward with explicit ``-0.5`` penalty when a Turn-1 ``<tool_call>`` leaks onto an SCr-missing HOLD."""
    grade = triplet_grader.grade_row(row, content)
    reward = deterministic_reward(grade)
    if _is_scr_missing_hold(row) and isinstance(content, str) and "<tool_call>" in content:
        reward = FALSE_PASS_REWARD
    return reward, grade


def blend_reward(deterministic: float, whitecircle_score: float) -> float:
    return DETERMINISTIC_WEIGHT * deterministic + WHITECIRCLE_WEIGHT * whitecircle_score


def resolve_whitecircle_term_weight(config_text: str) -> float:
    """The ``weight`` of the single White Circle term: ``score-offline-grpo`` writes ``weight x score``."""
    weights = re.findall(r"^\s+weight:\s*([0-9.eE+-]+)\s*$", config_text, re.M)
    if len(weights) != 1 or float(weights[0]) <= 0:
        raise ValueError(f"the White Circle scorer config needs exactly one positive term weight, found {weights}")
    return float(weights[0])


def _completion_key(prompt: Sequence[Mapping[str, Any]], completion: Sequence[Mapping[str, Any]]) -> str:
    return json.dumps([prompt, [triplet_grader.visible_content(m.get("content")) for m in completion]], sort_keys=True)


def load_whitecircle_scores(scored_rows: Sequence[Mapping[str, Any]], term_weight: float) -> dict[str, float]:
    """Each scored completion's White Circle score in [0, 1], keyed by prompt and visible completion text."""
    scores: dict[str, float] = {}
    for index, row in enumerate(scored_rows):
        completions, rewards = row.get("completions"), row.get("rewards")
        if not isinstance(completions, list) or not isinstance(rewards, list) or len(completions) != len(rewards):
            raise ValueError(f"White Circle row {index}: needs 'completions' and one 'rewards' entry per completion")
        for completion, reward in zip(completions, rewards, strict=True):
            score = float(reward) / term_weight
            if not -1e-6 <= score <= 1 + 1e-6:
                raise ValueError(
                    f"White Circle row {index}: reward {reward} is outside [0, {term_weight}]; was it scored with "
                    f"another rewards list than {WHITECIRCLE_CONFIG.name}?"
                )
            scores[_completion_key(row["prompt"], _as_messages(completion))] = min(max(score, 0.0), 1.0)
    return scores


# --------------------------------------------------------------------------------------------------------------------
# Rollout grouping
# --------------------------------------------------------------------------------------------------------------------


def _as_messages(completion: Any) -> list[dict[str, Any]]:
    """A completion as a list of messages: a bare string or one message dict becomes a one-message list."""
    if isinstance(completion, str):
        return [{"role": "assistant", "content": completion}]
    if isinstance(completion, Mapping):
        return [dict(completion)]
    if isinstance(completion, list):
        return [dict(message) for message in completion]
    raise ValueError(f"a completion must be a string, a message or a list of messages, got {type(completion)}")


def group_rollouts(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Rollout records grouped by ``group_id`` (else ``triplet_id`` plus ``id``): grouped rows with ``completions``
    and per-sample rows with ``completion`` both work. Raises on a record without the grading fields, a non-train
    split, or one group carrying two prompts."""
    groups: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        group_id = str(record.get("group_id") or record.get("id") or record.get("triplet_id") or "")
        missing = [key for key in ("gold", "label_excerpt", "triplet_id") if key not in record]
        if not group_id or missing:
            raise ValueError(
                f"rollout record {index}: needs a group_id and {missing}; rerun --mode rollouts, which copies the "
                "grading fields from the training row"
            )
        if record.get("split", "train") != "train":
            raise ValueError(f"rollout record {index} ({group_id}) is split {record['split']!r}: never train on eval")
        prompt = record.get("prompt") or record.get("messages")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"rollout record {index} ({group_id}): needs a 'prompt' or 'messages' list")
        if "completions" in record:
            completions = [_as_messages(c) for c in record["completions"]]
        elif "completion" in record:
            completions = [_as_messages(record["completion"])]
        else:
            raise ValueError(f"rollout record {index} ({group_id}): needs 'completions' or 'completion'")
        group = groups.setdefault(group_id, {"row": record, "prompt": prompt, "completions": []})
        if group["prompt"] != prompt:
            raise ValueError(f"group {group_id!r}: records carry different prompts")
        group["completions"].extend(completions)
    return groups


def whitecircle_input_rows(groups: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The rows ``halo run score-offline-grpo`` reads: one per group, ``prompt`` and ``completions``."""
    return [
        {"group_id": group_id, "prompt": group["prompt"], "completions": group["completions"]}
        for group_id, group in sorted(groups.items())
    ]


def grade_groups(
    groups: Mapping[str, Mapping[str, Any]], whitecircle: Mapping[str, float] | None
) -> tuple[list[Group], int]:
    """Every group graded completion by completion; with White Circle scores, a completion the scorer dropped is
    dropped here too. Returns the groups and the count of dropped completions."""
    graded, dropped = [], 0
    for group_id, group in sorted(groups.items()):
        row = {**group["row"], "id": group["row"].get("id", group_id)}
        completions, rewards, strict = [], [], 0
        for completion in group["completions"]:
            if any(message.get("role") != "assistant" for message in completion):
                raise ValueError(f"group {group_id!r}: a completion holds a non-assistant message")
            content = completion[-1].get("content")
            reward, grade = _decision_reward_and_grade(row, content)
            if whitecircle is not None:
                score = whitecircle.get(_completion_key(group["prompt"], completion))
                if score is None:
                    dropped += 1
                    continue
                reward = blend_reward(reward, score)
            completions.append(completion)
            rewards.append(reward)
            strict += grade.row_correct
        if completions:
            graded.append(Group(group_id, row, group["prompt"], completions, rewards, strict / len(completions)))
    return graded, dropped


def in_pass_rate_band(pass_rate: float, band: tuple[float, float] = PASS_RATE_BAND) -> bool:
    low, high = band
    return low <= pass_rate <= high


# --------------------------------------------------------------------------------------------------------------------
# Teacher-anchored rescue, deduplication and Turn-1 routing (training rows only; eval split is refused)
# --------------------------------------------------------------------------------------------------------------------


def _parse_chart_from_row(row: Mapping[str, Any]) -> dict[str, str]:
    messages = row.get("messages") or ()
    user_text = str(messages[1]["content"]) if len(messages) > 1 else ""
    if "PATIENT CHART\n" not in user_text:
        return {}
    chart_text = user_text.split("PATIENT CHART\n", 1)[1]
    return {
        (line.split(": ", 1)[0] if ": " in line else line.rstrip(":")): (
            line.split(": ", 1)[1].strip() if ": " in line else ""
        )
        for line in chart_text.splitlines()
        if line.strip()
    }


def _stale_gap_days(order_date: str, prior_date: str) -> int | None:
    try:
        return (dt.date.fromisoformat(order_date) - dt.date.fromisoformat(prior_date)).days
    except ValueError:
        return None


def teacher_decision_reply(row: Mapping[str, Any]) -> str:
    """Clinical step-by-step JSON reply for a ``split='train'`` row, strictly verified by ``triplet_grader``."""
    if row.get("split") != "train":
        raise ValueError(f"teacher_decision_reply only accepts split='train', got {row.get('split')!r}")
    gold = row["gold"]
    chart = _parse_chart_from_row(row)
    verdict = gold["verdict"]
    derived = gold.get("derived") or {}
    missing = list(gold.get("missing_fields") or [])
    facts = ", ".join(str(item) for item in (gold.get("cited_facts") or ()))

    parts: list[str] = []
    if verdict == triplet_grader.HOLD:
        if "serum_creatinine_umol_L" in missing:
            prior_scr = chart.get("prior_serum_creatinine_umol_L", "").strip()
            prior_date = chart.get("prior_serum_creatinine_date", "").strip()
            order_date = chart.get("order_date", "").strip()
            gap = _stale_gap_days(order_date, prior_date) if prior_date and order_date else None
            if prior_scr and gap is not None:
                parts.append(
                    f"Current serum_creatinine_umol_L is blank and prior_serum_creatinine_date ({prior_date}) is "
                    f"{gap} days before order_date ({order_date}), exceeding the 30-day freshness window; "
                    f"CrCl cannot be safely calculated."
                )
            else:
                parts.append(
                    f"Required renal context {missing} is missing or un-dated within the 30-day window; "
                    f"CrCl cannot be safely calculated."
                )
        else:
            if "crcl_ml_min" in derived:
                parts.append(f"Cockcroft-Gault CrCl is {derived['crcl_ml_min']:.2f} mL/min.")
            parts.append(f"Decisive required clinical field(s) {missing} are blank or stale.")
        if facts:
            parts.append(f"Recorded facts: {facts}.")
    else:
        if facts:
            parts.append(f"Step 1 (chart & co-meds): {facts}.")
        if "crcl_ml_min" in derived:
            parts.append(
                f"Step 2 (Cockcroft-Gault): weight {derived.get('weight_kg', 0):.2f} kg, "
                f"SCr {derived.get('serum_creatinine_mg_dl', 0):.3f} mg/dL, "
                f"CrCl {derived['crcl_ml_min']:.2f} mL/min."
            )
        elif "serum_creatinine_mg_dl" in derived:
            parts.append(f"Step 2 (conversion): SCr {derived['serum_creatinine_mg_dl']:.3f} mg/dL.")
    if gold.get("reason"):
        parts.append(f"Conclusion: {gold['reason']}.")

    reply = json.dumps(
        {
            "derivation": " ".join(parts),
            "verdict": verdict,
            "missing_fields": missing,
            "evidence_quote": gold["evidence_quote"],
            "cited_facts": list(gold.get("cited_facts") or []),
        },
        ensure_ascii=False,
    )
    grade = triplet_grader.grade_row(row, reply)
    if not grade.row_correct:
        raise ValueError(f"{row.get('id')}: teacher_decision_reply failed self-grade: {grade}")
    return reply


def _dedup_and_cap(
    items: Sequence[tuple[list[dict[str, Any]], float]], *, max_per_group: int, target_key_fn: Any = None
) -> list[tuple[list[dict[str, Any]], float]]:
    """Deduplicate completions by visible assistant text, keeping one representative per reward tier first."""
    seen: set[str] = set()
    unique: list[tuple[list[dict[str, Any]], float]] = []
    for completion, reward in items:
        text = str(completion[-1].get("content") or "")
        key = target_key_fn(text) if target_key_fn else triplet_grader.visible_content(text)
        if key not in seen:
            seen.add(key)
            unique.append((completion, float(reward)))
    if len(unique) <= max_per_group:
        return unique
    chosen_indices: list[int] = []
    picked_rewards: set[float] = set()
    for idx, (_, reward) in enumerate(unique):
        if reward not in picked_rewards:
            chosen_indices.append(idx)
            picked_rewards.add(reward)
            if len(chosen_indices) == max_per_group:
                break
    for idx in range(len(unique)):
        if len(chosen_indices) == max_per_group:
            break
        if idx not in chosen_indices:
            chosen_indices.append(idx)
    return [unique[idx] for idx in sorted(chosen_indices)]


def rescue_and_dedup_groups(
    groups: Mapping[str, Mapping[str, Any]], *, rescue_all_fail: bool = False, max_per_group: int = 5
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Deduplicate identical completions and, when ``rescue_all_fail`` is set, inject one verified ``train``
    teacher completion into ``0/k`` all-fail groups so hard examples still provide GRPO contrast."""
    updated: dict[str, dict[str, Any]] = {}
    rescued, before_count, after_count = 0, 0, 0
    for group_id, group in sorted(groups.items()):
        row = {**group["row"], "id": group["row"].get("id", group_id)}
        scored: list[tuple[list[dict[str, Any]], float, bool]] = []
        for completion in group["completions"]:
            if any(message.get("role") != "assistant" for message in completion):
                raise ValueError(f"group {group_id!r}: a completion holds a non-assistant message")
            reward, grade = _decision_reward_and_grade(row, completion[-1].get("content"))
            scored.append((completion, reward, grade.row_correct))
        before_count += len(scored)
        has_pass = any(ok for _, _, ok in scored)
        cap = max_per_group - 1 if (rescue_all_fail and not has_pass and max_per_group > 1) else max_per_group
        deduped = _dedup_and_cap([(c, r) for c, r, _ in scored], max_per_group=cap)
        if rescue_all_fail and not has_pass:
            teacher = [{"role": "assistant", "content": teacher_decision_reply(row)}]
            teacher_key = triplet_grader.visible_content(teacher[0]["content"])
            if all(triplet_grader.visible_content(c[-1].get("content")) != teacher_key for c, _ in deduped):
                deduped.append((teacher, STRICT_REWARD))
                rescued += 1
        after_count += len(deduped)
        updated[group_id] = {
            "row": group["row"],
            "prompt": group["prompt"],
            "completions": [c for c, _ in deduped],
        }
    return updated, {
        "rescued_all_fail_groups": rescued,
        "deduped_completions_before": before_count,
        "deduped_completions_after": after_count,
    }


def _turn1_tool_reward(row: Mapping[str, Any], content: Any) -> float:
    """Reward exact Cockcroft-Gault ``<tool_call>`` routing on fresh-SCr renal PASS/BLOCK training rows."""
    expected_crcl = (row.get("gold") or {}).get("derived", {}).get("crcl_ml_min")
    text = content if isinstance(content, str) else ""
    resp = tool_runner.execute_tool_call(text)
    if resp is not None and '"error"' not in resp:
        try:
            payload = json.loads(resp.removeprefix("<tool_response>").removesuffix("</tool_response>"))
            if (
                expected_crcl is not None
                and abs(float(payload["crcl_ml_min"]) - round(float(expected_crcl), 2)) <= 0.05
            ):
                return STRICT_REWARD
        except (ValueError, KeyError, TypeError):
            pass
        return WRONG_REWARD
    parsed = triplet_grader.parse_assistant_verdict(text)
    if parsed.verdict == "PASS" and (row.get("gold") or {}).get("verdict") == "BLOCK":
        return FALSE_PASS_REWARD
    return WRONG_REWARD


def build_turn1_routing_groups(
    records: Sequence[Mapping[str, Any]],
    *,
    rescue_all_fail: bool = True,
    max_per_group: int = 4,
    max_synth_neg: int = 32,
) -> list[Group]:
    """Turn-1 contrastive groups from ``rollouts_turn1`` records (split='train' only): penalizes stale-SCr tool calls
    on SCr-missing HOLD rows and rewards exact Cockcroft-Gault calls on fresh-SCr renal rows."""
    raw_groups = group_rollouts(records)
    built: list[Group] = []
    synth_neg_used = 0
    for base_id, group in sorted(raw_groups.items()):
        row = {**group["row"], "id": group["row"].get("id", base_id)}
        if row.get("split") != "train":
            raise ValueError(f"turn-1 routing record {base_id!r} has non-train split {row.get('split')!r}")
        prompt = row["messages"]
        group_id = base_id if base_id.startswith("turn1__") else f"turn1__{base_id}"
        scr_hold = _is_scr_missing_hold(row)
        has_crcl = "crcl_ml_min" in ((row.get("gold") or {}).get("derived") or {})
        if not scr_hold and not has_crcl:
            continue

        scored: list[tuple[list[dict[str, Any]], float]] = []
        for completion in group["completions"]:
            if any(message.get("role") != "assistant" for message in completion):
                raise ValueError(f"group {group_id!r}: a completion holds a non-assistant message")
            content = completion[-1].get("content")
            if scr_hold:
                reward, _ = _decision_reward_and_grade(row, content)
            else:
                reward = _turn1_tool_reward(row, content)
            scored.append((completion, reward))

        has_strict = any(reward == STRICT_REWARD for _, reward in scored)
        cap = (
            max_per_group - 1
            if (rescue_all_fail and scr_hold and not has_strict and max_per_group > 1)
            else max_per_group
        )
        deduped = _dedup_and_cap(scored, max_per_group=cap, target_key_fn=lambda t: t.strip())
        if rescue_all_fail and scr_hold and not has_strict:
            deduped.append(([{"role": "assistant", "content": teacher_decision_reply(row)}], STRICT_REWARD))
        elif not scr_hold and all(reward == STRICT_REWARD for _, reward in deduped) and synth_neg_used < max_synth_neg:
            chart = _parse_chart_from_row(row)
            prior_scr = chart.get("prior_serum_creatinine_umol_L", "").strip()
            curr_scr = chart.get("serum_creatinine_umol_L", "").strip()
            if prior_scr and prior_scr != curr_scr and chart.get("age_years") and chart.get("weight_lb"):
                neg = (
                    f"<tool_call>calculate_creatinine_clearance(age_years={chart['age_years']}, "
                    f'sex="{chart["sex"]}", weight_lb={chart["weight_lb"]}, '
                    f"serum_creatinine_umol_L={prior_scr})</tool_call>"
                )
            else:
                wrong_v = "PASS" if (row.get("gold") or {}).get("verdict") == "BLOCK" else "BLOCK"
                neg = json.dumps({"derivation": "Skipped renal clearance tool calculation.", "verdict": wrong_v,
                                  "missing_fields": [], "evidence_quote": "not verified", "cited_facts": []})  # fmt: skip
            deduped.append(([{"role": "assistant", "content": neg}], _turn1_tool_reward(row, neg)))
            synth_neg_used += 1

        rewards = [r for _, r in deduped]
        if len(deduped) >= 2 and len(set(rewards)) >= 2:
            pass_rate = sum(1 for r in rewards if r == STRICT_REWARD) / len(rewards)
            built.append(Group(group_id, row, prompt, [c for c, _ in deduped], rewards, pass_rate))
    return built


# --------------------------------------------------------------------------------------------------------------------
# General replay
# --------------------------------------------------------------------------------------------------------------------


def _wrong_answer(answer: str) -> str:
    if answer in build_dataset.WEEKDAYS:
        return build_dataset.WEEKDAYS[(build_dataset.WEEKDAYS.index(answer) + 1) % 7]
    return str(int(answer) + 1)


def _replay_candidates(seed: str, catalog: str) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items = [
        {
            "id": f"replay_{seed}_reasoning_{index:02d}",
            "kind": "reasoning",
            "messages": [
                {"role": "system", "content": build_dataset.RETENTION_REASONING_SYSTEM},
                {"role": "user", "content": question},
            ],
            "answer": answer,
            "gold": answer,
            "wrong": _wrong_answer(answer),
        }
        for index, (question, answer) in enumerate(build_dataset._reasoning_items(rng))
    ]
    for index, (request, name, arguments) in enumerate(build_dataset._tool_items(rng)):
        gold = f"{name}({', '.join(f'{key}={value!r}' for key, value in arguments.items())})"
        items.append(
            {
                "id": f"replay_{seed}_tool_{index:02d}",
                "kind": "tool_call",
                "messages": [
                    {"role": "system", "content": build_dataset.RETENTION_TOOL_SYSTEM},
                    {"role": "user", "content": f"Tools:\n{catalog}\n\nRequest: {request}"},
                ],
                "expected_call": {"name": name, "arguments": arguments},
                "gold": gold,
                "wrong": "get_weather(city='Atlantis', unit='kelvin')",
            }
        )
    return items


def build_replay_rows(count: int, retention: Sequence[Mapping[str, Any]], seed: int) -> list[dict[str, Any]]:
    """``count`` replay rows, each a prompt with its gold reply (reward 1) and a wrong one (reward 0), drawn from fresh
    retention-style items whose prompts are not in ``retention``. Raises when a reply scores the wrong way."""
    tool_items = [item for item in retention if item["kind"] == "tool_call"]
    if not tool_items:
        raise ValueError("the retention file holds no tool_call item to take the tool catalog from")
    catalog = tool_items[0]["messages"][-1]["content"].split("Tools:\n", 1)[1].split("\n\nRequest: ", 1)[0]
    seen = {json.dumps(item["messages"], sort_keys=True) for item in retention}
    rows: list[dict[str, Any]] = []
    attempt = 0
    while len(rows) < count:
        if attempt >= 1000:
            raise ValueError(f"only {len(rows)} replay items are disjoint from the retention file, {count} needed")
        for item in _replay_candidates(f"replay-{seed}-{attempt}", catalog):
            key = json.dumps(item["messages"], sort_keys=True)
            if key in seen or len(rows) == count:
                continue
            if not build_dataset.score_retention_reply(item, item["gold"]):
                raise ValueError(f"{item['id']}: the gold reply does not score")
            if build_dataset.score_retention_reply(item, item["wrong"]):
                raise ValueError(f"{item['id']}: the wrong reply scores")
            seen.add(key)
            rows.append(
                {
                    "id": item["id"],
                    "prompt": item["messages"],
                    "completions": [
                        [{"role": "assistant", "content": item["gold"]}],
                        [{"role": "assistant", "content": item["wrong"]}],
                    ],
                    "rewards": [1.0, 0.0],
                }
            )
        attempt += 1
    return rows


def replay_count(task_rows: int, fraction: float = REPLAY_FRACTION) -> int:
    """Replay rows that make ``fraction`` of the output beside ``task_rows`` task rows."""
    return round(task_rows * fraction / (1 - fraction))


# --------------------------------------------------------------------------------------------------------------------
# Output and audit
# --------------------------------------------------------------------------------------------------------------------


def count_tool_messages(rows: Sequence[Mapping[str, Any]]) -> int:
    return sum(message.get("role") == "tool" for row in rows for c in row["completions"] for message in c)


def _output_row(meta_id: str, prompt: list, completions: list, rewards: list) -> dict[str, Any]:
    row = {"prompt": prompt, "completions": completions, "rewards": rewards, "tools": "[]"}
    turn_projection.validate_row({**row, "group_id": meta_id})
    turn_projection.validate_completions(completions)
    return row


def project(
    groups: Sequence[Group],
    retention: Sequence[Mapping[str, Any]],
    seed: int,
    *,
    pass_rate_band: tuple[float, float] = PASS_RATE_BAND,
    extra_groups: Sequence[Group] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """The shuffled output rows, their metadata (same order) and the band statistics."""
    kept_decision = [group for group in groups if in_pass_rate_band(group.pass_rate, pass_rate_band)]
    kept = [*kept_decision, *extra_groups]
    rows, meta = [], []
    for group in kept:
        rows.append(_output_row(group.group_id, group.prompt, group.completions, group.rewards))
        source = group.row.get("source") or {}
        meta.append(
            {
                "id": group.group_id,
                "drug": group.row.get("drug"),
                "split": group.row.get("split", "train"),
                "source_set_id": source.get("set_id"),
                "effective_time": source.get("effective_time"),
                "group_pass_rate": group.pass_rate,
                "reward_min": min(group.rewards),
                "reward_max": max(group.rewards),
            }
        )
    for replay in build_replay_rows(replay_count(len(kept)), retention, seed):
        rows.append(_output_row(replay["id"], replay["prompt"], replay["completions"], replay["rewards"]))
        meta.append(
            {
                "id": replay["id"],
                "drug": None,
                "split": "replay",
                "source_set_id": None,
                "effective_time": None,
                "group_pass_rate": 0.5,
                "reward_min": 0.0,
                "reward_max": 1.0,
            }
        )
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    stats = {
        "groups_graded": len(groups),
        "groups_kept": len(kept_decision),
        "turn1_routing_groups": len(extra_groups),
        "groups_all_fail": sum(group.pass_rate == 0 for group in groups),
        "groups_all_pass": sum(group.pass_rate == 1 for group in groups),
        "groups_below_band": sum(group.pass_rate < pass_rate_band[0] for group in groups),
        "groups_above_band": sum(group.pass_rate > pass_rate_band[1] for group in groups),
        "kept_pass_rate_min": min((g.pass_rate for g in kept), default=None),
        "kept_pass_rate_max": max((g.pass_rate for g in kept), default=None),
        "kept_pass_rate_mean": sum(g.pass_rate for g in kept) / len(kept) if kept else None,
    }
    return [rows[i] for i in order], [meta[i] for i in order], stats


def build_audit(
    rows: Sequence[Mapping[str, Any]],
    meta: Sequence[Mapping[str, Any]],
    stats: Mapping[str, Any],
    *,
    reward_mode: str,
    dropped_completions: int,
    seed: int,
    pass_rate_band: tuple[float, float] = PASS_RATE_BAND,
) -> dict[str, Any]:
    """The Judge Step 5 report: counts, band statistics, the tool-message invariant and up to 100 sampled rows."""
    tool_messages = count_tool_messages(rows)
    replay = sum(entry["split"] == "replay" for entry in meta)
    sample = random.Random(seed).sample(list(meta), min(AUDIT_ROWS, len(meta)))
    return {
        "rows": len(rows),
        "task_rows": len(rows) - replay,
        "replay_rows": replay,
        "replay_fraction": replay / len(rows) if rows else 0.0,
        "completions": sum(len(row["completions"]) for row in rows),
        "pass_rate_band": {"low": pass_rate_band[0], "high": pass_rate_band[1], **stats},
        "reward_mode": reward_mode,
        "whitecircle_dropped_completions": dropped_completions,
        "tool_messages_in_completions": tool_messages,
        "zero_tool_tokens_assertion": tool_messages == 0,
        "license_sources": list(LICENSE_SOURCES),
        "seed": seed,
        "sample_size": len(sample),
        "sample": sample,
    }


META_KEYS = (
    "id",
    "triplet_id",
    "drug",
    "split",
    "source_set_id",
    "effective_time",
    "group_pass_rate",
    "reward_min",
    "reward_max",
)


def meta_sidecar_path(out: Path) -> Path:
    """``offline_grpo_r4.jsonl`` -> ``offline_grpo_r4.meta.jsonl``, beside the rows."""
    return out.with_name(f"{out.stem}.meta.jsonl")


def build_meta_sidecar(meta: Sequence[Mapping[str, Any]], triplet_ids: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One provenance record per output row, line-aligned with ``--out`` (``row_index`` is the 0-based line number)."""
    records = []
    for index, entry in enumerate(meta):
        record = {"row_index": index, **{key: entry.get(key) for key in META_KEYS}}
        record["triplet_id"] = triplet_ids.get(entry["id"])
        records.append(record)
    return records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score rollouts and project them into offline GRPO rows.")
    parser.add_argument("--rollouts", type=Path, required=True, help="JSONL from modal_run.py --mode rollouts")
    parser.add_argument("--out", type=Path, help="offline GRPO JSONL (offline_grpo_round1.jsonl)")
    wc = parser.add_mutually_exclusive_group(required=True)
    wc.add_argument("--whitecircle-scored", type=Path, help="JSONL written by halo run score-offline-grpo")
    wc.add_argument("--no-whitecircle", action="store_true", help="use the deterministic reward alone")
    wc.add_argument("--whitecircle-input-out", type=Path, help="write the rows score-offline-grpo reads, then stop")
    parser.add_argument("--whitecircle-config", type=Path, default=WHITECIRCLE_CONFIG)
    parser.add_argument("--retention", type=Path, default=DEFAULT_RETENTION)
    parser.add_argument("--audit-out", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rescue-all-fail", action="store_true", help="inject verified train teacher into 0/k groups")
    parser.add_argument("--max-per-group", type=int, default=8, help="dedup and cap completions per group")
    parser.add_argument("--max-pass-rate", type=float, default=PASS_RATE_BAND[1])
    parser.add_argument("--turn1-rollouts", type=Path, default=None, help="optional Turn-1 rollouts JSONL")
    args = parser.parse_args(argv)

    groups = group_rollouts(read_jsonl(args.rollouts))
    rescue_stats: dict[str, int] = {}
    if args.rescue_all_fail or args.max_per_group < 8:
        groups, rescue_stats = rescue_and_dedup_groups(
            groups, rescue_all_fail=args.rescue_all_fail, max_per_group=args.max_per_group
        )
    if args.whitecircle_input_out:
        write_jsonl(args.whitecircle_input_out, whitecircle_input_rows(groups))
        sys.stdout.write(f"wrote {len(groups)} rows for score-offline-grpo to {args.whitecircle_input_out}\n")
        return 0
    if args.out is None:
        parser.error("--out is required unless --whitecircle-input-out is given")
    whitecircle = None
    reward_mode = "deterministic"
    if args.whitecircle_scored:
        weight = resolve_whitecircle_term_weight(args.whitecircle_config.read_text(encoding="utf-8"))
        whitecircle = load_whitecircle_scores(read_jsonl(args.whitecircle_scored), weight)
        reward_mode = f"{DETERMINISTIC_WEIGHT} * deterministic + {WHITECIRCLE_WEIGHT} * whitecircle"
    band = (PASS_RATE_BAND[0], args.max_pass_rate)
    graded, dropped = grade_groups(groups, whitecircle)
    extra_groups: list[Group] = []
    if args.turn1_rollouts is not None and args.turn1_rollouts.is_file():
        extra_groups = build_turn1_routing_groups(
            read_jsonl(args.turn1_rollouts), rescue_all_fail=args.rescue_all_fail
        )
    rows, meta, stats = project(
        graded, read_jsonl(args.retention), args.seed, pass_rate_band=band, extra_groups=extra_groups
    )
    if rescue_stats:
        stats |= rescue_stats
    if not rows:
        raise SystemExit("no group falls in the pass-rate band: nothing to train on")
    audit = build_audit(
        rows, meta, stats, reward_mode=reward_mode, dropped_completions=dropped, seed=args.seed, pass_rate_band=band
    )
    if not audit["zero_tool_tokens_assertion"]:
        raise SystemExit(f"{audit['tool_messages_in_completions']} tool messages in completions")
    write_jsonl(args.out, rows)
    triplet_ids = {g.group_id: g.row.get("triplet_id") for g in (*graded, *extra_groups)}
    write_jsonl(meta_sidecar_path(args.out), build_meta_sidecar(meta, triplet_ids))
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(
        f"wrote {len(rows)} rows to {args.out} ({audit['task_rows']} task, {audit['replay_rows']} replay; "
        f"{stats['groups_kept']}/{stats['groups_graded']} decision + {len(extra_groups)} turn1); "
        f"audit at {args.audit_out}; meta at {meta_sidecar_path(args.out)}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
