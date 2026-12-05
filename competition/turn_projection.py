"""Projects multi-turn tool-use rollouts into single-turn rows for Halo's offline GRPO (``prompt``, ``completions``,
``rewards``), every completion holding assistant messages only.

``OfflineGRPOTrainer`` trains every token of ``template(prompt + completion)`` past the prompt, so a tool message
inside a completion would train the policy to write tool outputs. The projection keeps tool output in the prompt and
refuses any completion with a non-assistant message.
"""

import argparse
import json
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

Mode = Literal["decision_turn", "tool_routing"]
# The decision turn is the task; tool routing keeps the call habit. Fractions are of output rows (groups).
DEFAULT_DECISION_FRACTION = 0.8


def validate_completions(completions: Any) -> None:
    """Raise ``ValueError`` unless ``completions`` is a non-empty list of non-empty lists of assistant messages."""
    if not isinstance(completions, list) or not completions:
        raise ValueError("completions must be a non-empty list of completions")
    for index, completion in enumerate(completions):
        if not isinstance(completion, list) or not completion:
            raise ValueError(f"completion {index} must be a non-empty list of messages")
        for message in completion:
            role = message.get("role") if isinstance(message, Mapping) else None
            if role != "assistant":
                raise ValueError(
                    f"completion {index} holds a {role!r} message: offline GRPO trains every completion token, so "
                    f"only assistant messages may appear there; move tool output into the prompt"
                )


def validate_row(row: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` on a row offline GRPO would mis-train: an empty prompt, a prompt ending on an assistant
    turn, non-assistant completions, or a reward count other than the completion count."""
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt:
        raise ValueError(f"row {row.get('group_id')!r}: prompt must be a non-empty list of messages")
    if prompt[-1].get("role") == "assistant":
        raise ValueError(
            f"row {row.get('group_id')!r}: prompt ends on an assistant turn; the completion would continue it"
        )
    validate_completions(row.get("completions"))
    rewards = row.get("rewards")
    if not isinstance(rewards, list) or len(rewards) != len(row["completions"]):
        raise ValueError(f"row {row.get('group_id')!r}: needs exactly one reward per completion")
    for reward in rewards:
        if isinstance(reward, bool) or not isinstance(reward, int | float):
            raise ValueError(f"row {row.get('group_id')!r}: reward {reward!r} is not a number")


def _has_tool_calls(message: Mapping[str, Any]) -> bool:
    return bool(message.get("tool_calls"))


def validate_episode(episode: Mapping[str, Any]) -> None:
    """Raise unless the episode is ``[system?, user, assistant(tool_calls), tool+, assistant(verdict)]``."""
    messages = episode.get("messages")
    if not isinstance(messages, list):
        raise ValueError(f"episode {episode.get('episode_id')!r}: messages must be a list")
    roles = [message.get("role") for message in messages]
    start = 1 if roles[:1] == ["system"] else 0
    body = roles[start:]
    tools = body[2:-1]
    shape_ok = (
        len(body) >= 4
        and body[0] == "user"
        and body[1] == "assistant"
        and _has_tool_calls(messages[start + 1])
        and tools
        and all(role == "tool" for role in tools)
        and body[-1] == "assistant"
        and not _has_tool_calls(messages[-1])
    )
    if not shape_ok:
        raise ValueError(
            f"episode {episode.get('episode_id')!r}: roles {roles} are not "
            f"[system?, user, assistant(tool_calls), tool+, assistant(verdict)]"
        )
    if "group_id" not in episode:
        raise ValueError(f"episode {episode.get('episode_id')!r}: needs a group_id (episodes from one prompt)")


def _tools_column(episode: Mapping[str, Any]) -> str:
    return json.dumps(episode.get("tools") or [], sort_keys=True)


def _reward(episode: Mapping[str, Any], key: str) -> float:
    value = episode.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"episode {episode.get('episode_id')!r}: {key} must be a number, got {value!r}")
    return float(value)


def _row(prompt: list, completions: list, rewards: list, group_id: str, mode: Mode, tools: str) -> dict[str, Any]:
    # group_id is provenance only: the trainer derives its own group from the row index.
    row = {
        "prompt": prompt,
        "completions": completions,
        "rewards": rewards,
        "group_id": group_id,
        "mode": mode,
        "tools": tools,
    }
    validate_row(row)
    return row


def project_decision_turn(episodes: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per (group, exact tool-turn prefix): the prompt holds everything through the tool output, each
    completion is one final assistant verdict, rewarded by ``reward``. Episodes whose prefixes differ never share a
    group, since their advantages would compare different contexts."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for episode in episodes:
        validate_episode(episode)
        prefix = list(episode["messages"][:-1])
        key = (str(episode["group_id"]), json.dumps(prefix, sort_keys=True))
        group = groups.setdefault(key, {"prompt": prefix, "completions": [], "rewards": [], "tools": None})
        tools = _tools_column(episode)
        if group["tools"] not in (None, tools):
            raise ValueError(f"group {episode['group_id']!r}: episodes of one prompt carry different tools")
        group["tools"] = tools
        group["completions"].append([dict(episode["messages"][-1])])
        group["rewards"].append(_reward(episode, "reward"))
    counters: dict[str, int] = {}
    rows = []
    for (group_id, _), group in groups.items():
        index = counters[group_id] = counters.get(group_id, -1) + 1
        rows.append(
            _row(
                group["prompt"],
                group["completions"],
                group["rewards"],
                f"{group_id}/decision_turn/{index}",
                "decision_turn",
                group["tools"],
            )
        )
    return rows


def project_tool_routing(episodes: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per group: the prompt is the opening chart turn(s), each completion the first assistant turn (the tool
    call), rewarded by ``routing_reward``. Raises when one group's episodes open with different prompts."""
    groups: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        validate_episode(episode)
        messages = episode["messages"]
        first_assistant = next(i for i, message in enumerate(messages) if message.get("role") == "assistant")
        prompt = list(messages[:first_assistant])
        group_id = str(episode["group_id"])
        group = groups.setdefault(
            group_id, {"prompt": prompt, "completions": [], "rewards": [], "tools": _tools_column(episode)}
        )
        if group["prompt"] != prompt or group["tools"] != _tools_column(episode):
            raise ValueError(f"group {group_id!r}: episodes open with different prompts or tools")
        group["completions"].append([dict(messages[first_assistant])])
        group["rewards"].append(_reward(episode, "routing_reward"))
    return [
        _row(g["prompt"], g["completions"], g["rewards"], f"{group_id}/tool_routing/0", "tool_routing", g["tools"])
        for group_id, g in groups.items()
    ]


def mix_rows(
    decision_rows: Sequence[dict[str, Any]],
    routing_rows: Sequence[dict[str, Any]],
    *,
    decision_fraction: float = DEFAULT_DECISION_FRACTION,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """The largest deterministic mix with ``decision_fraction`` of its rows from ``decision_rows`` (rounded to whole
    rows), the rest from ``routing_rows``, shuffled with ``seed``."""
    if not 0 < decision_fraction < 1:
        raise ValueError(f"decision_fraction must be in (0, 1), got {decision_fraction}")
    rng = random.Random(seed)
    ratio = (1 - decision_fraction) / decision_fraction
    n_decision, n_routing = len(decision_rows), round(len(decision_rows) * ratio)
    if n_routing > len(routing_rows):
        n_routing = len(routing_rows)
        n_decision = min(len(decision_rows), round(n_routing / ratio))
    picked = rng.sample(list(decision_rows), n_decision) + rng.sample(list(routing_rows), n_routing)
    rng.shuffle(picked)
    for row in picked:
        validate_row(row)
    return picked


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project tool-use rollouts into offline GRPO rows.")
    parser.add_argument("--episodes", type=Path, required=True, help="JSONL of rollout episodes")
    parser.add_argument("--out", type=Path, required=True, help="JSONL of offline GRPO rows")
    parser.add_argument("--decision-fraction", type=float, default=DEFAULT_DECISION_FRACTION)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    episodes = read_jsonl(args.episodes)
    rows = mix_rows(
        project_decision_turn(episodes),
        project_tool_routing(episodes),
        decision_fraction=args.decision_fraction,
        seed=args.seed,
    )
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    modes = [row["mode"] for row in rows]
    sys.stdout.write(
        f"wrote {len(rows)} rows to {args.out}: {modes.count('decision_turn')} decision_turn, "
        f"{modes.count('tool_routing')} tool_routing\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
