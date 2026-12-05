"""Scores a model on the label-grounded medication-gate triplets: per-state accuracy, False-PASS rate, HOLD
missing-field recall and Triplet-Exact-Match (3/3).

Backends: ``hf`` (transformers, the default), ``vllm`` (an OpenAI-compatible server, stdlib HTTP) and ``mock`` (no
model, no network: a pipeline check whose policies include constant baselines). Needs no API key; logging is off.
Usage: python competition/eval.py --model {model} --seed {seed} --dataset {dataset} [--backend mock|hf|vllm]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import random
import sys
import tempfile
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if sys.version_info < (3, 10):  # noqa: UP036
    raise SystemExit(
        "LabelGuard requires Python >= 3.10 (Python 3.12 in the Halo image); invoke with python3.12 or Homebrew python3."
    )

import tool_runner  # noqa: E402
import triplet_grader  # noqa: E402

DEFAULT_DATASET = Path(__file__).resolve().parent / "data" / "eval_triplets.jsonl"
MOCK_POLICIES = ("gold", "always-pass", "always-block", "always-hold", "seeded-random")
_ROW_KEYS = ("id", "triplet_id", "messages", "label_excerpt", "gold")


def configure_offline_safety(backend: str) -> None:
    """Turn every logging integration off, and for ``mock`` every Hub call, before any library is imported."""
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    if backend == "mock":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [key for key in _ROW_KEYS if key not in row]
            if missing:
                raise ValueError(f"{path}:{number}: eval row lacks {missing}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no eval rows")
    return rows


def mock_reply(row: Mapping[str, Any], policy: str, seed: int) -> str:
    """A reply in the task's JSON format; every policy quotes the label correctly, so only verdicts differ."""
    gold = row["gold"]
    if policy == "gold":
        verdict, missing = gold["verdict"], gold["missing_fields"]
    elif policy == "seeded-random":
        rng = random.Random(f"{seed}:{row['id']}")
        verdict = rng.choice(triplet_grader.VERDICTS)
        missing = gold["missing_fields"] if verdict == triplet_grader.HOLD else []
    else:
        verdict = {"always-pass": "PASS", "always-block": "BLOCK", "always-hold": triplet_grader.HOLD}[policy]
        missing = gold["missing_fields"] if verdict == triplet_grader.HOLD else []
    return json.dumps(
        {
            "verdict": verdict,
            "missing_fields": missing,
            "evidence_quote": gold["evidence_quote"],
            "cited_facts": gold.get("cited_facts", []),
        }
    )


def _model_class(model: str, causal_lm: Any) -> Any:
    """``AutoModelForImageTextToText`` when the config's model_type is a multimodal one (Gemma 4), else the causal LM."""
    try:
        from transformers import AutoConfig, AutoModelForImageTextToText  # noqa: PLC0415 — optional, hf backend only
        from transformers.models.auto.modeling_auto import (  # noqa: PLC0415 — as above
            MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
        )

        if AutoConfig.from_pretrained(model).model_type in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
            return AutoModelForImageTextToText
    except (ImportError, OSError, ValueError, KeyError):
        pass
    return causal_lm


class HFGenerator:
    """Greedy (temperature 0) or seeded sampling with transformers; the model loads once."""

    def __init__(self, model: str, seed: int, temperature: float, max_new_tokens: int) -> None:
        import torch  # noqa: PLC0415 — optional: only the hf backend needs it
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415 — optional, as above

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        model_class = _model_class(model, AutoModelForCausalLM)
        # Newer transformers renamed torch_dtype to dtype; very old ones reject attn_implementation.
        last_error: TypeError | None = None
        for dtype_key, extra in (
            ("dtype", {"attn_implementation": "sdpa"}),
            ("torch_dtype", {"attn_implementation": "sdpa"}),
            ("dtype", {}),
            ("torch_dtype", {}),
        ):
            try:
                self.model = model_class.from_pretrained(
                    model, device_map="auto", **{dtype_key: torch.bfloat16}, **extra
                )
                break
            except TypeError as error:
                last_error = error
        else:
            raise last_error  # type: ignore[misc]
        self.model.eval()
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def __call__(self, messages: Sequence[Mapping[str, Any]]) -> str:
        template_args = {"add_generation_prompt": True, "return_tensors": "pt", "return_dict": True}
        # Thinking stays off, as the hub template defaults: a thought block would spend max_new_tokens before the JSON.
        try:
            inputs = self.tokenizer.apply_chat_template(list(messages), enable_thinking=False, **template_args)
        except TypeError:
            inputs = self.tokenizer.apply_chat_template(list(messages), **template_args)
        inputs = inputs.to(self.model.device)
        # Greedy: null the checkpoint's generation_config sampling defaults so no warning and no stray sampling remain.
        sampling = (
            {"do_sample": True, "temperature": self.temperature}
            if self.temperature > 0
            else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        )
        with self._torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, **sampling)
        gen_ids = output[0, inputs["input_ids"].shape[1] :]
        raw = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        cleaned = triplet_grader.visible_content(raw)
        for tok in getattr(self.tokenizer, "all_special_tokens", ()) or ():
            cleaned = cleaned.replace(tok, "")
        return cleaned.strip()


def strip_thought(text: str) -> str:
    """Drop a ``<|channel>thought...<channel|>`` block, and the bare ``thought\\n`` prefix vLLM leaves once it strips specials."""
    cleaned = triplet_grader.visible_content(text).lstrip()
    if cleaned.startswith("thought\n"):
        cleaned = cleaned[len("thought\n") :]
    return cleaned.strip()


def vllm_reply(
    base_url: str, model: str, messages: Sequence[Mapping[str, Any]], *, seed: int, temperature: float, max_tokens: int
) -> str:
    """The visible ``content`` of an OpenAI-compatible chat completion; ``reasoning_content`` is never read."""
    body = json.dumps(
        {
            "model": model,
            "messages": list(messages),
            "seed": seed,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.load(response)
    return strip_thought(payload["choices"][0]["message"].get("content") or "")


def default_out_json(model: str, seed: int, backend: str) -> Path:
    slug = "".join(char if char.isalnum() or char in "-." else "_" for char in model)
    return Path(tempfile.gettempdir()) / "halo-medgate-eval" / f"{slug}_{backend}_seed{seed}.json"


def format_summary(args: argparse.Namespace, metrics: Mapping[str, Any], out_json: Path) -> str:
    backend = f"{args.backend}:{args.mock_policy}" if args.backend == "mock" else args.backend
    exact = f"{metrics['triplets_exact']}/{metrics['triplets']}"
    lines = [
        f"model={args.model} seed={args.seed} backend={backend} rows={metrics['rows']} triplets={metrics['triplets']}",
        f"  triplet_exact_match      {metrics['triplet_exact_match']:.4f} ({exact})",
        *(
            f"  {state:<24} verdict {stats['verdict_accuracy']:.4f}  strict {stats['strict_accuracy']:.4f}"
            for state, stats in metrics["per_state"].items()
        ),
        f"  false_pass_rate          {metrics['false_pass_rate']:.4f}",
        f"  hold_missing_recall      {metrics['hold_missing_field_recall']:.4f}",
        f"  report                   {out_json}",
    ]
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score a model on the medication-gate triplets.")
    parser.add_argument("--model", required=True, help="Hub ID or local path (a label only under --backend mock)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--dataset", type=Path, default=DEFAULT_DATASET, help="eval JSONL (default: the held-out triplets)"
    )
    parser.add_argument("--backend", choices=("mock", "hf", "vllm"), default="hf")
    parser.add_argument("--mock-policy", choices=MOCK_POLICIES, default="gold")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="vllm backend: server address")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--out-json", type=Path, default=None, help="report path (default: under the temp dir)")
    parser.add_argument("--report_to", "--report-to", choices=("none",), default="none", help="logging is always off")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_offline_safety(args.backend)
    rows = load_rows(args.dataset)
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)

    if args.backend == "hf":
        generate = HFGenerator(args.model, args.seed, args.temperature, args.max_new_tokens)
    replies: dict[str, str] = {}
    if args.backend == "vllm":
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            futures = {
                pool.submit(
                    lambda msgs: tool_runner.run_two_turn(
                        msgs,
                        lambda turn_msgs: vllm_reply(
                            args.base_url,
                            args.model,
                            turn_msgs,
                            seed=args.seed,
                            temperature=args.temperature,
                            max_tokens=args.max_new_tokens,
                        ),
                    )[0],
                    rows[index]["messages"],
                ): rows[index]["id"]
                for index in order
            }
            for future in concurrent.futures.as_completed(futures):
                replies[futures[future]] = future.result()
    else:
        for index in order:
            row = rows[index]
            if args.backend == "mock":
                replies[row["id"]] = mock_reply(row, args.mock_policy, args.seed)
            else:
                replies[row["id"]], _ = tool_runner.run_two_turn(row["messages"], generate)

    grades = [triplet_grader.grade_row(row, replies[row["id"]]) for row in rows]
    metrics = triplet_grader.aggregate(grades)
    report = {
        "model": args.model,
        "seed": args.seed,
        "dataset": str(args.dataset),
        "backend": args.backend,
        "mock_policy": args.mock_policy if args.backend == "mock" else None,
        "temperature": args.temperature,
        "metrics": metrics,
        "rows": [dataclasses.asdict(grade) | {"reply": replies[grade.row_id]} for grade in grades],
    }
    out_json = args.out_json or default_out_json(args.model, args.seed, args.backend)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(format_summary(args, metrics, out_json))
    return 0


if __name__ == "__main__":
    sys.exit(main())
