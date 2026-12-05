"""Ephemeral Modal runs of the medication-gate pipeline: spike, rollouts, train (+ merge) and eval.

Never ``modal deploy`` or ``modal serve`` this file: every mode is one ``modal run`` that ends with its app.
The local ``competition/`` folder is mounted at ``/workspace/competition`` at container start, so a run reads the
current configs, data and ``eval.py``; Halo itself is the 1.3.0 the image holds at ``/workspace``.

    modal run competition/modal_run.py --mode spike    [--gpu H100] [--ep 2] [--eval-dataset <jsonl>]
    modal run competition/modal_run.py --mode rollouts --prompts competition/data/<train prompts>.jsonl
    modal run competition/modal_run.py --mode train    [--gpu H100] [--ep 2] [--push-to-hub --hub-model-id <id>]
    modal run competition/modal_run.py --mode eval     --eval-dataset competition/data/<eval>.jsonl
    modal run competition/modal_run.py --mode prepare  [--rollouts-file <jsonl>] [--whitecircle-scored <jsonl>]
    modal run competition/modal_run.py --mode recover-r4   # CPU only: look for the cached R4 training rows on the volume
    modal run competition/modal_run.py --mode hf-eval  [--gpu H200] [--hub-model-id <id>]  # eval.py --backend hf, 3 seeds
    # any of rollouts / score / train / eval take --round-tag <tag> (artifacts are namespaced and never overwritten
    # without --overwrite) and rollouts takes --routing gold_free|scr_hold
    python competition/modal_run.py --dry-run          # local: compile, AST and path checks; no Modal call
    python competition/modal_run.py --prepare [--whitecircle-scored <jsonl>]  # local: score_and_project.py only
"""

import argparse
import ast
import concurrent.futures
import dataclasses
import hashlib
import json
import logging
import os
import py_compile
import random
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")  # read when the client builds the images

import modal  # noqa: E402 — the builder version above must be set first

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

LOCAL_COMPETITION = Path(__file__).resolve().parent
REMOTE_REPO = Path("/workspace")
REMOTE_COMPETITION = REMOTE_REPO / "competition"
MNT = Path("/mnt/halo")
RUN_ROOT = MNT / "labelguard"
TRAIN_DIR = RUN_ROOT / "train"
RESULTS = RUN_ROOT / "results"

BASE_MODEL = "google/gemma-4-26B-A4B-it"
TUNED_NAME = "labelguard-merged"
CONFIG = "competition/configs/offline_grpo_gemma4.yaml"
SFT_CONFIG = "competition/configs/sft_gemma4_r7.yaml"
DPO_CONFIG = "competition/configs/dpo_gemma4_r12.yaml"
OFFLINE_SCRIPT = "scripts/training/grpo/offline.py"
SFT_SCRIPT = "scripts/training/sft.py"
DPO_SCRIPT = "scripts/training/preference/dpo.py"
MERGE_SCRIPT = "scripts/after_training/merge_peft_adapters.py"
EVAL_SCRIPT = "competition/eval.py"
DEFAULT_EVAL_DATASET = "competition/data/smoke_triplets.jsonl"  # spike only: a pipeline check
HELD_OUT_EVAL_DATASET = "competition/data/eval_triplets.jsonl"
SEEDS = (42, 43, 44)
GLOBAL_ROWS_PER_STEP = 64  # ranks x per_device_train_batch_size (1) x gradient_accumulation_steps, any EP
MAX_MODEL_LEN = 8192  # max_prompt_length 7168 + max_completion_length 1024
MAX_PROMPT_TOKENS = 7168
SPIKE_TRIPLETS = 50
RETENTION_DATASET = "competition/data/eval_retention.jsonl"
RETENTION_MAX_TOKENS = 512
PREPARE_SCRIPT = "competition/score_and_project.py"
LOCAL_ROLLOUTS = "competition/results/rollouts.jsonl"
VLLM_PORT = 8000
ROUTINGS = ("gold_free", "scr_hold")
FROZEN_SHIP_REPO = "DrZayed/labelguard-gemma4-26b-a4b-r12-dpo"  # frozen shipped R12 DPO checkpoint
R4_HUB_REPO = FROZEN_SHIP_REPO  # legacy symbol alias kept for merge guard & tests
R4_ROWS, R4_TASK_ROWS, R4_REPLAY_ROWS, R4_COMPLETIONS = 91, 77, 14, 644
R4_TRAIN_DIR = "20261202-140706"

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
RUNTIME_ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HALO_IN_CONTAINER": "1",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "WANDB_MODE": "disabled",
    "WANDB_DISABLED": "true",
    "DO_NOT_TRACK": "1",
}
MOUNT_IGNORE = ["**/__pycache__/**", "results/**", "trajectories_bundle.tar.gz", "hf_space/**", "**/*.log"]

app = modal.App("labelguard-medgate")

halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(RUNTIME_ENV)
    .add_local_dir(LOCAL_COMPETITION, str(REMOTE_COMPETITION), ignore=MOUNT_IGNORE)
)
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .env(RUNTIME_ENV)
    .add_local_dir(LOCAL_COMPETITION, str(REMOTE_COMPETITION), ignore=MOUNT_IGNORE)
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")


# --------------------------------------------------------------------------------------------------------------------
# Shared container helpers
# --------------------------------------------------------------------------------------------------------------------


def _prepare_dirs() -> None:
    for subdir in ("hf/datasets", "tmp", "labelguard/results", "labelguard/train"):
        (MNT / subdir).mkdir(parents=True, exist_ok=True)


def _check_tag(round_tag: str) -> str:
    """A round tag is empty (the legacy round-1 names) or ``[A-Za-z0-9_]+``, so every file name stays predictable."""
    if round_tag and not all(char.isalnum() or char == "_" for char in round_tag):
        raise ValueError(f"--round-tag {round_tag!r} must be letters, digits and underscores only")
    return round_tag


def _rollouts_name(round_tag: str) -> str:
    return f"rollouts_{round_tag}.jsonl" if round_tag else "rollouts.jsonl"


def _turn1_rollouts_name(round_tag: str) -> str:
    return f"rollouts_turn1_{round_tag}.jsonl" if round_tag else "rollouts_turn1.jsonl"


def _grpo_name(round_tag: str) -> str:
    return f"offline_grpo_{round_tag}.jsonl" if round_tag else "offline_grpo_round1.jsonl"


def _meta_name(round_tag: str) -> str:
    return f"offline_grpo_{round_tag}.meta.jsonl" if round_tag else "offline_grpo_round1.meta.jsonl"


def _audit_name(round_tag: str) -> str:
    return f"step5_audit_{round_tag}.json" if round_tag else "step5_audit_sample.json"


def _wc_scored_name(round_tag: str) -> str:
    return f"wc_scored_{round_tag}.jsonl" if round_tag else "wc_scored.jsonl"


def _merged_dir(round_tag: str) -> Path:
    return RUN_ROOT / (f"merged_ckpt_{round_tag}" if round_tag else "merged_ckpt")


def _eval_tag(target: str, round_tag: str) -> str:
    """``base`` / ``tuned`` plus the round: the ``<tag>`` of ``eval_<tag>_seed42.json``."""
    return f"{target}_{round_tag}" if round_tag else target


_THOUGHT_BLOCK = re.compile(r"<\|channel>thought.*?(?:<channel\|>|\Z)", re.DOTALL | re.IGNORECASE)


def _strip_thought(text: str) -> str:
    """Drop a ``<|channel>thought...<channel|>`` block and the bare ``thought\\n`` prefix vLLM leaves once it strips the
    special tokens, as ``eval.py`` does; text without either is returned unchanged."""
    cleaned = _THOUGHT_BLOCK.sub("", text)
    if cleaned.lstrip().startswith("thought\n"):
        cleaned = cleaned.lstrip()[len("thought\n") :]
    return cleaned if cleaned != text else text


def _skips_tool_turn(row: dict, routing: str) -> bool:
    """``scr_hold`` (round 4): a HOLD that lacks the serum creatinine gets no tool turn. ``gold_free``: never, so no
    rollout depends on the gold label and the routing matches ``tool_runner.run_two_turn`` as ``eval.py`` runs it."""
    if routing != "scr_hold":
        return False
    gold = row.get("gold", {})
    return gold.get("verdict") == "HOLD_MISSING_CONTEXT" and "serum_creatinine_umol_L" in gold.get(
        "missing_fields", []
    )


def _feeds_tool_response(tool_resp: str | None, routing: str) -> bool:
    """``gold_free``: any tool response, an error one included, becomes the turn-2 context (as in ``run_two_turn``);
    ``scr_hold`` keeps the round-4 rule of dropping responses that carry an error."""
    if tool_resp is None:
        return False
    return routing == "gold_free" or '"error"' not in tool_resp


def _refuse_overwrite(paths: list[Path], round_tag: str, overwrite: bool) -> None:
    """A round-tagged artifact that already exists and is not empty is never replaced silently."""
    if not round_tag or overwrite:
        return
    existing = [str(path) for path in paths if path.is_file() and path.stat().st_size > 0]
    if existing:
        raise SystemExit(f"refusing to overwrite {existing}: pass --overwrite, or use a new --round-tag")


def _run(cmd: list[str], cwd: Path = REMOTE_REPO) -> None:
    logger.info("+ %s", shlex.join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _triplet_subset(rows: list[dict], n_triplets: int, seed: int) -> list[dict]:
    """Every row of ``n_triplets`` triplets drawn with ``seed``: a triplet is scored whole or not at all."""
    triplet_ids = sorted({row["triplet_id"] for row in rows})
    keep = set(random.Random(seed).sample(triplet_ids, min(n_triplets, len(triplet_ids))))
    return [row for row in rows if row["triplet_id"] in keep]


class VLLMServer:
    """One OpenAI-compatible vLLM server on this container's GPU, thinking off by default, for ``eval.py``."""

    def __init__(self, model: str, served_name: str) -> None:
        self.served_name = served_name
        cmd = [
            "vllm", "serve", model,
            "--served-model-name", served_name,
            "--port", str(VLLM_PORT),
            "--max-model-len", str(MAX_MODEL_LEN),
            "--default-chat-template-kwargs", json.dumps({"enable_thinking": False}),
        ]  # fmt: skip
        logger.info("+ %s", shlex.join(cmd))
        self.process = subprocess.Popen(cmd)
        self.base_url = f"http://127.0.0.1:{VLLM_PORT}/v1"

    def __enter__(self) -> "VLLMServer":
        deadline = time.monotonic() + 45 * 60
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"vllm serve exited with code {self.process.returncode} before it was ready")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=5) as response:
                    if response.status == 200:
                        return self
            except OSError:
                pass
            time.sleep(10)
        self.process.kill()
        raise TimeoutError("vllm serve was not healthy within 45 minutes")

    def __exit__(self, *exc: object) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.process.kill()


def _eval_seeds(server: VLLMServer, dataset: Path, tag: str, seeds: tuple[int, ...]) -> dict[str, str]:
    reports = {}
    for seed in seeds:
        out = RESULTS / f"eval_{tag}_seed{seed}.json"
        _run(
            [
                "python3", EVAL_SCRIPT,
                "--model", server.served_name, "--seed", str(seed), "--dataset", str(dataset),
                "--backend", "vllm", "--base-url", server.base_url, "--report_to", "none", "--out-json", str(out),
            ]
        )  # fmt: skip
        reports[out.name] = out.read_text(encoding="utf-8")
    return reports


def _chat(server: VLLMServer, messages: list[dict], seed: int, max_tokens: int) -> str:
    """One greedy reply from the container's own vLLM server; the only request ``--mode eval`` sends."""
    body = json.dumps(
        {"model": server.served_name, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens,
         "seed": seed, "chat_template_kwargs": {"enable_thinking": False}}
    ).encode()  # fmt: skip
    request = urllib.request.Request(
        f"{server.base_url}/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return _strip_thought(json.load(response)["choices"][0]["message"].get("content") or "")


def _chat_choices(
    server: VLLMServer, messages: list[dict], *, n: int, temperature: float, max_tokens: int, seed: int
) -> list[tuple[str, str]]:
    """Return ``(content, finish_reason)`` for ``n`` choices from the container's vLLM server."""
    body = json.dumps(
        {
            "model": server.served_name,
            "messages": messages,
            "n": n,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    request = urllib.request.Request(
        f"{server.base_url}/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        payload = json.load(response)
    return [
        (_strip_thought(choice["message"].get("content") or ""), choice.get("finish_reason") or "stop")
        for choice in payload["choices"]
    ]


def _retention(server: VLLMServer, tag: str, seed: int) -> dict[str, str]:
    """Greedy accuracy on the offline retention set (original reasoning and BFCL-style tool-call items), scored by
    ``build_dataset.score_retention_reply``: the general-capability regression check beside the task eval."""
    sys.path.insert(0, str(REMOTE_COMPETITION))
    import build_dataset  # noqa: PLC0415 — the competition modules import from their folder

    graded = []
    for item in _read_jsonl(REMOTE_REPO / RETENTION_DATASET):
        reply = _chat(server, item["messages"], seed, RETENTION_MAX_TOKENS)
        graded.append({"id": item["id"], "kind": item["kind"], "reply": reply,
                       "correct": build_dataset.score_retention_reply(item, reply)})  # fmt: skip
    by_kind = {}
    for kind in sorted({row["kind"] for row in graded}):
        rows = [row for row in graded if row["kind"] == kind]
        by_kind[kind] = {"n": len(rows), "accuracy": sum(row["correct"] for row in rows) / len(rows)}
    correct = sum(row["correct"] for row in graded)
    report = {
        "model": server.served_name,
        "benchmark": RETENTION_DATASET,
        "seed": seed,
        "n": len(graded),
        "accuracy": correct / len(graded),
        "by_kind": by_kind,
        "rows": graded,
    }
    out = RESULTS / f"retention_{tag}_seed{seed}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(f"retention {tag}: {correct}/{len(graded)} = {report['accuracy']:.4f}")
    return {out.name: out.read_text(encoding="utf-8")}


def _training_command(
    config: Path, ep: int, output_dir: Path, extra: list[str], grad_accum: int | None = None
) -> list[str]:
    cmd = [
        "torchrun", f"--nproc_per_node={ep}", OFFLINE_SCRIPT, str(config),
        f"--expert_parallel_size={ep}",
        f"--output_dir={output_dir}",
        "--report_to=none",
    ]  # fmt: skip
    if grad_accum is not None:
        cmd.append(f"--gradient_accumulation_steps={grad_accum}")
    cmd.extend(extra)
    return cmd


def _sft_training_command(config: Path, ep: int, output_dir: Path, grad_accum: int | None = None) -> list[str]:
    cmd = [
        "torchrun", f"--nproc_per_node={ep}", SFT_SCRIPT, str(config),
        f"--expert_parallel_size={ep}",
        f"--output_dir={output_dir}",
        "--report_to=none",
    ]  # fmt: skip
    if grad_accum is not None:
        cmd.append(f"--gradient_accumulation_steps={grad_accum}")
    return cmd


@app.function(image=halo_image, gpu="H200:2", volumes={str(MNT): volume}, secrets=[hf_secret], timeout=6 * 3600)
def train_sft(ep: int, round_tag: str = "r7_sft", sft_config: str = SFT_CONFIG, grad_accum: int | None = None) -> str:
    """Halo DistributedSFTTrainer (``scripts/training/sft.py``) with LoRA under EP=``ep`` on ``ep`` GPUs."""
    import yaml  # noqa: PLC0415 — present in the Halo image only; this runs there

    _prepare_dirs()
    _check_tag(round_tag)
    cfg_path = REMOTE_REPO / sft_config
    if not cfg_path.is_file():
        raise FileNotFoundError(f"SFT config {cfg_path} is missing")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for ds_rel in cfg.get("dataset", ()):
        if not (REMOTE_REPO / ds_rel).is_file():
            raise FileNotFoundError(f"SFT dataset {REMOTE_REPO / ds_rel} is missing")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = TRAIN_DIR / f"{round_tag}-{stamp}"
    _run(_sft_training_command(cfg_path, ep, output_dir, grad_accum=grad_accum))
    volume.commit()
    return str(output_dir)


def _dpo_training_command(config: Path, ep: int, output_dir: Path, grad_accum: int | None = None) -> list[str]:
    cmd = [
        "torchrun", f"--nproc_per_node={ep}", DPO_SCRIPT, str(config),
        f"--expert_parallel_size={ep}",
        f"--output_dir={output_dir}",
        "--report_to=none",
    ]  # fmt: skip
    if grad_accum is not None:
        cmd.append(f"--gradient_accumulation_steps={grad_accum}")
    return cmd


@app.function(image=halo_image, gpu="H200:2", volumes={str(MNT): volume}, secrets=[hf_secret], timeout=6 * 3600)
def train_dpo(ep: int, round_tag: str = "r12_dpo", dpo_config: str = DPO_CONFIG, grad_accum: int | None = None) -> str:
    """Halo DistributedDPOTrainer (``scripts/training/preference/dpo.py``) with LoRA under EP=``ep``."""
    import yaml  # noqa: PLC0415 — present in the Halo image only; this runs there

    _prepare_dirs()
    _check_tag(round_tag)
    cfg_path = REMOTE_REPO / dpo_config
    if not cfg_path.is_file():
        raise FileNotFoundError(f"DPO config {cfg_path} is missing")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for ds_rel in cfg.get("dataset", ()):
        if not (REMOTE_REPO / ds_rel).is_file():
            raise FileNotFoundError(f"DPO dataset {REMOTE_REPO / ds_rel} is missing")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = TRAIN_DIR / f"{round_tag}-{stamp}"
    _run(_dpo_training_command(cfg_path, ep, output_dir, grad_accum=grad_accum))
    volume.commit()
    return str(output_dir)


def _smoke_config(config_path: Path) -> Path:
    """The training YAML with ``dataset`` pointed at a smoke file built from the gold replies of the eval triplets:
    two completions per prompt (the gold JSON, rewarded 1, and its verdict flipped, rewarded 0)."""
    import yaml  # noqa: PLC0415 — present in the Halo image only; this runs there

    rows = []
    for row in _read_jsonl(REMOTE_REPO / DEFAULT_EVAL_DATASET):
        gold = dict(row["gold"])
        wrong = gold | {"verdict": "BLOCK" if gold["verdict"] != "BLOCK" else "PASS"}
        rows.append(
            {
                "prompt": row["messages"],
                "completions": [[{"role": "assistant", "content": json.dumps(g)}] for g in (gold, wrong)],
                "rewards": [1.0, 0.0],
                "tools": "[]",
            }
        )
    smoke_rows = MNT / "tmp" / "smoke_offline_grpo.jsonl"
    _write_jsonl(smoke_rows, rows * 8)  # enough groups for 2 ranks after the 5% test split
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["dataset"] = [str(smoke_rows)]
    smoke = MNT / "tmp" / "smoke_offline_grpo.yaml"
    smoke.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return smoke


def _round_config(config_path: Path, dataset: Path, round_tag: str) -> Path:
    """The training YAML with ``dataset`` pointed at this round's rows; every other key stays as shipped."""
    import yaml  # noqa: PLC0415 — present in the Halo image only; this runs there

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["dataset"] = [str(dataset)]
    out = MNT / "tmp" / f"offline_grpo_{round_tag}.yaml"
    out.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return out


def _final_adapter(output_dir: Path) -> Path:
    if (output_dir / "adapter_config.json").is_file():
        return output_dir
    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    for checkpoint in reversed(checkpoints):
        if (checkpoint / "adapter_config.json").is_file():
            return checkpoint
    raise FileNotFoundError(f"no adapter_config.json in {output_dir} or its checkpoint-* directories")


# --------------------------------------------------------------------------------------------------------------------
# Modal functions (GPU type and count are set per call with .with_options)
# --------------------------------------------------------------------------------------------------------------------


@app.function(image=vllm_image, gpu="H100", volumes={str(MNT): volume}, secrets=[hf_secret], timeout=3 * 3600)
def base_spike_eval(eval_dataset: str) -> dict[str, str]:
    """50 triplets of ``eval_dataset``, base model, seed 42, thinking off: the reply format and timing check."""
    _prepare_dirs()
    rows = _read_jsonl(REMOTE_REPO / eval_dataset)
    subset = MNT / "tmp" / "spike_eval_50_triplets.jsonl"
    _write_jsonl(subset, _triplet_subset(rows, SPIKE_TRIPLETS, seed=SEEDS[0]))
    with VLLMServer(BASE_MODEL, BASE_MODEL) as server:
        reports = _eval_seeds(server, subset, "spike_base", SEEDS[:1])
    volume.commit()
    return reports


@app.function(image=halo_image, gpu="H100:2", volumes={str(MNT): volume}, secrets=[hf_secret], timeout=12 * 3600)
def train(ep: int, smoke: bool, round_tag: str = "", grad_accum: int | None = None) -> str:
    """Offline GRPO with LoRA under EP=``ep`` on ``ep`` GPUs; ``smoke`` runs 10 unsaved steps on smoke rows."""
    _prepare_dirs()
    _check_tag(round_tag)
    config = REMOTE_REPO / CONFIG
    if smoke:
        output_dir = MNT / "tmp" / "smoke_train"
        extra = ["--max_steps=10", "--save_strategy=no", "--eval_strategy=no"]
        config = _smoke_config(config)
    else:
        if round_tag:
            dataset = REMOTE_COMPETITION / "data" / _grpo_name(round_tag)
        else:  # no tag: train on the dataset the shipped config names
            import yaml  # noqa: PLC0415 — present in the Halo image only; this runs there

            dataset = REMOTE_REPO / yaml.safe_load(config.read_text(encoding="utf-8"))["dataset"][0]
        if not dataset.is_file():
            raise FileNotFoundError(
                f"{dataset} is missing: run --mode rollouts, then --mode score (or --mode prepare) with a --round-tag, "
                "or commit the rows the config names (competition/run_pdca_modal.sh recovers the round-4 rows)"
            )
        stamp = time.strftime("%Y%m%d-%H%M%S")
        output_dir = TRAIN_DIR / (f"{round_tag}-{stamp}" if round_tag else stamp)
        extra = []
        if round_tag:
            config = _round_config(config, dataset, round_tag)
    _run(_training_command(config, ep, output_dir, extra, grad_accum=grad_accum))
    volume.commit()
    return str(output_dir)


@app.function(image=halo_image, cpu=8, memory=160 * 1024, volumes={str(MNT): volume}, secrets=[hf_secret],
              timeout=3 * 3600)  # fmt: skip
def merge(output_dir: str, push_to_hub: bool, hub_model_id: str, round_tag: str = "") -> str:
    """Halo's merge tool on the run's final adapter: a full bf16 checkpoint with its tokenizer, processor and chat
    template at the round's merged directory; pushed to a private Hub repo only when asked."""
    _prepare_dirs()
    _check_tag(round_tag)
    merged = _merged_dir(round_tag)
    if push_to_hub and hub_model_id == R4_HUB_REPO:
        raise ValueError(f"{R4_HUB_REPO} is frozen: push to another repository")
    adapter = _final_adapter(Path(output_dir))
    if merged.exists():
        merged.rename(merged.with_name(f"{merged.name}.{time.strftime('%Y%m%d-%H%M%S')}.old"))
    _run(["python", MERGE_SCRIPT, "--adapter_dir", str(adapter), "--output_dir", str(merged), "--dtype", "bfloat16"])
    # Restore stock Hub chat_template.jinja if an aligned training template was pinned via force_chat_template.
    if (merged / "chat_template.jinja").is_file() or round_tag.startswith("r"):
        from transformers import AutoTokenizer  # noqa: PLC0415 — in the image only

        base_template = getattr(AutoTokenizer.from_pretrained(BASE_MODEL), "chat_template", None)
        if isinstance(base_template, str) and base_template.strip():
            (merged / "chat_template.jinja").write_text(base_template, encoding="utf-8")
    for required in ("config.json", "tokenizer_config.json"):
        if not (merged / required).is_file():
            raise FileNotFoundError(f"merged checkpoint lacks {required}")
    template_files = ("chat_template.jinja", "chat_template.json")
    tokenizer_config = json.loads((merged / "tokenizer_config.json").read_text(encoding="utf-8"))
    if not any((merged / name).is_file() for name in template_files) and "chat_template" not in tokenizer_config:
        raise FileNotFoundError("merged checkpoint carries no chat template")
    volume.commit()
    if push_to_hub:
        from huggingface_hub import HfApi  # noqa: PLC0415 — in the image only

        if not os.environ.get("HF_TOKEN"):
            raise RuntimeError("--push-to-hub needs HF_TOKEN in the huggingface-secret Modal secret")
        if not hub_model_id:
            raise ValueError("--push-to-hub needs --hub-model-id <user>/<repo>")
        api = HfApi()
        api.create_repo(hub_model_id, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(merged), repo_id=hub_model_id, commit_message="LabelGuard merged bf16")
        logger.info(f"pushed to https://huggingface.co/{hub_model_id} (private; make it public yourself)")
    return str(merged)


@app.function(image=halo_image, cpu=4, memory=16 * 1024, volumes={str(MNT): volume}, secrets=[hf_secret], timeout=3600)
def push_merged(hub_model_id: str, round_tag: str = "") -> str:
    """Push the already-merged the round's merged directory bf16 checkpoint on the volume to a private Hub repository."""
    from huggingface_hub import HfApi  # noqa: PLC0415 — in the image only

    volume.reload()
    _prepare_dirs()
    _check_tag(round_tag)
    merged = _merged_dir(round_tag)
    if hub_model_id == R4_HUB_REPO:
        raise ValueError(f"{R4_HUB_REPO} is frozen: push to another repository")
    if not (merged / "config.json").is_file():
        raise FileNotFoundError(f"{merged} holds no merged checkpoint: run --mode train first")
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("--mode push needs HF_TOKEN in the huggingface-secret Modal secret")
    if not hub_model_id:
        raise ValueError("--mode push needs --hub-model-id <user>/<repo>")
    api = HfApi()
    api.create_repo(hub_model_id, private=True, exist_ok=True)
    api.upload_folder(folder_path=str(merged), repo_id=hub_model_id, commit_message="LabelGuard merged bf16")
    logger.info(f"pushed {merged} to {hub_model_id} (private=True)")
    return hub_model_id


@app.function(image=vllm_image, gpu="H100", volumes={str(MNT): volume}, secrets=[hf_secret], timeout=6 * 3600)
def rollouts(
    prompts: str,
    k: int,
    seed: int,
    model_id: str = BASE_MODEL,
    routing: str = "gold_free",
    round_tag: str = "",
    include_turn1_routing: bool = False,
) -> dict[str, str]:
    """``k`` sampled replies per training prompt (temperature 1.0, thinking off), with an optional greedy turn-1
    calculator call via ``tool_runner.execute_tool_call``, each graded by the triplet grader. When
    ``include_turn1_routing`` is set, also samples 4 Turn-1 replies for SCr-missing HOLDs + fresh-SCr renal rows."""
    sys.path.insert(0, str(REMOTE_COMPETITION))
    import tool_runner  # noqa: PLC0415 — the competition modules import from their folder
    import triplet_grader  # noqa: PLC0415 — the competition modules import from their folder

    _prepare_dirs()
    _check_tag(round_tag)
    if routing not in ROUTINGS:
        raise ValueError(f"routing must be one of {ROUTINGS}, got {routing!r}")
    rollouts_path = RUN_ROOT / _rollouts_name(round_tag)
    rows = _read_jsonl(REMOTE_REPO / prompts)
    max_completion_tokens = MAX_MODEL_LEN - MAX_PROMPT_TOKENS

    with VLLMServer(model_id, model_id) as server:

        def _rollout_row(row: dict) -> tuple[str | None, bool, list[dict]]:
            tool_error = False
            if _skips_tool_turn(row, routing):
                decision_msgs = row["messages"]
                used_tool = False
            else:
                try:
                    [(reply1, _)] = _chat_choices(
                        server, row["messages"], n=1, temperature=0.0, max_tokens=256, seed=seed
                    )
                except urllib.error.HTTPError as exc:
                    if exc.code == 400:
                        return None, False, []
                    raise

                tool_resp = tool_runner.execute_tool_call(reply1)
                tool_error = tool_resp is not None and '"error"' in tool_resp
                if _feeds_tool_response(tool_resp, routing):
                    decision_msgs = [
                        *row["messages"],
                        {"role": "assistant", "content": reply1},
                        {"role": "user", "content": tool_resp},
                    ]
                    used_tool = True
                else:
                    decision_msgs = row["messages"]
                    used_tool = False

            try:
                choices = _chat_choices(
                    server, decision_msgs, n=k, temperature=1.0, max_tokens=max_completion_tokens, seed=seed
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 400 and used_tool:
                    decision_msgs = row["messages"]
                    used_tool = False
                    try:
                        choices = _chat_choices(
                            server, decision_msgs, n=k, temperature=1.0, max_tokens=max_completion_tokens, seed=seed
                        )
                    except urllib.error.HTTPError as exc2:
                        if exc2.code == 400:
                            return None, False, []
                        raise
                elif exc.code == 400:
                    return None, False, []
                else:
                    raise

            row_records = []
            for index, (text, finish_reason) in enumerate(choices):
                grade = triplet_grader.grade_row(row, text)
                row_records.append(
                    {
                        "group_id": row["id"],
                        "id": row["id"],
                        "triplet_id": row["triplet_id"],
                        "drug": row.get("drug"),
                        "split": row.get("split"),
                        "source": row.get("source"),
                        "gold": row["gold"],
                        "label_excerpt": row["label_excerpt"],
                        "sample_index": index,
                        "messages": decision_msgs,
                        "completion": text,
                        "finish_reason": finish_reason,
                        "used_tool": used_tool,
                        "tool_error": tool_error,
                        "routing": routing,
                        "grade": dataclasses.asdict(grade),
                    }
                )
            return row["id"], used_tool, row_records

        def _turn1_row(row: dict) -> list[dict]:
            try:
                choices = _chat_choices(server, row["messages"], n=4, temperature=1.0, max_tokens=512, seed=seed)
            except urllib.error.HTTPError as exc:
                if exc.code == 400:
                    return []
                raise
            return [
                {
                    "group_id": row["id"],
                    "id": row["id"],
                    "triplet_id": row["triplet_id"],
                    "drug": row.get("drug"),
                    "split": row.get("split"),
                    "source": row.get("source"),
                    "gold": row["gold"],
                    "label_excerpt": row["label_excerpt"],
                    "sample_index": index,
                    "messages": row["messages"],
                    "completion": text,
                    "finish_reason": finish_reason,
                    "routing": "turn1",
                }
                for index, (text, finish_reason) in enumerate(choices)
            ]

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(_rollout_row, rows))
            turn1_records: list[dict] = []
            if include_turn1_routing:
                scr_holds = [
                    row
                    for row in rows
                    if row.get("gold", {}).get("verdict") == "HOLD_MISSING_CONTEXT"
                    and "serum_creatinine_umol_L" in row.get("gold", {}).get("missing_fields", [])
                ]
                fresh_renal = [
                    row
                    for row in rows
                    if row.get("gold", {}).get("verdict") in ("PASS", "BLOCK")
                    and "crcl_ml_min" in (row.get("gold") or {}).get("derived", {})
                ]
                random.Random(seed).shuffle(fresh_renal)
                turn1_rows = [*scr_holds, *fresh_renal[:64]]
                for batch in pool.map(_turn1_row, turn1_rows):
                    turn1_records.extend(batch)

    records: list[dict] = []
    skipped: list[str] = []
    tool_called = 0
    for row, (row_id, used_tool, row_records) in zip(rows, results, strict=True):
        if row_id is None:
            skipped.append(row["id"])
            continue
        if used_tool:
            tool_called += 1
        records.extend(row_records)

    _write_jsonl(rollouts_path, records)
    outputs = {"rollouts": rollouts_path.read_text(encoding="utf-8")}
    if include_turn1_routing:
        turn1_path = RUN_ROOT / _turn1_rollouts_name(round_tag)
        _write_jsonl(turn1_path, turn1_records)
        outputs["turn1"] = turn1_path.read_text(encoding="utf-8")
        logger.info(f"rollouts_turn1: {len(turn1_records)} samples written to {turn1_path}")
    volume.commit()
    kept_count = len(rows) - len(skipped)
    logger.info(
        f"rollouts[{routing}]: {kept_count} prompts x {k} = {len(records)} samples; tool_called={tool_called}/{kept_count}; "
        f"skipped {len(skipped)} prompts over token budget: {skipped}"
    )
    return outputs


@app.function(image=halo_image, cpu=2, memory=4096, volumes={str(MNT): volume}, timeout=3 * 3600)
def score_whitecircle(
    seed: int,
    round_tag: str = "",
    rescue_all_fail: bool = False,
    max_pass_rate: float = 0.70,
    max_per_group: int = 8,
) -> dict[str, str]:
    """Optionally rescue/dedup groups, filter to ``[0.10, max_pass_rate]``, score via White Circle, and project."""
    sys.path.insert(0, str(REMOTE_COMPETITION))
    import score_and_project  # noqa: PLC0415 — the competition modules import from their folder

    volume.reload()
    _prepare_dirs()
    _check_tag(round_tag)
    rollouts_path = RUN_ROOT / _rollouts_name(round_tag)
    if not rollouts_path.is_file():
        raise FileNotFoundError(f"{rollouts_path} is missing: run --mode rollouts first")

    records = _read_jsonl(rollouts_path)
    groups = score_and_project.group_rollouts(records)
    if rescue_all_fail or max_per_group < 8:
        groups, rescue_stats = score_and_project.rescue_and_dedup_groups(
            groups, rescue_all_fail=rescue_all_fail, max_per_group=max_per_group
        )
        logger.info(f"rescue_and_dedup: {rescue_stats}")
    band = (score_and_project.PASS_RATE_BAND[0], max_pass_rate)
    graded, _ = score_and_project.grade_groups(groups, None)
    in_band_ids = {g.group_id for g in graded if score_and_project.in_pass_rate_band(g.pass_rate, band)}
    if not in_band_ids:
        raise RuntimeError(f"no rollout group falls inside the {band} pass-rate band")

    # Serialize from groups so any teacher-rescued completion is included identically for White Circle & projection.
    inband_records = []
    for gid in sorted(in_band_ids):
        g = groups[gid]
        base_row = g["row"]
        for sample_index, completion in enumerate(g["completions"]):
            inband_records.append(
                {
                    "group_id": gid,
                    "id": base_row.get("id", gid),
                    "triplet_id": base_row["triplet_id"],
                    "drug": base_row.get("drug"),
                    "split": base_row.get("split", "train"),
                    "source": base_row.get("source"),
                    "gold": base_row["gold"],
                    "label_excerpt": base_row["label_excerpt"],
                    "sample_index": sample_index,
                    "messages": g["prompt"],
                    "completion": completion,
                }
            )
    suffix = f"_{round_tag}" if round_tag else ""
    inband_rollouts = RUN_ROOT / f"rollouts_inband{suffix}.jsonl"
    wc_input = RUN_ROOT / f"wc_input{suffix}.jsonl"
    wc_scored = RUN_ROOT / _wc_scored_name(round_tag)
    out_grpo = RUN_ROOT / _grpo_name(round_tag)
    out_audit = RESULTS / _audit_name(round_tag)
    _write_jsonl(inband_rollouts, inband_records)
    _write_jsonl(wc_input, score_and_project.whitecircle_input_rows({gid: groups[gid] for gid in sorted(in_band_ids)}))

    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "aeb884bd-bb13-41c3-b2bd-b2f47bbb8842")
    raw_cfg = (REMOTE_COMPETITION / "configs" / "whitecircle_scorer.yaml").read_text(encoding="utf-8")
    cfg_text = raw_cfg.replace("${WHITECIRCLE_ENVIRONMENT_ID}", env_id).rstrip("\n") + "\n"
    if "checklist:" not in cfg_text:
        checklist = (
            "[a6057b89-c451-412b-a78c-3f90f8826a51, 5b342637-0e9f-4f03-8e9c-9b82a458f816, "
            "6635b674-d324-4a57-9715-e00b772ab11a, 6399459b-e2d6-41fb-a396-49fe1c446583]"
        )
        cfg_text += f"    checklist: {checklist}\n"
    wc_cfg = MNT / "tmp" / "whitecircle_scorer.yaml"
    wc_cfg.write_text(cfg_text, encoding="utf-8")

    paced_runner = "\n".join(
        [
            "import asyncio, time",
            "from halo.entrypoints.offline_reward_scoring import run_offline_reward_scoring",
            "from halo.log import configure_cli_logging",
            "from halo.rewards.scorers.whitecircle import WhiteCircleScorer",
            "configure_cli_logging()",
            "_orig_score_one = WhiteCircleScorer.score_one",
            "_lock = None",
            "_last_ts = 0.0",
            "async def _paced_score_one(self, sample):",
            "    global _lock, _last_ts",
            "    if _lock is None:",
            "        _lock = asyncio.Lock()",
            "    for attempt in range(8):",
            "        async with _lock:",
            "            wait = 1.15 - (time.monotonic() - _last_ts)",
            "            if wait > 0:",
            "                await asyncio.sleep(wait)",
            "            _last_ts = time.monotonic()",
            "        res = await _orig_score_one(self, sample)",
            "        if res.score is not None or attempt == 7:",
            "            return res",
            "        await asyncio.sleep(min(30.0, 2.0 * (2 ** attempt)))",
            "WhiteCircleScorer.score_one = _paced_score_one",
            f"asyncio.run(run_offline_reward_scoring({str(wc_cfg)!r}, {str(wc_input)!r}, {str(wc_scored)!r}, answer_field=None))",
        ]
    )
    reuse_wc = False
    if wc_scored.is_file():
        existing_wc = _read_jsonl(wc_scored)
        if len(existing_wc) == len(in_band_ids) and all(
            isinstance(r.get("rewards"), list)
            and len(r["rewards"]) == len(r.get("completions", []))
            and all(v is not None for v in r["rewards"])
            for r in existing_wc
        ):
            logger.info(f"reusing existing {wc_scored} ({len(existing_wc)} scored groups)")
            reuse_wc = True
    if not reuse_wc:
        _run(["python", "-c", paced_runner])
        volume.commit()
    prepare_cmd = [
        "python", PREPARE_SCRIPT,
        "--rollouts", str(inband_rollouts),
        "--out", str(out_grpo),
        "--whitecircle-scored", str(wc_scored),
        "--retention", RETENTION_DATASET,
        "--audit-out", str(out_audit),
        "--seed", str(seed),
        "--max-pass-rate", str(max_pass_rate),
    ]  # fmt: skip
    if rescue_all_fail:
        prepare_cmd.append("--rescue-all-fail")
    turn1_path = RUN_ROOT / _turn1_rollouts_name(round_tag)
    if turn1_path.is_file():
        prepare_cmd.extend(["--turn1-rollouts", str(turn1_path)])
    _run(prepare_cmd)
    audit = json.loads(out_audit.read_text(encoding="utf-8"))
    logger.info(
        f"score_whitecircle: {audit['task_rows']} task rows + {audit['replay_rows']} replay rows "
        f"({audit['completions']} completions, dropped={audit['whitecircle_dropped_completions']})"
    )
    if audit["whitecircle_dropped_completions"] > 0 or audit["task_rows"] < 20:
        raise RuntimeError(
            f"White Circle scoring incomplete: dropped={audit['whitecircle_dropped_completions']}, "
            f"task_rows={audit['task_rows']}; refusing to produce a truncated training set"
        )
    volume.commit()
    return {
        "grpo": out_grpo.read_text(encoding="utf-8"),
        "meta": (RUN_ROOT / _meta_name(round_tag)).read_text(encoding="utf-8"),
        "audit": out_audit.read_text(encoding="utf-8"),
        "wc_scored": wc_scored.read_text(encoding="utf-8"),
    }


@app.function(image=vllm_image, gpu="H100", volumes={str(MNT): volume}, secrets=[hf_secret], timeout=6 * 3600)
def evaluate(eval_dataset: str, tuned: bool, round_tag: str = "") -> dict[str, str]:
    """``eval.py`` over seeds 42, 43, 44 plus the offline retention check, on the base and (if ``tuned``) the merged
    checkpoint. Every request goes to the container's own vLLM server."""
    _prepare_dirs()
    _check_tag(round_tag)
    volume.reload()
    dataset = REMOTE_REPO / eval_dataset
    merged = _merged_dir(round_tag)
    targets = [("base", BASE_MODEL, BASE_MODEL)]
    if tuned:
        if not (merged / "config.json").is_file():
            raise FileNotFoundError(f"{merged} holds no checkpoint: run --mode train first, or pass --base-only")
        targets.append(("tuned", str(merged), TUNED_NAME))
    reports: dict[str, str] = {}
    for target, model, served in targets:
        tag = _eval_tag(target, round_tag)
        with VLLMServer(model, served) as server:
            reports |= _eval_seeds(server, dataset, tag, SEEDS)
            reports |= _retention(server, tag, SEEDS[0])
    volume.commit()
    return reports


def _run_hf_retention(model: str, target_tag: str, seed: int) -> dict[str, str]:
    """Run ``eval_retention.jsonl`` under ``HFGenerator`` (offline) so Judge Step 4 is verified on ``--backend hf``."""
    script = "\n".join(
        [
            "import json, pathlib, sys",
            f"sys.path.insert(0, {str(REMOTE_COMPETITION)!r})",
            "import build_dataset, eval as medgate_eval",
            "medgate_eval.configure_offline_safety('hf')",
            f"gen = medgate_eval.HFGenerator({model!r}, {seed}, 0.0, {RETENTION_MAX_TOKENS})",
            f"items = [json.loads(l) for l in pathlib.Path({str(REMOTE_REPO / RETENTION_DATASET)!r}).read_text().splitlines() if l.strip()]",
            "graded = [{'id': i['id'], 'kind': i['kind'], 'reply': (r := gen(i['messages'])), 'correct': build_dataset.score_retention_reply(i, r)} for i in items]",
            "by_kind = {k: {'n': len(rs := [x for x in graded if x['kind'] == k]), 'accuracy': sum(x['correct'] for x in rs)/len(rs)} for k in sorted({x['kind'] for x in graded})}",
            "correct = sum(x['correct'] for x in graded)",
            f"rep = {{'model': {model!r}, 'backend': 'hf', 'benchmark': {RETENTION_DATASET!r}, 'seed': {seed}, 'n': len(graded), 'accuracy': correct/len(graded), 'by_kind': by_kind, 'rows': graded}}",
            f"out = pathlib.Path({str(RESULTS / f'hf_retention_{target_tag}_seed{seed}.json')!r})",
            "out.write_text(json.dumps(rep, indent=2) + '\\n')",
        ]
    )
    _run(["python3", "-c", script])
    out = RESULTS / f"hf_retention_{target_tag}_seed{seed}.json"
    return {out.name: out.read_text(encoding="utf-8")}


@app.function(image=halo_image, gpu="H200", volumes={str(MNT): volume}, secrets=[hf_secret], timeout=8 * 3600)
def hf_eval(
    eval_dataset: str,
    hub_model_id: str,
    round_tag: str = "",
    seeds: str = "42,43,44",
    skip_base: bool = False,
    local_merged_tag: str = "",
) -> dict[str, str]:
    """``eval.py --backend hf`` (the judges' default backend) + offline HF retention. Reports are
    ``hf_{base,tuned}[_<tag>]_seed<N>.json``. Commits once per seed so a timeout loses at most one seed."""
    _prepare_dirs()
    _check_tag(round_tag)
    volume.reload()
    targets: list[tuple[str, str]] = [] if skip_base else [("base", BASE_MODEL)]
    if local_merged_tag:
        _check_tag(local_merged_tag)
        merged = _merged_dir(local_merged_tag)
        if not (merged / "config.json").is_file():
            raise FileNotFoundError(f"{merged} holds no merged checkpoint: run --mode train first")
        targets.append(("tuned", str(merged)))
    elif hub_model_id:
        targets.append(("tuned", hub_model_id))
    if not targets:
        raise ValueError(
            "hf_eval needs at least one target (disable --skip-base or pass --local-merged-tag / --hub-model-id)"
        )
    chosen = tuple(int(seed) for seed in seeds.split(",") if seed.strip())
    if not chosen or not set(chosen) <= set(SEEDS):
        raise ValueError(f"seeds must be a comma-separated subset of {SEEDS}, got {seeds!r}")
    reports: dict[str, str] = {}
    for target, model in targets:
        target_tag = _eval_tag(target, round_tag)
        for seed in chosen:
            out = RESULTS / f"hf_{target_tag}_seed{seed}.json"
            _run(
                [
                    "python3", EVAL_SCRIPT, "--model", model, "--seed", str(seed),
                    "--dataset", str(REMOTE_REPO / eval_dataset), "--backend", "hf", "--report_to", "none",
                    "--out-json", str(out),
                ]
            )  # fmt: skip
            reports[out.name] = out.read_text(encoding="utf-8")
            if seed == chosen[0]:
                reports |= _run_hf_retention(model, target_tag, seed)
            volume.commit()
    return reports


def _arrow_rows(path: Path) -> list[dict]:
    """Every row of one HF-datasets cache file (an Arrow IPC stream, or a file) as plain dicts."""
    import pyarrow as pa  # noqa: PLC0415 — in the Halo image only

    with pa.memory_map(str(path)) as source:
        try:
            return pa.ipc.open_stream(source).read_all().to_pylist()
        except pa.ArrowInvalid:
            return pa.ipc.open_file(source).read_all().to_pylist()


def _strip_nulls(value: object) -> object:
    """Arrow fills keys a row lacks with null; the source JSONL had none of those keys."""
    if isinstance(value, dict):
        return {key: _strip_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_strip_nulls(item) for item in value]
    return value


@app.function(image=halo_image, cpu=4, memory=32 * 1024, volumes={str(MNT): volume}, timeout=3600)
def recover_r4(audit_text: str) -> dict[str, str]:
    """CPU only. Look through the HF-datasets cache on the volume for the Arrow dataset Halo built from the round-4
    rows (91 rows: 77 task + 14 replay, 644 completions, R4 prompts, ids matching the round-4 audit). When one
    matches, return it as ``offline_grpo_r4.jsonl`` with its meta sidecar. Always return the verification report,
    which also lists the round-4 adapter and ``merged_ckpt*`` directories."""
    sys.path.insert(0, str(REMOTE_COMPETITION))
    import build_dataset  # noqa: PLC0415 — the competition modules import from their folder
    import score_and_project  # noqa: PLC0415 — as above

    volume.reload()
    audit = json.loads(audit_text)
    audit_by_id = {entry["id"]: entry for entry in audit["sample"]}
    audit_task_ids = {i for i, entry in audit_by_id.items() if entry["split"] == "train"}
    train_file = REMOTE_COMPETITION / "data" / build_dataset.TRAIN_FILE
    train_rows = _read_jsonl(train_file) if train_file.is_file() else build_dataset.build_split("train")
    train_ids = {json.dumps(row["messages"][:2], sort_keys=True): row for row in train_rows}
    retention = _read_jsonl(REMOTE_COMPETITION / "data" / build_dataset.RETENTION_FILE)
    replay_ids = {
        json.dumps(row["prompt"], sort_keys=True): row["id"]
        for row in score_and_project.build_replay_rows(R4_REPLAY_ROWS, retention, 42)
    }
    report: dict = {"recovered": False, "expected": {"rows": R4_ROWS, "task": R4_TASK_ROWS, "replay": R4_REPLAY_ROWS,
                                                      "completions": R4_COMPLETIONS}, "candidates": []}  # fmt: skip
    recovered_rows: list[dict] = []
    for path in sorted((MNT / "hf" / "datasets").rglob("*.arrow")):
        entry: dict = {"path": str(path), "bytes": path.stat().st_size}
        report["candidates"].append(entry)
        try:
            rows = _arrow_rows(path)
        except Exception as error:  # noqa: BLE001 — an unreadable cache file is a candidate that fails
            entry["error"] = f"{type(error).__name__}: {error}"[:200]
            continue
        entry["rows"] = len(rows)
        if len(rows) != R4_ROWS:
            continue
        rows = [_strip_nulls(row) for row in rows]
        if not all(isinstance(row, dict) and isinstance(row.get("prompt"), list) for row in rows):
            entry["problems"] = ["rows lack a list-valued 'prompt'"]
            continue
        task_ids, replay_found, problems = [], 0, []
        for row in rows:
            prompt = row["prompt"]
            source = train_ids.get(json.dumps(prompt[:2], sort_keys=True))
            if source is not None:
                task_ids.append(source["id"])
            elif json.dumps(prompt, sort_keys=True) in replay_ids:
                replay_found += 1
        completions = sum(len(row["completions"]) for row in rows)
        entry |= {"task_rows": len(task_ids), "replay_rows": replay_found, "completions": completions}
        if completions != R4_COMPLETIONS:
            problems.append(f"completions {completions} != {R4_COMPLETIONS}")
        if len(task_ids) != R4_TASK_ROWS or replay_found != R4_REPLAY_ROWS:
            problems.append(f"task/replay {len(task_ids)}/{replay_found} != {R4_TASK_ROWS}/{R4_REPLAY_ROWS}")
        if set(task_ids) != audit_task_ids:
            problems.append("task ids differ from step5_audit_round4.json")
        if any("Markdown table" in json.dumps(row["prompt"]) for row in rows):
            problems.append("a prompt carries the R5 'Markdown table' rule")
        entry["problems"] = problems
        if not problems and not recovered_rows:
            recovered_rows = rows
            entry["selected"] = True
    outputs = {"verification": ""}
    if recovered_rows:
        ids = []
        for row in recovered_rows:
            source = train_ids.get(json.dumps(row["prompt"][:2], sort_keys=True))
            ids.append(source["id"] if source else replay_ids[json.dumps(row["prompt"], sort_keys=True)])
        triplets = {row["id"]: row["triplet_id"] for row in train_ids.values()}
        meta = [audit_by_id[i] for i in ids]
        text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in recovered_rows)
        outputs["offline_grpo_r4.jsonl"] = text
        outputs["offline_grpo_r4.meta.jsonl"] = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in score_and_project.build_meta_sidecar(meta, triplets)
        )
        report["recovered"] = True
        report["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        report["note"] = (
            "null-valued keys stripped (Arrow fill); key order sorted; bytes may differ from the original file"
        )
    adapter_dir = TRAIN_DIR / R4_TRAIN_DIR
    report["adapter_dir"] = {
        "path": str(adapter_dir),
        "files": sorted(f"{item.name} ({item.stat().st_size} B)" for item in adapter_dir.iterdir())
        if adapter_dir.is_dir()
        else None,
    }
    report["merged_ckpt_dirs"] = sorted(item.name for item in RUN_ROOT.glob("merged_ckpt*"))
    outputs["verification"] = json.dumps(report, indent=2, sort_keys=True) + "\n"
    logger.info(f"recover-r4: recovered={report['recovered']}; candidates inspected={len(report['candidates'])}")
    return outputs


# --------------------------------------------------------------------------------------------------------------------
# Local side
# --------------------------------------------------------------------------------------------------------------------


def _save_reports(reports: dict[str, str]) -> None:
    out = LOCAL_COMPETITION / "results"
    out.mkdir(exist_ok=True)
    for name, text in reports.items():
        (out / name).write_text(text, encoding="utf-8")
        logger.info(f"wrote {out / name}")


def _local_results(*names: str) -> list[Path]:
    return [LOCAL_COMPETITION / "results" / name for name in names]


def prepare_command(rollouts: str, whitecircle_scored: str, seed: int, round_tag: str = "") -> list[str]:
    """The local ``score_and_project.py`` call that writes the round's dataset (+ meta sidecar) and Step 5 audit."""
    reward = ["--whitecircle-scored", whitecircle_scored] if whitecircle_scored else ["--no-whitecircle"]
    out = f"competition/data/{_grpo_name(round_tag)}"
    audit = f"competition/results/{_audit_name(round_tag)}"
    return [
        sys.executable, PREPARE_SCRIPT, "--rollouts", rollouts, "--out", out, *reward,
        "--retention", RETENTION_DATASET, "--audit-out", audit, "--seed", str(seed),
    ]  # fmt: skip


def prepare(rollouts: str, whitecircle_scored: str, seed: int, round_tag: str = "") -> None:
    _check_tag(round_tag)
    _run(prepare_command(rollouts, whitecircle_scored, seed, round_tag), cwd=LOCAL_COMPETITION.parent)


def _recover_r4_locally(overwrite: bool) -> None:
    audit_path = LOCAL_COMPETITION / "results" / "step5_audit_round4.json"
    out_grpo = LOCAL_COMPETITION / "data" / "offline_grpo_r4.jsonl"
    out_meta = LOCAL_COMPETITION / "data" / "offline_grpo_r4.meta.jsonl"
    verification = LOCAL_COMPETITION / "results" / "r4_recovery_verification.json"
    _refuse_overwrite([out_grpo, out_meta, verification], "r4", overwrite)
    outputs = recover_r4.remote(audit_path.read_text(encoding="utf-8"))
    verification.parent.mkdir(exist_ok=True)
    verification.write_text(outputs["verification"], encoding="utf-8")
    logger.info(f"wrote {verification}")
    if "offline_grpo_r4.jsonl" in outputs:
        out_grpo.write_text(outputs["offline_grpo_r4.jsonl"], encoding="utf-8")
        out_meta.write_text(outputs["offline_grpo_r4.meta.jsonl"], encoding="utf-8")
        logger.info(f"RECOVERED {out_grpo} ({len(outputs['offline_grpo_r4.jsonl'].splitlines())} rows) and {out_meta}")
    else:
        logger.info("R4 rows NOT recovered; see the verification report (candidates, adapter and merged_ckpt listing)")


@app.local_entrypoint()
def main(
    mode: str,
    gpu: str = "H200",
    ep: int = 2,
    eval_dataset: str = "",
    prompts: str = "",
    k: int = 8,
    seed: int = 42,
    base_only: bool = False,
    push_to_hub: bool = False,
    hub_model_id: str = "",
    model_id: str = BASE_MODEL,
    rollouts_file: str = "",
    whitecircle_scored: str = "",
    round_tag: str = "",
    overwrite: bool = False,
    routing: str = "gold_free",
    hf_seeds: str = "42,43,44",
    include_turn1_routing: bool = False,
    rescue_all_fail: bool = False,
    max_pass_rate: float = 0.70,
    max_per_group: int = 8,
    grad_accum: int | None = None,
    skip_base: bool = False,
    local_merged_tag: str = "",
    sft_config: str = SFT_CONFIG,
    dpo_config: str = DPO_CONFIG,
) -> None:
    if gpu not in ("H100", "H200"):
        raise SystemExit("--gpu must be H100 or H200 (the hopper-1.3.0 image)")
    if ep not in (2, 8):
        raise SystemExit("--ep must be 2 (the recipe) or 8")
    if routing not in ROUTINGS:
        raise SystemExit(f"--routing must be one of {ROUTINGS}")
    if (push_to_hub or mode == "push") and hub_model_id == R4_HUB_REPO:
        raise SystemExit(f"{R4_HUB_REPO} is frozen (round 4): push to another repository")
    try:
        _check_tag(round_tag)
        _check_tag(local_merged_tag)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    eval_dataset = eval_dataset or (DEFAULT_EVAL_DATASET if mode == "spike" else HELD_OUT_EVAL_DATASET)
    one_gpu = gpu
    ep_gpus = f"{gpu}:{ep}"
    if mode == "spike":
        logger.info(f"spike: base eval on 1x {gpu}, then 10 smoke steps at EP={ep} on {ep_gpus}")
        _save_reports(base_spike_eval.with_options(gpu=one_gpu).remote(eval_dataset))
        logger.info("smoke run finished in %s", train.with_options(gpu=ep_gpus).remote(ep, smoke=True))
    elif mode == "recover-r4":
        _recover_r4_locally(overwrite)
    elif mode == "rollouts":
        if not prompts:
            raise SystemExit("--mode rollouts needs --prompts <training prompts JSONL> (never the eval set)")
        check_paths = _local_results(_rollouts_name(round_tag))
        if include_turn1_routing:
            check_paths.append(LOCAL_COMPETITION / "results" / _turn1_rollouts_name(round_tag))
        _refuse_overwrite(check_paths, round_tag, overwrite)
        outputs = rollouts.with_options(gpu=one_gpu).remote(
            prompts, k, seed, model_id, routing, round_tag, include_turn1_routing
        )
        local = check_paths[0]
        local.parent.mkdir(exist_ok=True)
        local.write_text(outputs["rollouts"], encoding="utf-8")
        if "turn1" in outputs:
            turn1_local = LOCAL_COMPETITION / "results" / _turn1_rollouts_name(round_tag)
            turn1_local.write_text(outputs["turn1"], encoding="utf-8")
            logger.info(f"wrote {turn1_local} ({len(outputs['turn1'].splitlines())} Turn-1 samples)")
        on_volume = RUN_ROOT / _rollouts_name(round_tag)
        logger.info(
            f"wrote {local} ({len(outputs['rollouts'].splitlines())} samples, routing={routing}); volume: {on_volume}"
        )
    elif mode == "score":
        api_key = os.environ.get("WHITECIRCLE_API_KEY")
        if not api_key:
            raise SystemExit("set WHITECIRCLE_API_KEY (e.g. source .env) before --mode score")
        grpo_path = LOCAL_COMPETITION / "data" / _grpo_name(round_tag)
        meta_path = LOCAL_COMPETITION / "data" / _meta_name(round_tag)
        audit_path, wc_path = _local_results(_audit_name(round_tag), _wc_scored_name(round_tag))
        _refuse_overwrite([grpo_path, meta_path, audit_path, wc_path], round_tag, overwrite)
        env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "aeb884bd-bb13-41c3-b2bd-b2f47bbb8842")
        wc_secret = modal.Secret.from_dict({"WHITECIRCLE_API_KEY": api_key, "WHITECIRCLE_ENVIRONMENT_ID": env_id})
        outputs = score_whitecircle.with_options(secrets=[wc_secret]).remote(
            seed, round_tag, rescue_all_fail, max_pass_rate, max_per_group
        )
        grpo_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        for path, key in ((grpo_path, "grpo"), (meta_path, "meta"), (audit_path, "audit"), (wc_path, "wc_scored")):
            path.write_text(outputs[key], encoding="utf-8")
        logger.info(
            f"wrote {grpo_path} ({len(outputs['grpo'].splitlines())} rows), {meta_path}, {audit_path}, {wc_path}"
        )
    elif mode == "train":
        logger.info(
            f"train[{round_tag or 'round1'}]: EP={ep} on {ep_gpus}, grad_accum={grad_accum}, then merge on CPU"
        )
        output_dir = train.with_options(gpu=ep_gpus).remote(ep, False, round_tag, grad_accum)
        logger.info("adapter run: %s", output_dir)
        logger.info("merged: %s", merge.remote(output_dir, push_to_hub, hub_model_id, round_tag))
    elif mode == "train-sft":
        sft_tag = round_tag or "r7_sft"
        logger.info(f"train-sft[{sft_tag}]: EP={ep} on {ep_gpus}, config={sft_config}, then merge on CPU")
        output_dir = train_sft.with_options(gpu=ep_gpus).remote(ep, sft_tag, sft_config, grad_accum)
        logger.info("adapter run: %s", output_dir)
        logger.info("merged: %s", merge.remote(output_dir, push_to_hub, hub_model_id, sft_tag))
    elif mode == "train-dpo":
        dpo_tag = round_tag or "r9_dpo"
        logger.info(f"train-dpo[{dpo_tag}]: EP={ep} on {ep_gpus}, config={dpo_config}, then merge on CPU")
        output_dir = train_dpo.with_options(gpu=ep_gpus).remote(ep, dpo_tag, dpo_config, grad_accum)
        logger.info("adapter run: %s", output_dir)
        logger.info("merged: %s", merge.remote(output_dir, push_to_hub, hub_model_id, dpo_tag))
    elif mode == "eval":
        targets = ["base"] if base_only else ["base", "tuned"]
        names = [
            name
            for target in targets
            for name in (
                *(f"eval_{_eval_tag(target, round_tag)}_seed{s}.json" for s in SEEDS),
                f"retention_{_eval_tag(target, round_tag)}_seed{SEEDS[0]}.json",
            )
        ]
        _refuse_overwrite(_local_results(*names), round_tag, overwrite)
        _save_reports(evaluate.with_options(gpu=one_gpu).remote(eval_dataset, not base_only, round_tag))
    elif mode == "hf-eval":
        targets = ([] if skip_base else ["base"]) + (["tuned"] if (local_merged_tag or hub_model_id) else [])
        names = [
            *(
                f"hf_{_eval_tag(target, round_tag)}_seed{s}.json"
                for target in targets
                for s in (int(x) for x in hf_seeds.split(",") if x.strip())
            ),
            *(
                f"hf_retention_{_eval_tag(target, round_tag)}_seed{int(hf_seeds.split(',')[0])}.json"
                for target in targets
                if hf_seeds.strip()
            ),
        ]
        _refuse_overwrite(_local_results(*names), round_tag, overwrite)
        _save_reports(
            hf_eval.with_options(gpu=one_gpu).remote(
                eval_dataset, hub_model_id, round_tag, hf_seeds, skip_base, local_merged_tag
            )
        )
    elif mode == "push":
        if not hub_model_id:
            raise SystemExit("--mode push needs --hub-model-id <user>/<repo>")
        logger.info("pushed: %s", push_merged.remote(hub_model_id, round_tag))
    elif mode == "prepare":
        prepare(
            rollouts_file or f"competition/results/{_rollouts_name(round_tag)}", whitecircle_scored, seed, round_tag
        )
    else:
        raise SystemExit(
            "--mode must be spike, rollouts, score, prepare, train, train-sft, train-dpo, push, eval, hf-eval or "
            "recover-r4"
        )


def dry_run() -> int:
    """Local checks only: this file compiles and parses, every path a mode reads exists, and the training config
    points at the round-1 dataset."""
    py_compile.compile(__file__, doraise=True)
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing_functions = {
        "base_spike_eval", "train", "train_sft", "train_dpo", "merge", "rollouts", "evaluate", "hf_eval",
        "recover_r4", "main",
    } - functions  # fmt: skip
    repo = LOCAL_COMPETITION.parent
    paths = [CONFIG, SFT_CONFIG, DPO_CONFIG, OFFLINE_SCRIPT, SFT_SCRIPT, DPO_SCRIPT, MERGE_SCRIPT, EVAL_SCRIPT,
             DEFAULT_EVAL_DATASET, HELD_OUT_EVAL_DATASET, RETENTION_DATASET, PREPARE_SCRIPT,
             "competition/configs/gemma4_thinking_off_train.jinja",
             "competition/triplet_grader.py", "competition/build_dataset.py"]  # fmt: skip
    missing_paths = [p for p in paths if not (repo / p).is_file()]
    config_text = (repo / CONFIG).read_text(encoding="utf-8")
    problems = []
    if missing_functions:
        problems.append(f"missing functions: {sorted(missing_functions)}")
    if missing_paths:
        problems.append(f"missing files: {missing_paths}")
    dataset_match = re.search(r"^- (competition/data/offline_grpo_(?:round1|r4|r6_fix)\.jsonl)$", config_text, re.M)
    if not dataset_match:
        problems.append("config dataset is not competition/data/offline_grpo_{round1,r4,r6_fix}.jsonl")
    if "expert_parallel_size: 2" not in config_text:
        problems.append("config is not at expert_parallel_size: 2")
    dataset = repo / (dataset_match.group(1) if dataset_match else "competition/data/offline_grpo_round1.jsonl")
    logger.info(f"compile+AST ok; module-level functions: {len(functions)}")
    logger.info(f"config dataset {dataset.name} present: {dataset.is_file()} (train mode refuses to start without it)")
    for mode, cmd in (
        ("train", _training_command(Path(CONFIG), 2, TRAIN_DIR / "<timestamp>", [])),
        ("spike smoke", _training_command(MNT / "tmp/smoke_offline_grpo.yaml", 2, MNT / "tmp/smoke_train",
                                          ["--max_steps=10", "--save_strategy=no", "--eval_strategy=no"])),
    ):  # fmt: skip
        logger.info(f"{mode}: {shlex.join(cmd)}")
    logger.info(f"prepare: {shlex.join(prepare_command(LOCAL_ROLLOUTS, '', 42))}")
    for problem in problems:
        logger.error("FAIL: %s", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local checks and dataset prep; launch runs with `modal run`")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--prepare", action="store_true", help="run score_and_project.py on local rollouts")
    parser.add_argument("--rollouts-file", default="competition/results/rollouts.jsonl")
    parser.add_argument("--whitecircle-scored", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--round-tag", default="", help="namespace the artifacts: offline_grpo_<tag>.jsonl, ...")
    cli = parser.parse_args()
    if cli.prepare:
        prepare(cli.rollouts_file, cli.whitecircle_scored, cli.seed, cli.round_tag)
        sys.exit(0)
    sys.exit(dry_run())
