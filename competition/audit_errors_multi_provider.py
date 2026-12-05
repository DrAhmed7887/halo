#!/usr/bin/env python3
"""Run an independent multi-provider (OpenAI + Meta) error-analysis audit on r12_dpo's documented failures."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUT_PATH = RESULTS_DIR / "multi_provider_error_audit.json"


def _get_openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    env_path = Path.home() / ".hermes" / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_API_KEY not found in env or ~/.hermes/.env")


def _get_meta_key() -> str:
    key = os.environ.get("HERMES_META_KEY", "").strip()
    if key:
        return key
    return subprocess.check_output(
        ["security", "find-generic-password", "-s", "HERMES_META_KEY", "-w"],
        text=True,
    ).strip()


def _call_openai_chat(url: str, key: str, model: str, system_prompt: str, user_prompt: str) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 2500,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "LabelGuard-Audit/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_meta(key: str, model: str, system_prompt: str, user_prompt: str) -> dict:
    # Try chat/completions first, fallback to responses if endpoint requires it
    try:
        return _call_openai_chat(
            "https://api.meta.ai/v1/chat/completions",
            key,
            model,
            system_prompt,
            user_prompt,
        )
    except urllib.error.HTTPError as exc:
        if exc.code not in (400, 404, 405):
            raise
        payload = {
            "model": model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": 700,
        }
        req = urllib.request.Request(
            "https://api.meta.ai/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "LabelGuard-Audit/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))


def _extract_text(resp: dict) -> str:
    if "choices" in resp and resp["choices"]:
        return resp["choices"][0]["message"]["content"]
    if "output_text" in resp:
        return resp["output_text"]
    if "output" in resp:
        parts = []
        for item in resp["output"]:
            for c in item.get("content", []):
                if c.get("text"):
                    parts.append(c["text"])
        if parts:
            return "\n".join(parts)
    return json.dumps(resp)[:1000]


def main() -> None:
    heldout = json.loads((RESULTS_DIR / "clinical_audit_r12_hf.json").read_text(encoding="utf-8"))
    blind = json.loads((RESULTS_DIR / "clinical_audit_r12_blind_hf.json").read_text(encoding="utf-8"))

    summary_context = {
        "heldout_eval_mean": heldout.get("mean_summary"),
        "blind_eval_mean": blind.get("mean_summary"),
        "known_failure_modes": [
            "Held-out eval (--backend hf): pregabalin Table 2 dose-column BLOCK remains 0/12 (12/12 BLOCK->PASS in both Base and r12_dpo).",
            "Blind 6-drug eval (--backend hf): strict row accuracy improves 72.22%->77.78% and strict BLOCK 77.78%->94.44%, but TEM ties 33.33% (6/18), HOLD exact-set drops 44.44%->38.89%, fondaparinux drops 0.667->0.333, and non-renal HOLDs (dronedarone QTc, spironolactone K, prasugrel active_bleeding) score 0/9.",
        ],
    }

    system_prompt = (
        "You are an independent clinical ML error-analysis auditor. "
        "Given verified evaluation summaries and failure modes for LabelGuard (Gemma 4 26B-A4B-it post-trained with DPO), "
        "provide a concise, technical diagnosis of (1) why Table 2 dose-column BLOCKs fail, "
        "(2) why non-renal HOLDs (QTc, potassium, active_bleeding) fail to transfer out-of-distribution, and "
        "(3) concrete data/training/eval fixes for future rounds without overclaiming."
    )
    user_prompt = json.dumps(summary_context, indent=2)

    openai_key = _get_openai_key()
    meta_key = _get_meta_key()

    openai_model = "gpt-4o-mini"
    meta_model = "muse-spark-1.3"

    openai_resp = _call_openai_chat(
        "https://api.openai.com/v1/chat/completions",
        openai_key,
        openai_model,
        system_prompt,
        user_prompt,
    )
    meta_resp = _call_meta(meta_key, meta_model, system_prompt, user_prompt)

    out = {
        "generated_at": datetime.now(UTC).isoformat(),
        "input_context": summary_context,
        "audits": {
            "openai": {
                "provider": "OpenAI",
                "model": openai_model,
                "usage": openai_resp.get("usage"),
                "analysis": _extract_text(openai_resp),
            },
            "meta": {
                "provider": "Meta",
                "model": meta_model,
                "usage": meta_resp.get("usage"),
                "analysis": _extract_text(meta_resp),
            },
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"Wrote {OUT_PATH}\n")
    sys.stdout.write(f"OpenAI usage: {out['audits']['openai']['usage']}\n")
    sys.stdout.write(f"Meta usage: {out['audits']['meta']['usage']}\n")


if __name__ == "__main__":
    main()
