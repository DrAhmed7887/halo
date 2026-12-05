#!/usr/bin/env python3
"""Cross-check vendored OpenFDA set_ids against live DailyMed FDA label pages via Firecrawl."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_PATH = ROOT / "results" / "firecrawl_fda_verification.json"

EVAL_DRUGS = ("edoxaban", "eplerenone", "valacyclovir", "pregabalin")


def _get_firecrawl_key() -> str:
    key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if key:
        return key
    out = subprocess.check_output(
        ["security", "find-generic-password", "-s", "FIRECRAWL_API_KEY", "-w"],
        text=True,
    )
    return out.strip()


def _collect_targets() -> list[dict[str, str]]:
    targets: list[dict[str, str]] = []
    for drug in EVAL_DRUGS:
        path = DATA_DIR / "openfda" / f"{drug}.json"
        rec = json.loads(path.read_text(encoding="utf-8"))
        if "results" in rec:
            rec = rec["results"][0]
        targets.append(
            {
                "split": "eval_heldout",
                "drug": drug,
                "set_id": rec["set_id"],
                "effective_time": str(rec.get("effective_time", "")),
            }
        )

    blind_seen: dict[str, dict[str, str]] = {}
    for line in (DATA_DIR / "blind_fresh_triplets.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        drug = row["drug"]
        if drug not in blind_seen:
            src = row["source"]
            blind_seen[drug] = {
                "split": "blind_fresh",
                "drug": drug,
                "set_id": src["set_id"],
                "effective_time": str(src.get("effective_time", "")),
                "application_number": str(src.get("application_number", "")),
            }
    targets.extend(blind_seen.values())
    return targets


def _scrape_dailymed(api_key: str, set_id: str) -> dict:
    url = f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"
    req = urllib.request.Request(
        "https://api.firecrawl.dev/v1/scrape",
        data=json.dumps(
            {
                "url": url,
                "formats": ["markdown"],
                "onlyMainContent": True,
                "timeout": 30000,
            }
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "LabelGuard-Halo-Verifier/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    api_key = _get_firecrawl_key()
    targets = _collect_targets()
    results = []
    verified_count = 0

    for item in targets:
        set_id = item["set_id"]
        drug_token = item["drug"].split()[0].lower()
        dailymed_url = f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"
        try:
            res = _scrape_dailymed(api_key, set_id)
            data = res.get("data", {})
            md = data.get("markdown", "") or ""
            meta = data.get("metadata", {}) or {}
            title = meta.get("title", "") or ""
            status_code = meta.get("statusCode")
            drug_matched = drug_token in md.lower() or drug_token in title.lower()
            ok = bool(res.get("success")) and bool(md) and drug_matched
            if ok:
                verified_count += 1
            results.append(
                {
                    **item,
                    "dailymed_url": dailymed_url,
                    "firecrawl_success": bool(res.get("success")),
                    "http_status": status_code,
                    "page_title": title,
                    "markdown_chars": len(md),
                    "drug_name_matched": drug_matched,
                    "verified": ok,
                }
            )
            sys.stdout.write(f"[{'OK' if ok else 'WARN'}] {item['split']} | {item['drug']} | {set_id} | chars={len(md)}\n")
        except Exception as exc:
            results.append(
                {
                    **item,
                    "dailymed_url": dailymed_url,
                    "firecrawl_success": False,
                    "verified": False,
                    "error": str(exc),
                }
            )
            sys.stdout.write(f"[ERR] {item['split']} | {item['drug']} | {exc}\n")

    payload = {
        "tool": "Firecrawl (/v1/scrape)",
        "generated_at": datetime.now(UTC).isoformat(),
        "total_targets": len(targets),
        "verified_count": verified_count,
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"Wrote {OUT_PATH} ({verified_count}/{len(targets)} verified)\n")


if __name__ == "__main__":
    main()
