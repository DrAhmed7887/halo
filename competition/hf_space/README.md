---
title: LabelGuard — White Circle Halo
emoji: 💊
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Does an order pass its FDA label check? Gemma 4 DPO
---

# LabelGuard

LabelGuard post-trains `google/gemma-4-26B-A4B-it` with Halo's `DistributedDPOTrainer` (`scripts/training/preference/dpo.py`, recipe `competition/configs/dpo_gemma4_r12.yaml`, `EP=2`) to answer one specific medication-safety question cleanly: **"Does the order pass this specific FDA label check?"** Given an OpenFDA label excerpt and a fixed 25-field patient chart, it outputs `PASS`, `BLOCK`, or `HOLD_MISSING_CONTEXT`, copies a verbatim label quote, and names only the decisive missing or stale chart fields.

`index.html` is the whole Space: a single static page with zero external network requests. Its interactive **"Break it"** workbench lets judges toggle near-threshold Cockcroft-Gault CrCl, stale labs, and missing units against a browser port of `competition/triplet_grader.py`, followed by recorded `Base` vs **`R12 DPO`** (`r12_dpo`) replies on `--backend hf`.

Frozen candidate **`r12_dpo`** (`DrZayed/labelguard-gemma4-26b-a4b-r12-dpo`, `372` pairs in `competition/data/dpo_r12.jsonl`, `sha256 e6ed61eaab6f2020`):
- **Judge-default `--backend hf` on 48 held-out triplets (4 unseen drugs, seeds 42/43/44):** TEM `27.08% (13/48) -> 33.33% (16/48, +6.25 pp)`, `6W/3L`, two-sided McNemar `p=0.5078`, 95% CI `[-0.0625, +0.1875]` (directional gain, not significant at `n=48`); False-PASS `27.08% -> 17.71%`, `HOLD` exact-set `70.83% -> 89.58%`.
- **Clean-clone Step-7 retrain (`r12_step7_repro`, seed 42, `--backend hf` tuned vs committed Base):** `27.08% -> 37.50% (18/48, +10.42 pp, 8W/3L, p=0.2266)`.
- **Companion `--backend vllm` (3 seeds):** `25.69% -> 40.97% (+15.28 pp)`, False-PASS `29.51% -> 17.36%`.
- **Blind 6-drug unseen eval (`18` triplets / `54` rows, `--backend hf`, seeds 42/43/44; audited by Opus CLI, clinician sign-off pending):** strict row accuracy `72.22% -> 77.78%` and strict `BLOCK` `77.78% -> 94.44%`, while TEM tied Base at `33.33% (6/18)`, `HOLD` exact-set dropped `44.44% -> 38.89%`, False-PASS rose `30.56% -> 33.33%` (`fondaparinux 0.667 -> 0.333`), and non-renal `HOLD`s scored `0/9`.
- **Retention (`eval_retention.jsonl`, 32 items):** `32/32 -> 32/32`.
- **Key disclosures & limits:** `R4` retired after clean rerun regression (`24.31% -> 22.22%`); `R9 DPO` vLLM peak (`43.75%`) dropped to `20.83%` on `--backend hf`; `12/12` `pregabalin` `BLOCK` orders still release as `PASS`; literature claims (`C01–C26`) remain unsigned by a clinician; not a medical device (label-rule check support only).
- **White Circle (`labelguard_trace`, `view: full`):** `3,331` clean completions scored across `R2–R6` (`4,195` cumulative including `864` pre-fix in `R1`) plus `wc >= 0.999` filtering selecting `93` on-policy chosen and `3` flagged rejected completions in `dpo_r12.jsonl`.

Code, eval, and recipe live in `competition/`. Full ledger: `competition/CLAIMS.md`.

Team lead: @DrAhmed7887
