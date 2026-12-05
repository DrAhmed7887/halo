# Submission: LabelGuard

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable (post-training track)
- Best-use tracks: modal, white-circle, firecrawl
- Team lead: @DrAhmed7887
- Branch of the public fork that holds the final code: release

## What changed and why

LabelGuard post-trains Gemma 4 (`google/gemma-4-26B-A4B-it`) with Halo's `DistributedDPOTrainer` (`scripts/training/preference/dpo.py`, LoRA `r=64`, `alpha=128` on attention projections, `EP=2` on two GPUs, thinking-off chat template, recipe `competition/configs/dpo_gemma4_r12.yaml`) to answer one focused question cleanly: **"Does the order pass this specific FDA label check?"** Given an FDA label excerpt and a fixed 25-field patient chart, it outputs `PASS`, `BLOCK`, or `HOLD_MISSING_CONTEXT` when a decisive field is silently omitted or stale (>30 days old).

Items are minimal-edit triplets (`PASS`, `BLOCK`, `HOLD_MISSING_CONTEXT`) built deterministically from pinned OpenFDA single-ingredient innovator NDA labels (`12` development drugs: `8` training, `4` held-out eval; plus `6` completely disjoint blind drugs for post-selection evaluation). Derived values (Cockcroft-Gault CrCl from pounds and µmol/L) sit near the label boundary, and multi-turn tool-use rollouts project tool outputs out of loss tokens (`competition/turn_projection.py`). The shipped candidate **R12 DPO** (`r12_dpo`) trains on `372` preference pairs (`competition/data/dpo_r12.jsonl`, `sha256 e6ed61eaab6f2020`, `6.37 MiB` tracked in git) built from on-policy R6 rollouts filtered by White Circle (`wc >= 0.999`), turn-1/turn-2 tool and stale-lab HOLD hygiene pairs, and contiguous label table-quote contrasts. All competition code lives under `competition/`; nothing in `halo/` changes.

## Result

We measure **Triplet-Exact-Match (TEM)**: all three triplet variants must pass verdict accuracy, grounded verbatim label quotes, and `HOLD` `missing_field_recall == 1.0` (`0.0%` over-request across all runs), so any constant policy scores `0`. Because the judges' `eval_command` defaults to `--backend hf`, **--backend hf is reported as the headline gate**, alongside `--backend vllm` across rounds `R1–R12`. Every figure below is verified in [CLAIMS.md](CLAIMS.md):

### Frozen candidate (`r12_dpo`) across judge-default `--backend hf`, clean-clone Step 7, `--backend vllm`, and 6-drug blind eval

| Evaluation | Dataset & Backend | Base TEM | Tuned TEM | Δ pp | False-PASS base → tuned | Notes |
|---|---|---|---|---|---|---|
| **Held-out 4-drug eval (headline)** | `eval_triplets.jsonl` (`48` triplets, seeds `42/43/44`, `--backend hf`) | `27.08%` (`13/48`) | **`33.33%` (`16/48`)** | `+6.25` | **`27.08% → 17.71%`** | Deterministic across seeds; `6W/3L`, McNemar `p=0.5078`, 95% CI `[-0.0625, +0.1875]` (directional gain, not significant at `n=48`); `HOLD` exact-set `70.83% → 89.58%` |
| **Clean-clone Step-7 retrain** | `eval_triplets.jsonl` (seed `42`, `--backend hf`, tuned from `/tmp/halo-clean-step7` vs committed Base) | `27.08%` (`13/48`) | **`37.50%` (`18/48`)** | `+10.42` | **`27.08% → 17.71%`** | Retrained `r12_step7_repro` from scratch; `8W/3L`, `p=0.2266`, CI `[-0.0208, +0.2292]`; strict row `70.14% → 77.78%` |
| **Held-out 4-drug companion** | `eval_triplets.jsonl` (`48` triplets, seeds `42/43/44`, `--backend vllm`) | `25.69%` | **`40.97%`** | **`+15.28`** | **`29.51% → 17.36%`** | Seeds `[20, 21, 18]/48`; `HOLD` exact-set `67.36% → 91.67%`; s42 `10W/2L (p=0.0386)`, s43 `11W/2L (p=0.0225)`, s44 `9W/4L (p=0.2668)` |
| **Blind 6-drug unseen eval** | `blind_fresh_triplets.jsonl` (`18` triplets / `54` rows, `--backend hf`, seeds `42/43/44`) | `33.33%` (`6/18`) | `33.33%` (`6/18`) | `0.00` | `30.56% → 33.33%` | Strict row **`72.22% → 77.78%`** (`39/54 → 42/54`), strict `BLOCK` **`77.78% → 94.44%`**; regressions: `HOLD` exact-set `44.44% → 38.89%`, False-PASS `30.56% → 33.33%`, `fondaparinux` `0.667 → 0.333`, `0/9` non-renal `HOLD`s |

### Full R1–R12 progression (48 held-out triplets)

| Round | Method | vLLM Base → Tuned (3 seeds) | vLLM False-PASS | `--backend hf` Seed 42 | Notes |
|---|---|---|---|---|---|
| `R1–R2` | Offline GRPO (R1 1-turn, R2 2-turn tool) | `17.36% → 22.92%` / `18.75% → 20.83%` | `26.39% → 25.35%` / `16.67% → 16.32%` | — | Early pipeline validation |
| `R3` | Offline GRPO (R3 prompt) | `29.17% → 13.89%` | `27.78% → 40.28%` | — | Negative (`-15.28 pp`) |
| `R4` (orig / clean rerun) | Offline GRPO (anti-stale-SCr) | `15.28% → 25.69%` / `24.31% → 22.22%` | `41.32% → 31.60%` / `29.51% → 32.29%` | `—` (no tuned HF; Base `27.08%`) | Rerun regressed (`-2.08 pp`), R4 retired |
| `R5` / `R5b` | Offline GRPO (R5 prompt) | `36.11% → 33.33%` / `39.58% → 29.86%` | `25.69% → 24.65%` / `25.00% → 28.82%` | — | Negative on strong prompt (`-2.78` / `-9.72 pp`) |
| `R6` (`r6_fix`) | Offline GRPO (zero-gold routing) | `27.08% → 12.50%` | `29.17% → 42.71%` | Tuned `6.25%` (`3/48`) | Collapsed on off-policy drift |
| `R7` (`r7_sft`) | SFT (`train/sft`) | `23.61% → 5.56%` | `28.82% → 44.10%` | Tuned `10.42%` (`5/48`) | Collapsed to unsafe releases |
| `R8`–`R11` | DPO sweep (`r8`–`r11`) | `23.61% → 31.25%` … `43.75%` (`R9`) … `35.42%` (`R11`) | `29.17% → 16.32%` (`R9`) | Tuned `20.83%` (`R8/R9`) → `29.17%` (`R10`) → `31.25%` (`R11`) | `R9` peaked on vLLM (`43.75%`) but collapsed on HF 2-key HOLDs (`20.83%`) |
| **`R12` (`r12_dpo`, shipped)** | **DPO (`dpo_r12.jsonl`, `372` pairs)** | **`25.69% → 40.97%`** | **`29.51% → 17.36%`** | **Tuned `33.33%` (`16/48`; Step-7 `37.50%`)** | Beats Base on both HF & vLLM; retains `32/32` |

- **Where the gain comes from — and where it fails:** Under `--backend hf`, `r12_dpo` cuts `HOLD -> PASS` releases sharply (`13 -> 5` of `48`, raising `HOLD` exact-set accuracy from `70.83%` to `89.58%` with `0.0%` over-request), lifting `edoxaban` (`33.3% -> 50.0%`) and `eplerenone` (`66.7% -> 75.0%`). However, **`pregabalin` remains `0/12` on `BLOCK`** (`12/12` `BLOCK -> PASS` in both Base and Tuned, misreading Table 2's dose column), and on the blind 6-drug unseen test, `r12_dpo` fixes `cefepime` 2D Table 2 (`B06_cefepime_serum`) and all `3/3` ungrounded `prasugrel` BLOCK quotes (`strict BLOCK 77.78% -> 94.44%`), yet fails `0/9` non-renal `HOLD` rules (`active_bleeding`, `qtc_ms`, `potassium`), loses `B01_fondaparinux_serum` (`0.667 -> 0.333`), drops `HOLD` exact-set (`44.44% -> 38.89%`), and raises `False-PASS` (`30.56% -> 33.33%`).
- **Retention & Contamination:** `eval_retention.jsonl` (`32` items): `32/32` across all `R1–R12` vLLM runs plus tuned `R6–R12`, Base `R12`, Step-7, and blind `--backend hf` runs. Contamination: `results/contamination.json` verifies `0` shared checked drug, `set_id`, or user message between `train_triplets` (`384` rows) and `eval_triplets` (`144` rows); `BlindFreshEvalTest` verifies `0` checked-drug, `set_id`, or user-message overlap for the 6 blind drugs against `train_triplets` + `eval_triplets` (`dronedarone` appears only incidentally as a P-gp inhibitor name inside dabigatran's label excerpt, not as a checked drug).

## How to reproduce

Requires **Python `>= 3.10`** (`competition/eval.py` uses PEP 604 type unions; verified inside the Halo `3.12` container and local Python `3.11+`).

```bash
bash competition/run_eval.sh
```

To score a real model with the judge-default Hugging Face backend:
`BACKEND=hf MODEL=DrZayed/labelguard-gemma4-26b-a4b-r12-dpo bash competition/run_eval.sh` (loops seeds `42, 43, 44` on `competition/data/eval_triplets.jsonl`; run against `MODEL=google/gemma-4-26B-A4B-it` for Base). Judge single-run form: `python competition/eval.py --model {model} --seed {seed} --dataset {dataset}` (add `--backend vllm --base-url http://127.0.0.1:8000/v1` for the vLLM companion run). Retrain from committed pairs:
`torchrun --nproc_per_node=2 scripts/training/preference/dpo.py competition/configs/dpo_gemma4_r12.yaml --expert_parallel_size=2`.
Unit tests: `python3 -m unittest discover -s competition/tests -v`.

## What it builds on

- [whitecircle/halo](https://github.com/whitecircle/halo): `DistributedDPOTrainer` (used for the shipped `r12_dpo` checkpoint) plus offline GRPO/SFT trainers, EP, and LoRA.
- [OpenFDA drug labeling](https://open.fda.gov/apis/drug/label/), US Government public domain: the label text of the
  12 drugs, bundled unmodified under `competition/data/openfda/`, each pinned by its SPL `set_id`. Training: dofetilide,
  apixaban, dabigatran, rivaroxaban, sotalol, enoxaparin, gabapentin, oseltamivir. Held-out eval: edoxaban, eplerenone,
  valacyclovir, pregabalin. `python competition/data_chunker.py check-rules` checks every rule.
- [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html): its single-turn AST check of a tool call, reimplemented
  with Python's `ast` in `competition/triplet_grader.py`.

## Limits

Checks only whether an order passes a single quoted adult FDA label rule on single-ingredient NDA/BLA labels (`renal`, `potassium`, `QTc`, `bleeding`), not overall clinical suitability. No pediatric or hepatic dosing, and no DDI checking beyond listed chart fields. On held-out eval under `--backend hf`, `r12_dpo` still releases `12/12` `pregabalin` `BLOCK` orders (`0/12` Table 2 dose-column reads) and `5/48` `HOLD`s; on the 6-drug blind eval, it scores `0/9` on non-renal `HOLD`s (`dronedarone` QTc, `spironolactone` K, `prasugrel` bleeding) and ties Base on TEM (`6/18`) despite higher row-level strict accuracy (`72.22% -> 77.78%`). Gold is script-derived on synthetic charts; clinical literature rows (`C01` to `C26` in `CLAIMS.md`) remain UNSIGNED by a clinician and are not used as performance claims. Not a medical device.

- Fixed 25-field patient chart schema and synonym normalization: `competition/chart_schema.py`.
- OpenFDA SPL chunking, HTML table conversion, Cockcroft-Gault derivation, and silent-omission triplet builders: `competition/data_chunker.py`, `competition/build_dpo_r12.py`, `competition/build_blind_fresh_eval.py`.
- Assistant-only multi-turn rollout projection: `competition/turn_projection.py`.
- Deterministic Triplet-Exact-Match + AST tool grader & zero-key evaluator: `competition/triplet_grader.py`, `competition/audit_clinical_grounding.py`, `competition/eval.py`, `competition/run_eval.sh`.
- Provenance & post-eval error-analysis scripts (offline, never called by `run_eval.sh`): `competition/verify_fda_firecrawl.py`, `competition/audit_errors_multi_provider.py`.

## Platforms used

- Halo (`whitehalo==1.3.0`): `DistributedDPOTrainer` (`scripts/training/preference/dpo.py`) and offline GRPO/SFT across rounds `R1–R12`; `score-offline-grpo` calls White Circle.
- Modal (`H200`): `vLLM 0.32.0` rollouts, 2-GPU `EP=2` training and bf16 merges across `R3–R12` + clean-clone Step-7 repro, and 3-seed `--backend hf` & `--backend vllm` evals. (`$75.95` December usage at the 2 Dec ledger snapshot before R6–R12).
- White Circle: one `view: full` reward term (`labelguard_trace`, weight `0.25`, 4 checklist policies in `competition/whitecircle_policies.json`) scoring `4,195` cumulative completions across `R1–R6` (`3,331` clean post-rate-limit-fix in `R2–R6`, including `1,067` in `R6` with `0` dropped). In `dpo_r12.jsonl`, a `wc >= 0.999` preference filter directly selected `93` on-policy chosen completions and `3` WC-flagged rejected completions (`results/step5_audit_r12_dpo.json`).
- Firecrawl: `/v1/scrape` provenance cross-check verifying `10/10` live DailyMed FDA label pages for all held-out eval and blind-set drugs against vendored OpenFDA `set_id`s (`competition/verify_fda_firecrawl.py`, `competition/results/firecrawl_fda_verification.json`; never called at eval or retrain).
- OpenAI (`gpt-4o-mini`) & Meta (`muse-spark-1.3`): independent post-eval error-analysis audit of `r12_dpo`'s `pregabalin` Table 2 and blind non-renal `HOLD` failures (`competition/audit_errors_multi_provider.py`, `competition/results/multi_provider_error_audit.json`), alongside `sol-6.2-healthcare` used by the team lead during clinical/label review.
- Hugging Face: Jobs ran `R1` and `R2` (`$19.05`, 13 jobs). Hub repositories: checkpoint (`DrZayed/labelguard-gemma4-26b-a4b-r12-dpo`), dataset (`DrZayed/labelguard-data`), sanitized trajectories (`DrZayed/labelguard-trajectories`), and writeup Space (`https://huggingface.co/spaces/DrZayed/labelguard`).
- Not used: Baseten, Nebius, OpenRouter, Lovable.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @DrAhmed7887, 2026-12-02
