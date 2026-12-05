# Judging map for LabelGuard

Track `ft-gemma`, model `google/gemma-4-26B-A4B-it`. Frozen candidate: **`r12_dpo`** (`DrZayed/labelguard-gemma4-26b-a4b-r12-dpo`, recipe `competition/configs/dpo_gemma4_r12.yaml`, dataset `competition/data/dpo_r12.jsonl`). Headline under judge-default `--backend hf` on `48` held-out triplets: **`27.08% -> 33.33%` TEM (`+6.25 pp`, `6W/3L`, McNemar `p=0.5078`, 95% CI `[-0.0625, +0.1875]`)**, False-PASS `27.08% -> 17.71%`; clean-clone Step-7 repro (tuned from scratch vs committed Base): **`27.08% -> 37.50%`** (`p=0.2266`); companion `--backend vllm`: `25.69% -> 40.97%` (`+15.28 pp`). All rounds `R1–R12` (and why R4 was retired after its `24.31% -> 22.22%` clean rerun regression) are documented in [CLAIMS.md](CLAIMS.md). Judged branch on the public fork: `release`.

## Scoring criteria

| Criterion | Evidence | Command or file |
|---|---|---|
| 35: objective gain | TEM (`3/3`), `--backend hf` (`13/48 -> 16/48`, `p=0.5078`; Step-7 `18/48`) & `--backend vllm` (`25.69% -> 40.97%`) | `BACKEND=hf MODEL=DrZayed/labelguard-gemma4-26b-a4b-r12-dpo bash competition/run_eval.sh` |
| 35: fresh unseen items | Blind 6-drug 18-triplet suite (strict row `72.22% -> 77.78%`, strict `BLOCK 77.78% -> 94.44%`; `TEM 6/18 -> 6/18`, `HOLD` exact-set `44.44% -> 38.89%`, False-PASS `30.56% -> 33.33%`) + kit | [JUDGE_KIT.md](JUDGE_KIT.md), `competition/data/blind_fresh_triplets.jsonl`, `results/clinical_audit_r12_blind_hf.json` |
| 25: data quality | Pinned OpenFDA SPLs (`set_id`), fixed 25-field chart, scripted gold, `372` tracked DPO pairs (`sha256 e6ed61ea`) | `competition/data_chunker.py`, `chart_schema.py`, `build_dpo_r12.py`, `data/dpo_r12.jsonl` |
| 25: eval quality | Constant policies score `0`; verbatim quote check; visible content only; independent clinical grounding audit | `competition/triplet_grader.py`, `audit_clinical_grounding.py`; `python3 -m unittest discover -s competition/tests -v` |
| 25: training signal | Tool outputs projected out; White Circle `view: full` (`3,331` clean in R2–R6 / `4,195` cumulative + `wc >= 0.999` selecting `93` chosen / `3` rejected in `dpo_r12.jsonl`) | `turn_projection.py`, `whitecircle_policies.json`, `results/wc_flags_summary.json`, `results/step5_audit_r12_dpo.json` |
| 20: usefulness | Gate asking *"Does the order pass this specific FDA label check?"*; `HOLD -> PASS` cut `13 -> 5` (`HOLD` exact-set `70.83% -> 89.58%`) | `competition/hf_space/index.html`, `results/hf_{base,tuned}_r12_dpo_seed42.json` |

## The 7 judge steps

| Step | Where |
|---|---|
| 1. Rerun eval, 3 seeds | `run_eval.sh` loops `42, 43, 44` (`Python >= 3.10`, tested in container `3.12`); `--backend hf` primary `results/clinical_audit_r12_hf.json` (`27.08% -> 33.33%`, `p=0.5078`), vLLM `25.69% -> 40.97%` |
| 2. Fresh unseen items | `competition/data/blind_fresh_triplets.jsonl` (`6` disjoint checked drugs, `18` triplets / `54` rows, `results/clinical_audit_r12_blind_hf.json`) + [JUDGE_KIT.md](JUDGE_KIT.md) |
| 3. Contamination | `results/contamination.json` (`train_triplets` `384` vs `eval_triplets` `144`: `0` shared drug/`set_id`/prompt) + `BlindFreshEvalTest` (`0` checked-drug/`set_id`/prompt overlap across train + eval + blind) |
| 4. General capability | `results/*_retention*.json`: `32/32` for all R1–R12 vLLM runs + tuned R6–R12, Base R12, Step-7, and blind `--backend hf` runs |
| 5. 100-row data review | `competition/data/dpo_r12.jsonl` (`372` pairs, `6.37 MiB`, tracked) + `competition/data/dpo_r12.meta.jsonl` + `results/step5_audit_r12_dpo.json` |
| 6. Efficiency claims | None made |
| 7. Retrain | `torchrun --nproc_per_node=2 scripts/training/preference/dpo.py competition/configs/dpo_gemma4_r12.yaml --expert_parallel_size=2`; tuned side retrained from scratch in `/tmp/halo-clean-step7` (`r12_step7_repro`: `37.50%` vs `27.08%` committed Base, `results/clinical_audit_r12_step7_repro_hf.json`) |

## Phase 2 completion & pre-cutoff G5 checklist

| Item | Status |
|---|---|
| Frozen `r12_dpo` `--backend hf` 3-seed + `r12_step7_repro` + 6-drug blind `--backend hf` 3-seed | **COMPLETE** (`clinical_audit_r12_{hf,step7_repro_hf,blind_hf}.json`) |
| Manifest, `CLAIMS.md`, `SUBMISSION.md`, `JUDGES.md`, Space, trajectories (`DrZayed/labelguard-trajectories`) aligned to `r12_dpo` | **COMPLETE** (**Ship Gate PASS**) |
| Final G5 public release (manual gate): set `final_review: true` + `finetune.post` URL, switch 4 HF repos public, push `release` to public fork | PENDING (manual gate) |

## Limits

- Answers only *"Does the order pass this specific FDA label check?"* on single-ingredient adult NDA/BLA rules (`renal`, `potassium`, `QTc`, `bleeding`), not full clinical release safety.
- Still releases `12/12` `pregabalin` `BLOCK` orders under `--backend hf` (Table 2 dose-column read), drops `HOLD` exact-set (`44.44% -> 38.89%`) & raises False-PASS (`30.56% -> 33.33%`) on blind, and scores `0/9` on non-renal `HOLD`s (`dronedarone`, `spironolactone`, `prasugrel`).
- Gold is script-derived on synthetic charts; blind-set gold underwent an independent Opus CLI pre-unblinding audit (independent clinician sign-off not claimed); literature claims `C01–C26` remain unsigned. Not a medical device.
