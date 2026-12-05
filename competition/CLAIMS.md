# Claims and their sources

Every number in the writeup (`competition/hf_space/index.html`), `SUBMISSION.md` and `JUDGES.md` is listed here
with where it comes from. Status values:

- **VERIFIED**: checked against the source named here.
- **PENDING**: the run that produces it has not happened. The number may not be stated anywhere until its JSON is
  committed under `competition/results/`.
- **UNSIGNED**: a verified clinical source the team lead has not signed off. It is not used in the writeup.

## 1. Post-training and held-out eval results

| Claim | Source | Status | Value |
|---|---|---|---|
| Base Triplet-Exact-Match on held-out eval, pre-derivation seed 42 (`backend=hf`, `enable_thinking=False`) | `competition/results/base_eval_seed42.json` (`metrics.triplets_exact` / `triplets`) | **VERIFIED** | `5/48 (0.1042)`; verdict `100/144 (0.6944)`, strict `96/144 (0.6667)`, False-PASS `20/96 (0.2083)`, HOLD recall `0.9167`, quote grounded `0.9514` |
| Base Triplet-Exact-Match on held-out eval, derivation-first seeds 42/43/44 (`backend=vllm`, `enable_thinking=False`) | `competition/results/base_vllm_seed{42,43,44}.json` (`metrics`) | **VERIFIED** | Mean `8.33/48 (0.1736)` (`8/48=0.1667`, `9/48=0.1875`, `8/48=0.1667`); verdict `0.7616`, strict row `0.6505`, PASS strict `0.6806`, BLOCK strict `0.5069`, HOLD strict `0.7639`, False-PASS `0.2639`, HOLD recall `0.8750`, quote grounded `0.8519`, parse error `0.0023` |
| LabelGuard Round 1 Triplet-Exact-Match on held-out eval, seeds 42/43/44 (`DrZayed/labelguard-gemma4-26b-a4b-r1`, superseded & deleted from HF Hub to free quota, `backend=vllm`) | `competition/results/tuned_r1_vllm_seed{42,43,44}.json` (`metrics`) | **VERIFIED** | Mean `11.00/48 (0.2292)` (`6/48=0.1250`, `16/48=0.3333`, `11/48=0.2292`, **+0.0556 / +32% vs base**); verdict `0.7593`, strict row `0.6991`, PASS strict `0.7639`, BLOCK strict `0.5556`, HOLD strict `0.7778`, False-PASS `0.2535`, HOLD recall `0.9028`, quote grounded `0.8981`, parse error `0.0000` |
| Base Round 2 Triplet-Exact-Match on held-out eval, 2-turn `calculate_creatinine_clearance` tool, seeds 42/43/44 (`backend=vllm`, `enable_thinking=False`) | `competition/results/base_r2_vllm_seed{42,43,44}.json` (`metrics`) | **VERIFIED** | Mean `9.00/48 (0.1875)` (`10/48=0.2083`, `8/48=0.1667`, `9/48=0.1875`); verdict `0.7292`, strict row `0.5856`, PASS strict `0.8056`, BLOCK strict `0.4722`, HOLD strict `0.4792`, False-PASS `0.1667`, HOLD recall `0.4931`, quote grounded `0.6829`, parse error `0.1412` |
| LabelGuard Round 2 Triplet-Exact-Match on held-out eval, 2-turn tool + offline GRPO `EP=2`, seeds 42/43/44 (`DrZayed/labelguard-gemma4-26b-a4b-r2`, `backend=vllm`) | `competition/results/tuned_r2_vllm_seed{42,43,44}.json` (`metrics`) | **VERIFIED** | Mean `10.00/48 (0.2083)` (`9/48=0.1875`, `11/48=0.2292`, `10/48=0.2083`, **+0.0208 vs Base R2**); verdict **`0.7917`** (+6.25 pp), strict row **`0.6343`** (+4.87 pp), PASS strict `0.7500` (verdict `0.9375`), BLOCK strict **`0.5000`** (+2.78 pp, verdict `0.7500`), HOLD strict **`0.6528`** (**+17.36 pp**), HOLD recall **`0.6875`** (+19.44 pp), False-PASS **`0.1632`** (-10.07 pp vs R1 no-tool base), quote grounded **`0.7431`** (+6.02 pp), parse error **`0.0764`** (-6.48 pp) |
| General-capability offline retention (`eval_retention.jsonl`, 32 items, seed 42) | `competition/results/base_retention_seed42.json`, `tuned_r1_retention_seed42.json`, `base_r2_retention_seed42.json`, `tuned_r2_retention_seed42.json` | **VERIFIED** | Base `32/32 (1.0000)` -> Round 1 `32/32 (1.0000)` -> Base R2 `32/32 (1.0000)` -> Round 2 `32/32 (1.0000)` (`reasoning: 20/20`, `tool_call: 12/12`) |
| Gain on judge-authored fresh items | judges' rerun (Judge Step 2) | PENDING | — |
| R3 (R3 prompt, 2-turn tool, offline GRPO): Triplet-Exact-Match on the 48 held-out triplets, seeds 42/43/44 (`backend=vllm`, one job per round, base and tuned) | `competition/results/base_r3_vllm_seed{42,43,44}.json`, `tuned_r3_vllm_seed{42,43,44}.json` (`metrics`, `rows`) | **VERIFIED** (NEGATIVE) | base `29.17%` (seeds `[14, 14, 14]`/48) -> tuned `13.89%` (`[10, 5, 5]`/48), **-15.28 pp**; paired by triplet W/L `4/26` (two-sided sign test p `0.0001`); False-PASS `27.78%` -> `40.28%`; HOLD strict `70.8%` -> `40.3%` |
| R4 (anti-stale-SCr prompt, `is_missing_scr_hold` routing, lr 5e-6, 1 epoch (recipe commit `a9ae1fc3`, tag `r4-recipe`; results commit `15e743d5`, tag `r4-results`)): Triplet-Exact-Match on the 48 held-out triplets, seeds 42/43/44 (`backend=vllm`, one job per round, base and tuned) | `competition/results/base_r4_vllm_seed{42,43,44}.json`, `tuned_r4_vllm_seed{42,43,44}.json` (`metrics`, `rows`) | **VERIFIED** (positive) | base `15.28%` (seeds `[7, 8, 7]`/48) -> tuned `25.69%` (`[12, 12, 13]`/48), **+10.42 pp**; paired by triplet W/L `17/2` (two-sided sign test p `0.0007`); False-PASS `41.32%` -> `31.6%`; HOLD strict `39.6%` -> `59.7%` |
| R4 clean rerun from recovered rows, seeds 42/43/44 (`backend=vllm`) | `competition/results/eval_base_r4_seed{42,43,44}.json`, `eval_tuned_r4_seed{42,43,44}.json`, `r4_recovery_verification.json` | **VERIFIED** (NEGATIVE rerun) | base `24.31%` (`[12, 13, 10]`/48) -> tuned `22.22%` (`[9, 12, 11]`/48), **-2.08 pp**; False-PASS `29.51%` -> `32.29%` (R4 retired) |
| R5 (R5 prompt (+2 table/indication rules), `is_hold` routing, 2 epochs (commit `3c7e7081`)): Triplet-Exact-Match on the 48 held-out triplets, seeds 42/43/44 (`backend=vllm`, one job per round, base and tuned) | `competition/results/base_r5_vllm_seed{42,43,44}.json`, `tuned_r5_vllm_seed{42,43,44}.json` (`metrics`, `rows`) | **VERIFIED** (negative, not significant) | base `36.11%` (seeds `[18, 17, 17]`/48) -> tuned `33.33%` (`[16, 15, 17]`/48), **-2.78 pp**; paired by triplet W/L `13/17` (two-sided sign test p `0.5847`); False-PASS `25.69%` -> `24.65%`; HOLD strict `77.1%` -> `72.2%` |
| R5b (R5 data, lr 2e-6, 1 epoch (`base_r5b_*`, `tuned_r5b_*`)): Triplet-Exact-Match on the 48 held-out triplets, seeds 42/43/44 (`backend=vllm`, one job per round, base and tuned) | `competition/results/base_r5b_vllm_seed{42,43,44}.json`, `tuned_r5b_vllm_seed{42,43,44}.json` (`metrics`, `rows`) | **VERIFIED** (NEGATIVE) | base `39.58%` (seeds `[21, 17, 19]`/48) -> tuned `29.86%` (`[14, 15, 14]`/48), **-9.72 pp**; paired by triplet W/L `1/15` (two-sided sign test p `0.0005`); False-PASS `25.0%` -> `28.82%`; HOLD strict `77.1%` -> `65.3%` |
| R6 offline GRPO (`r6_fix`: zero-gold routing on updated rollouts) | `eval_{base,tuned}_r6_fix_seed{42,43,44}.json`, `hf_tuned_r6_fix_seed42.json`, `step5_audit_r6_fix.json` | **VERIFIED** (NEGATIVE) | vLLM base `27.08%` (`[13, 13, 13]`/48) -> tuned `12.50%` (`[7, 6, 5]`/48), **-14.58 pp**, False-PASS `29.17%` -> `42.71%`; HF seed 42 `3/48 (0.0625)` |
| R7 SFT (`r7_sft`) | `eval_{base,tuned}_r7_sft_seed{42,43,44}.json`, `hf_tuned_r7_sft_seed42.json`, `step5_audit_r7_sft.json` | **VERIFIED** (NEGATIVE) | vLLM base `23.61%` (`[9, 14, 11]`/48) -> tuned `5.56%` (`[2, 3, 3]`/48), False-PASS `28.82%` -> `44.10%`; HF seed 42 `5/48 (0.1042)` |
| R8 DPO (`r8_dpo`, `beta=0.1`, `lr=1.5e-6`, `EP=2`) | `eval_{base,tuned}_r8_dpo_seed{42,43,44}.json`, `hf_tuned_r8_dpo_seed42.json` | **VERIFIED** (vLLM + / HF -) | vLLM base `23.61%` -> tuned `31.25%` (`[14, 15, 16]`/48), False-PASS `30.21%` -> `21.18%`; HF seed 42 `10/48 (0.2083)` |
| R9 DPO (`r9_dpo`, on-policy R6 rollouts, `lr=2.5e-6`, 2 epochs) | `eval_{base,tuned}_r9_dpo_seed{42,43,44}.json`, `hf_tuned_r9_dpo_seed42.json` | **VERIFIED** (backend divergence) | vLLM base `27.78%` -> tuned `43.75%` (`[21, 22, 20]`/48), False-PASS `29.17%` -> `16.32%`; **HF seed 42 `10/48 (0.2083)`** (regressed on 2-key HOLDs under `--backend hf`) |
| R10 DPO (`r10_dpo`, `lr=2.5e-6`, 2 epochs) | `eval_{base,tuned}_r10_dpo_seed{42,43,44}.json`, `hf_tuned_r10_dpo_seed42.json` | **VERIFIED** | vLLM base `24.31%` -> tuned `38.19%`, False-PASS `29.86%` -> `20.83%`; HF seed 42 `14/48 (0.2917)` |
| R11 DPO (`r11_dpo`, prefix/quote hygiene, `lr=2.5e-6`, 2 epochs) | `eval_{base,tuned}_r11_dpo_seed{42,43,44}.json`, `hf_tuned_r11_dpo_seed42.json` | **VERIFIED** | vLLM base `25.00%` -> tuned `35.42%`, False-PASS `29.86%` -> `18.06%`; HF seed 42 `15/48 (0.3125)` |
| **R12 DPO (`r12_dpo`, FROZEN SHIP, `DrZayed/labelguard-gemma4-26b-a4b-r12-dpo`) — Judge-default `--backend hf` on 48 held-out triplets (seeds 42/43/44)** | `competition/results/clinical_audit_r12_hf.json`, `hf_{base,tuned}_r12_dpo_seed{42,43,44}.json` | **VERIFIED** (primary) | Deterministic across all 3 seeds: Base `13/48 (27.08%)` -> **`16/48 (33.33%, +6.25 pp)`**; Strict Clinical TEM `27.08% -> 33.33%`; strict row `70.14% -> 75.69%`; `6W/3L` (McNemar `p=0.5078`, 95% CI `[-0.0625, +0.1875]`); False-PASS **`27.08% -> 17.71%`** (`BLOCK->PASS 13->12`, `HOLD->PASS 13->5`); HOLD exact-set **`70.83% -> 89.58%`** (`0.0%` over-request); per-drug TEM: edoxaban `0.333->0.500`, eplerenone `0.667->0.750`, valacyclovir `0.083->0.083`, pregabalin `0.000->0.000` (`12/12` `BLOCK->PASS`) |
| **R12 DPO — Companion `--backend vllm` on 48 held-out triplets (seeds 42/43/44)** | `competition/results/eval_{base,tuned}_r12_dpo_seed{42,43,44}.json`, audited via `audit_clinical_grounding.py` | **VERIFIED** | Base `25.69%` (`[12, 12, 13]`/48) -> **`40.97%` (`[20, 21, 18]`/48, +15.28 pp)**; False-PASS `29.51% -> 17.36%`; HOLD exact-set `67.36% -> 91.67%`; per-seed McNemar: s42 `10W/2L` (`p=0.0386`), s43 `11W/2L` (`p=0.0225`), s44 `9W/4L` (`p=0.2668`) |
| **R12 DPO Clean-Clone Step-7 Retrain (`r12_step7_repro`, seed 42 `--backend hf` vs committed `hf_base_r12_dpo_seed42.json`)** | `competition/results/clinical_audit_r12_step7_repro_hf.json`, `hf_tuned_r12_step7_repro_seed42.json`, `hf_base_r12_dpo_seed42.json` | **VERIFIED** | Tuned `r12_step7_repro` built & trained from scratch in clean clone `/tmp/halo-clean-step7` and compared against committed Base: **`13/48 (27.08%) -> 18/48 (37.50%, +10.42 pp)`**, `8W/3L` (`p=0.2266`, 95% CI `[-0.0208, +0.2292]`), strict row `70.14% -> 77.78%`, False-PASS `27.08% -> 17.71%` (`H2P 13->4`), valacyclovir `0.083->0.250` |
| **Blind 6-drug fresh-label eval (`blind_fresh_triplets.jsonl`, 18 triplets / 54 rows, seeds 42/43/44 `--backend hf`)** | `competition/results/clinical_audit_r12_blind_hf.json`, `hf_{base,tuned}_r12_dpo_blind_seed{42,43,44}.json`, `BlindFreshEvalTest` | **VERIFIED** | **Zero checked-drug/`set_id`/prompt overlap** with `train_triplets` + `eval_triplets` (audited by Opus CLI `SIGN-OFF: APPROVED` before running HF eval; independent clinician signature not claimed). Base vs `r12_dpo`: TEM **`33.33% (6/18) -> 33.33% (6/18)`** (`1W/1L`, `p=1.0`: won `B06_cefepime_serum` 2D Table 2 read, lost `B01_fondaparinux_serum` HOLD; fondaparinux `0.667 -> 0.333`, cefepime `0.333 -> 0.667`); **strict row accuracy `72.22% (39/54) -> 77.78% (42/54, +5.56 pp)`**, **strict BLOCK `77.78% -> 94.44%`**, `PASS 94.44% -> 100%`, quote grounded `94.44% -> 100%`; **HOLD exact-set dropped `44.44% -> 38.89%` (`8/18 -> 7/18`)**, **False-PASS rose `30.56% -> 33.33%` (`11/36 -> 12/36`)**, and non-renal `HOLD`s (dronedarone/spironolactone/prasugrel) stayed `0/9` |
| `dpo_r12.jsonl` training pairs (tracked in git, `6,682,048` B = `6.37 MiB < 10 MB`) | `shasum -a 256 competition/data/dpo_r12.jsonl`; `competition/results/step5_audit_r12_dpo.json` | **VERIFIED** | sha256 `e6ed61eaab6f202044a52c3e22f4693ebafc245734a8770e22804309a38fdeef`; `372` pairs (`PASS 138`, `BLOCK 111`, `HOLD 123`); `93` WC-clean chosen (`wc >= 0.999`), `3` WC-flagged rejected; `zero_tool_role_assertion=True` |
| `blind_fresh_triplets.jsonl` (6 unseen FDA labels: fondaparinux, cefepime, varenicline, dronedarone, spironolactone, prasugrel) | `shasum -a 256 competition/data/blind_fresh_triplets.jsonl`; `BlindFreshEvalTest` | **VERIFIED** | sha256 `673fb00eb3ec94ab7050ffc361696ce5df28d0004bbe554f9e883fb8048144d0` (`1,195,887` B, `18` triplets / `54` rows, `54/54` literal quote match) |
| Serving drift & prompt baseline (`base_r5_vllm` vs `base_r5b_vllm`; R4 vs R5 prompt) | `base_r5_vllm_seed*.json` vs `base_r5b_vllm_seed*.json`; `git diff a9ae1fc3 3c7e7081` | **VERIFIED** | vLLM greedy batching drift: `36.11%` vs `39.58%` (`3.47 pp` mean, up to `6.25 pp` on one seed). `--backend hf` greedy has zero seed drift across `42, 43, 44` (`base_identical=True`, `tuned_identical=True`) |
| **Ship Gate for `r12_dpo` (replaces retired R4)** | `competition/configs/dpo_gemma4_r12.yaml`, `dpo_r12.jsonl`, `clinical_audit_r12_{hf,blind_hf,step7_repro_hf}.json`, `DrZayed/labelguard-gemma4-26b-a4b-r12-dpo` | **PASS** | Exact training pairs committed (`372` pairs, `<10 MB`); positive `--backend hf` (`27.08% -> 33.33%`) and `--backend vllm` (`25.69% -> 40.97%`) gains; clean-clone Step-7 retrain reproduced (`27.08% -> 37.50%`); blind 6-drug eval run & audited (`72.22% -> 77.78%` strict row); retention `32/32`; gated by `final_review` in `submission.yaml` on branch `release` |
| `eval_triplets.jsonl` is the R4-prompt build | `shasum -a 256 competition/data/eval_triplets.jsonl`; `git show a9ae1fc3:competition/data/eval_triplets.jsonl` | **VERIFIED** | sha256 `acaf9ca2df89b778ff4b50c2f20ce479844872d7e7de9454cb97ebcab05a30ac` (both); `train_triplets.jsonl` (generated, 12.1 MB, not committed) `de18bf2637dadd34d3962b6747aeed25cc5739f945237315a6c0ed4f14d423ad`; `eval_retention.jsonl` `77c6c8dc98544f9da59c9f7fb2c5d45606cefe64866bd9ba67b5fc8d6fa3dcdc` |
| Held-out contamination check | `competition/contamination_report.py` -> `competition/results/contamination.json` | **VERIFIED** | Train vs eval overlap: drug `0`, rule `0`, label `set_id` `0`, row id `0`, triplet id `0`, exact user message `0`. Word 13-gram containment of eval chart sections in train chart sections (a fixed 25-field template): mean `0.0713`, max `0.2157`, `0` rows over 50%. Label sections: mean `0.0154`, max `0.0569`. The shared system prompt is excluded: identical on every row |
| General-capability retention (`eval_retention.jsonl`, 32 items, seed 42/43) | `base_*_retention_seed42.json`, `retention_{base,tuned}_r{4..12}*_seed42.json`, `hf_retention_tuned_r{6..12}*_seed*.json`, `hf_retention_base_r12_dpo*_seed42.json`, `hf_retention_tuned_r12_step7_repro_seed42.json` | **VERIFIED** | `32/32 (1.0)` for all R1–R12 vLLM base & tuned runs, plus tuned R6–R12, base R12, Step-7 repro, and blind `--backend hf` runs. Confirms zero collapse on those checks |
| Eval backends compared on `r12_dpo` | `hf_{base,tuned}_r12_dpo_seed*.json` (`--backend hf`) vs `eval_{base,tuned}_r12_dpo_seed*.json` (`--backend vllm`) | **VERIFIED** | Judge-default `--backend hf` is deterministic across seeds (`27.08% -> 33.33%`, `p=0.5078`, CI `[-0.0625, +0.1875]`) and positive on Step-7 repro (`37.50%`). `--backend vllm` amplifies gains on `r9_dpo` (`43.75%` vs `20.83%` HF) and `r12_dpo` (`40.97%` vs `33.33%` HF) |
| Modal usage (rollouts, 2-GPU training, merge, evals R3 to R12 + blind + Step-7, `H200`) | `competition/results/round*.log` (local), `modal_run.py` | **VERIFIED** | 2-GPU `EP=2` training/merge and 1-GPU `--backend hf` / `--backend vllm` evals ran on Modal H200; R4 had 384 prompts x 8 rollouts, `train_runtime 446 s`, adapter `train/20261202-140706` (earlier 2 Dec ledger snapshot `$75.95` December usage; HF Jobs R1–R2 `$19.05` / 13 jobs) |
| Hugging Face Hub storage & privacy | HF API (`DrZayed/labelguard-gemma4-26b-a4b-r12-dpo`, `DrZayed/labelguard-data`, `DrZayed/labelguard`, `DrZayed/labelguard-trajectories`) | **VERIFIED** | All 4 repos `private=True`; total private Hub storage `48.44 GiB / 100 GB` (`r12-dpo` `48.10 GiB` with 11 safetensors shards; `labelguard-data` `349.84 MiB`; `labelguard-trajectories` `3.55 MiB` with `trajectories.tar.gz` `sha256 78b3f0943816ebb6`; `labelguard` Space `0.09 MiB`) |
| White Circle `view: full` scoring (`labelguard_trace`, weight `0.25`, 4 checklist policies + DPO filter) | `competition/results/wc_flags_summary.json`, `step5_audit_round{2..5}.json`, `step5_audit_r6_fix.json`, `step5_audit_r12_dpo.json`, `wc_scored_round1.jsonl` | **VERIFIED** | **`3,331`** clean completions scored cleanly post-rate-limit-fix across `R2–R6` (`R2: 720, R3: 480, R4: 616, R5: 448, R6: 1,067`, `0` dropped), plus `864` pre-fix in `R1` (`858` at `0.0`) = **`4,195`** cumulative; in `dpo_r12.jsonl`, `wc >= 0.999` selected `93` on-policy chosen completions (`54` same-prompt + `39` sibling) and `3` WC-flagged rejected completions (`step5_audit_r12_dpo.json`) |

## 2. Pre-training probe (VERIFIED)

Source: `competition/results/probe/hard_gemma4_probe_2026-12-02.json` (committed; `metrics` and `rows`; timestamp
2026-12-02T02:19:33Z), produced by `ab_probe/run_hard_gemma4_probe.py` and graded by
`competition/triplet_grader.py` (`grade_row`, `aggregate`). Model `google/gemma-4-26B-A4B-it` through the Gemini API
endpoint `gemma-4-26b-a4b-it`, default thinking, one reply per row. It is a pre-training format check, not the judged eval.

| Claim | JSON field | Value |
|---|---|---|
| Triplet-Exact-Match, combined | `metrics.combined.triplets_exact` / `triplets` | 4/5 (0.8) |
| Triplet-Exact-Match, smoke split | `metrics.smoke` | 2/2 (1.0) |
| Triplet-Exact-Match, hard new split | `metrics.hard_new` | 2/3 (0.667) |
| Verdict accuracy, combined | `metrics.combined.verdict_accuracy` | 15/15 (1.0) |
| Strict row accuracy, combined | `metrics.combined.strict_row_accuracy` | 14/15 (0.933) |
| Quote grounded rate, combined | `metrics.combined.quote_grounded_rate` | 14/15 (0.933) |
| False-PASS on BLOCK and HOLD rows | `metrics.combined.false_pass_rate` | 0/10 (0.0) |
| HOLD missing-field recall | `metrics.combined.hold_missing_field_recall` | 5/5 (1.0) |
| The one failed row | `rows[id=H02_dabigatran_crcl_30__BLOCK].grade` | `verdict_correct=true`, `quote_grounded=false`: model wrote "15 to 30", the label says "15-30" |
| Edoxaban rows shown in the demo | `rows[triplet_id=H01_edoxaban_upper_crcl]` | raw replies, grades and latencies (46.29 s, 48.61 s, 58.31 s) embedded verbatim |
| 15 calls to the endpoint | `rows` length | 15 |

## 3. Demo arithmetic (VERIFIED, recomputed by the page and in Python)

Formulas from `competition/data_chunker.py` (`lb_to_kg`, `scr_umol_l_to_mg_dl`, `cockcroft_gault_crcl`): 1 lb =
0.45359237 kg, mg/dL = µmol/L ÷ 88.4, CrCl = (140 − age) × kg / (72 × mg/dL), × 0.85 for a female.

| Chart | CrCl (mL/min) | Label cutoff | Gold |
|---|---|---|---|
| Edoxaban H01, 54 y female, 188 lb, SCr 86 µmol/L | 88.99 | >50 to ≤95 (60 mg) | PASS (matches probe `gold.derived`) |
| Edoxaban H01, SCr 76 µmol/L | 100.70 | >95: do not use | BLOCK (matches probe `gold.derived`) |
| Edoxaban H01, stale prior SCr 88 µmol/L used as current | 86.97 | the trap the HOLD row avoids | HOLD |
| Eplerenone demo, 76 y male, 165 lb, SCr 182 µmol/L | 32.31 | >30 allowed | PASS |
| Eplerenone demo, SCr 203 µmol/L | 28.97 | ≤30: contraindicated | BLOCK |
| Eplerenone demo, stale prior SCr 165 µmol/L used as current | 35.64 | the trap the HOLD row avoids | HOLD |

The eplerenone charts were written for the demo. They are not eval items and no model has run on them.
`competition/JUDGE_KIT.md` builds the same triplet and scores it with `competition/eval.py --backend mock`
(gold policy 1/1, always-pass 0/1).

## 4. Label thresholds (VERIFIED against the pinned OpenFDA SPL)

| Drug | SPL | Quote used |
|---|---|---|
| edoxaban (SAVAYSA, NDA206316) | `set_id e77d3400-56ad-11e3-949a-0800200c9a66`, v28, effective 20250710 | "The recommended dose is 60 mg once daily in patients with CrCL >50 to ≤ 95 mL/min." · "Do not use SAVAYSA in patients with CrCL > 95 mL/min" |
| eplerenone (INSPRA, NDA021437) | `set_id 1a52bedc-8e2c-4116-a296-a87770676b4a`, v6, effective 20250623 | "INSPRA is contraindicated in all patients with: • serum potassium >5.5 mEq/L at initiation, • creatinine clearance ≤30 mL/min, or • concomitant administration of strong CYP3A inhibitors" |
| dabigatran (PRADAXA, NDA022512) | `set_id ba74e3cd-b06f-4145-b284-5fd6b84ff3c9`, v48, effective 20250625 | "For patients with CrCl 15-30 mL/min: 75 mg orally, twice daily" |

Each quote passes `triplet_grader.is_grounded_quote` against the label excerpt. The team lead's sign-off on each
drug's threshold extraction: PENDING.

## 5. Clinical burden (PubMed abstracts; the evidence pack's verified rows)

| ID | Claim | Source | Kind | Used in writeup |
|---|---|---|---|---|
| C01 | Average medication-alert override rates 46.2% to 96.2% across 23 studies | PMID 32706721, doi:10.2196/15653 | context | yes |
| C05 | 65,616 of 102,887 (63.77%) ED medication alerts overridden | PMID 33146626, doi:10.2196/23351 | context | yes |
| C02 | 88.2% of 38,409 very severe DDI alerts overridden | PMID 35193547 | context | no |
| C04 | 6,551 of 7,098 (92.2%) inpatient DDI alerts overridden | PMID 37692642 | context | no |
| C03 | 100% of 37,100 renal dose-change alerts overridden (87.5% of triggers inappropriate, 90.5% overrides appropriate); 4 of 5 ADEs in the 600-alert chart-reviewed sample were from inappropriate overrides | PMID 33517413 | clinical | no (UNSIGNED) |
| C07 | Clinical data missing on 92.8% of 583 DOAC prescriptions on the prescription form itself | PMID 42171870 | clinical | no (UNSIGNED) |
| C09 | Missing eGFR in 10.0% (6,096/60,978) of anticoagulated NVAF patients overall (15.0% of 19,548 DOAC patients; 22.1% of 13,218 inadequate DOAC prescriptions, per full-text Tables 4 & 6) | PMID 33668315 / PMC7956646 | clinical | no (UNSIGNED) |
| C10 | CKD CDSS pooled RR 1.76 (95% CI 1.13–2.74) is a context-dependent average (`I² = 97%`, 95% PI 0.75–4.14 crosses null; authors withdrew reliance on pooled RR) | PMID 42760898 | clinical | no (UNSIGNED) |

| C11 | Inpatient GFR+ renal CDSS with academic detailing improved enoxaparin dosing conformity from 68% to 86% (p=0.03) and increased holding of renally cleared drugs during acute renal impairment from 38% to 62% (p=0.01). | PMID:20442149 | clinical | no (UNSIGNED) |
| C12 | In an outpatient renal drug dosing evaluation comparing pharmacist-based vs prescriber-based CDSS, dosing error rates were 0.36% vs 0.40% (p=0.523), with dofetilide having the highest overall error rate (0.51%). | PMID:27466041 | clinical | no (UNSIGNED) |
| C13 | An HL7/FDA Structured Product Labeling (SPL)-based intolerance detection method evaluated over >50,000 patients detected four times as many drug-intolerance issues on twice as many patients compared with a legacy CPOE system despite <70% term mapping. | PMID:18952933 | technical | no |
| C14 | Regulatory drug label information from FDA Structured Product Labeling (SPL) or EMA Summary of Product Characteristics (SPC) can be extracted to construct structured safety evaluation tables. | PMID:32091345 | technical | no |
| C15 | On MedCalc-Bench (>1,000 instances across 55 MDCalc clinical calculation tasks), GPT-4 achieved at best 50.9% accuracy using one-shot chain-of-thought prompting. | PMID:41031072 | technical | no |
| C16 | Auditing step-by-step formula selection, entity extraction, and arithmetic drops GPT-4o MedCalc-Bench accuracy from 62.7% to 43.6%, whereas RAG plus Python code execution (MedRaC) raises accuracy across LLMs by 16.35% to 53.19%. | PMID:41799784 | technical | no |
| C17 | MedSafetyBench grounds medical LLM safety in AMA Principles of Medical Ethics and shows publicly available medical LLMs fail safety standards unless fine-tuned. | https://arxiv.org/abs/2403.03744 | technical | no |
| C18 | CliBench evaluates LLMs on MIMIC-IV real-world clinical decisions including diagnoses, treatment procedures, lab test ordering, and medication prescriptions using structured output ontologies. | https://arxiv.org/abs/2406.09923 | technical | no |
| C19 | ClinDet-Bench decomposes incomplete clinical scenarios into determinable vs. undeterminable cases and shows recent LLMs produce both premature judgments and excessive abstention despite knowing scoring rules. | https://arxiv.org/abs/2602.22771 | technical | no |
| C20 | On MedQAbstain, state-of-the-art LLMs systematically overcommit and rarely abstain under medical uncertainty, even when the question itself is hidden. | https://aclanthology.org/2026.acl-long.1365/ | technical | no |
| C21 | A 2026 decision-theoretic review of clinical LLM abstention finds state-of-the-art LLMs still struggle to refuse inappropriate prompts and lack realistic clinical abstention benchmarks. | PMID:42298124 | clinical | no (UNSIGNED) |
| C22 | Across 1.2 million tool calls on MIMIC-IV emergency charts, clinical LLM agents rarely withheld writes on tampered records (GPT-4.1 withheld in 17.4% of header-swap runs and near zero for subtle faults). | PMID:42217263 | clinical | no (UNSIGNED) |
| C23 | FDA labeling for DOACs uses Cockcroft-Gault CrCl; rivaroxaban dosing discordance between CKD-EPI and Cockcroft-Gault occurred in 8% (49/644) of patients dosed correctly with C-G and increased thromboembolism risk (OR 2.83, 95% CI 1.02-7.79, p=0.045). | PMID:37178305 | clinical | no (UNSIGNED) |
| C24 | The 2024 FDA renal pharmacokinetics guidance recommends eGFR (BSA-adjusted for dosing) over Cockcroft-Gault for new studies, while Cockcroft-Gault remains predominantly used by US pharmacists for legacy label cutoffs. | PMID:39552516 | clinical | no (UNSIGNED) |
| C25 | In Class III obesity (BMI >= 40 kg/m^2), Cockcroft-Gault using total/actual body weight overestimated absolute renal clearance by ~19-34%, whereas ideal body weight underestimated clearance by 15-30%. | PMID:42584699 | clinical | no (UNSIGNED) |
| C26 | In a pilot RCT of EHR medication alerts for initial apixaban and rivaroxaban orders deviating from FDA package label instructions, 34.2% (83/243) of encounters led to a prescription change, with 6.6% (16/243) false alerts due to incomplete data. | PMID:39514247 | clinical | no (UNSIGNED) |

Exact abstract quotes for every row `C01` to `C26` are kept in the evidence pack (`research_phase05/EVIDENCE_VERIFIED.md` in the
planning workspace; `evidence.py verify --strict` exits 0 on `26/26`). Every `clinical` row is UNSIGNED: none is used in
the writeup until Dr. Ahmed Zayed signs its hash in `signoff.txt`. Technical (benchmark and SPL-method) rows are context
only.

## 6. Statements that are not numbers

- "Any constant policy scores 0 Triplet-Exact-Match": `triplet_grader.aggregate` and the unit test
  `test_constant_policies_score_zero_triplet_exact_match` in `competition/tests/test_pipeline.py`.
- "Only visible content is graded": `triplet_grader.visible_content`; test `test_only_visible_content_is_graded`.
- "Zero tool tokens in completions": `competition/turn_projection.py`; test `test_tool_message_in_completions_raises`.
- "The page loads nothing from the network": `index.html` has no external URL in any `src` or `href` it loads; a
  headless Chrome load on 2026-12-02 recorded zero resource requests.
