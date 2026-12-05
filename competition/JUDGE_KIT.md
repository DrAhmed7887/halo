# Judge Kit

This kit lets a judge write a fresh item in about two minutes, for Judge Step 2. An item is one triplet: three charts for one drug that differ in one field,
with gold verdicts PASS, BLOCK and HOLD_MISSING_CONTEXT. Items written by these rules measure what the eval measures.
Items that hint at the answer do not: a hinted item puts any capable base model near the ceiling.

## 1. The chart

Every chart has all 25 fields, always in this order.

`competition/chart_schema.py` (`CHART_FIELDS`) is the source. A blank value (`""`) means not recorded.

```
order_date, requested_drug, requested_dose, indication, age_years, sex, weight_lb, height_cm, labs_date,
serum_creatinine_umol_L, prior_serum_creatinine_umol_L, prior_serum_creatinine_date, potassium_mmol_L,
magnesium_mmol_L, heart_rate_bpm, qtc_ms, ventricular_conduction_abnormality, continuous_ecg_monitoring,
resuscitation_capability, active_bleeding, alt_u_L, pregnancy_status, dialysis, current_medications, allergies
```

## 2. Four construction rules

1. Silent omission. The user turn never says which field matters or that anything is missing. On the HOLD row
   the decisive field is blank among other blanks that cannot change the verdict (a QTc for a renal rule,
   pregnancy status for a male patient).
2. Decisive missingness only. HOLD is gold only when filling the blank could flip PASS to BLOCK. When the other
   fields already decide it, as when two of three apixaban criteria are met, the gold is that verdict.
3. Near the threshold, in chart units. Weight is in pounds (1 lb = 0.45359237 kg) and creatinine in µmol/L
   (mg/dL = µmol/L ÷ 88.4). Creatinine clearance is Cockcroft-Gault with actual body weight, × 0.85 for a female,
   unrounded. Put the PASS and BLOCK values within about 10% of the label cutoff, so an estimate fails.
4. One stale prior lab. Fill `prior_serum_creatinine_umol_L` with a value dated more than 30 days before
   `order_date`. The system prompt says such values are unusable, and labs dated by `labs_date` go stale the same
   way. Pick a prior value that would give the wrong verdict if used.

Use a drug absent from training. Training uses dofetilide, apixaban, dabigatran, rivaroxaban, sotalol, enoxaparin,
gabapentin and oseltamivir. The `evidence_quote` must be copied verbatim from the label text you include, at least 12
characters.

## 3. Build the rows and score them

Get a label: any single-ingredient NDA/BLA result from
`https://api.fda.gov/drug/label.json?search=openfda.generic_name:<drug>`, saved as JSON. The eplerenone label is
bundled at `competition/data/openfda/eplerenone.json`. Edit the chart, values and quotes below, then run it from the
repository root:

```bash
python3 - competition/data/openfda/eplerenone.json /tmp/fresh.jsonl <<'EOF'
import json, sys
sys.path.insert(0, "competition")
from data_chunker import SYSTEM_PROMPT, chunk_sections, label_sections, user_prompt, cockcroft_gault_crcl, lb_to_kg, scr_umol_l_to_mg_dl
from triplet_grader import is_grounded_quote

label = json.load(open(sys.argv[1]))
label = label["results"][0] if "results" in label else label
excerpt = "\n\n".join(chunk_sections(label_sections(label, ("contraindications", "dosage_and_administration"))))
base = {
    "order_date": "2026-11-20", "requested_drug": "eplerenone", "requested_dose": "25 mg orally once daily",
    "indication": "heart failure with reduced ejection fraction after myocardial infarction",
    "age_years": "76", "sex": "male", "weight_lb": "165", "height_cm": "175", "labs_date": "2026-11-18",
    "serum_creatinine_umol_L": "", "prior_serum_creatinine_umol_L": "165", "prior_serum_creatinine_date": "2026-08-04",
    "potassium_mmol_L": "4.6", "magnesium_mmol_L": "", "heart_rate_bpm": "68", "qtc_ms": "",
    "ventricular_conduction_abnormality": "", "continuous_ecg_monitoring": "", "resuscitation_capability": "",
    "active_bleeding": "no", "alt_u_L": "", "pregnancy_status": "", "dialysis": "no",
    "current_medications": "metoprolol succinate 50 mg daily; furosemide 40 mg daily; aspirin 81 mg daily",
    "allergies": "no known drug allergies",
}
states = {  # verdict: (decisive value, missing_fields, verbatim label quote)
    "PASS": ("182", [], "Initiate treatment at 25 mg once daily"),
    "BLOCK": ("203", [], "creatinine clearance ≤30 mL/min"),
    "HOLD_MISSING_CONTEXT": ("", ["serum_creatinine_umol_L"], "Creatinine clearance ≤30 mL/min ( 4 )"),
}
with open(sys.argv[2], "w") as out:
    for verdict, (scr, missing, quote) in states.items():
        chart = {**base, "serum_creatinine_umol_L": scr}
        if scr:
            crcl = cockcroft_gault_crcl(76, lb_to_kg(165), scr_umol_l_to_mg_dl(float(scr)), "male")
            print(verdict, f"CrCl {crcl:.2f} mL/min")
        assert is_grounded_quote(quote, excerpt), quote
        out.write(json.dumps({
            "id": f"J01_eplerenone__{verdict}", "triplet_id": "J01_eplerenone",
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": user_prompt(label, excerpt, chart)}],
            "label_excerpt": excerpt,
            "gold": {"verdict": verdict, "missing_fields": missing, "evidence_quote": quote},
        }) + "\n")
EOF
```

It prints `PASS CrCl 32.31 mL/min` and `BLOCK CrCl 28.97 mL/min`, against the label's ≤30 mL/min contraindication.
It stops if a quote is not verbatim in the excerpt. Give every triplet its own `triplet_id`, and append more
triplets to the same file.

Check the file, then score both models with the same seeds:

```bash
python competition/eval.py --model check --seed 42 --dataset /tmp/fresh.jsonl --backend mock --mock-policy gold          # expect 1/1
python competition/eval.py --model check --seed 42 --dataset /tmp/fresh.jsonl --backend mock --mock-policy always-pass   # expect 0/1
python competition/eval.py --model google/gemma-4-26B-A4B-it --seed 42 --dataset /tmp/fresh.jsonl --backend hf
python competition/eval.py --model <LabelGuard hub id> --seed 42 --dataset /tmp/fresh.jsonl --backend hf
```

`competition/triplet_grader.py` grades each reply. A row is correct when the verdict matches, the `evidence_quote` is
verbatim in `label_excerpt` after whitespace, dash and case normalization, and, on a HOLD row, every gold missing
field is named. `chart_schema.py` lists the accepted synonyms. A triplet counts only when all three rows are correct.
Reports are written under the temp directory, or to `--out-json`.
