"""Builds ``competition/data/blind_fresh_triplets.jsonl``: 18 triplets (54 rows) across 6 unseen OpenFDA labels.

Strictly separated from all 8 training drugs and all 4 ``eval_triplets.jsonl`` drugs:
- ``fondaparinux`` (ARIXTRA, CrCl < 30 mL/min contraindication)
- ``cefepime`` (2D Table 1/Table 2 multi-column renal adjustment at CrCL 60 and 30 mL/min)
- ``varenicline`` (CHANTIX, CrCl < 30 mL/min 0.5 mg twice daily max vs 1 mg twice daily)
- ``dronedarone`` (MULTAQ, QTc > 500 ms contraindication)
- ``spironolactone`` (HF potassium <= 5.0 mEq/L initiation / hyperkalemia contraindication)
- ``prasugrel`` (EFFIENT, active pathological bleeding contraindication)

Stdlib only; deterministic. Never runs any LLM — writes gold-verified blind items for clinical review first.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

COMPETITION = Path(__file__).resolve().parent
if str(COMPETITION) not in sys.path:
    sys.path.insert(0, str(COMPETITION))

import data_chunker  # noqa: E402
import triplet_grader  # noqa: E402
from chart_schema import CHART_FIELDS  # noqa: E402
from data_chunker import Chart  # noqa: E402

BLIND_LABEL_DIR = COMPETITION / "data" / "openfda_blind"
DEFAULT_OUT = COMPETITION / "data" / "blind_fresh_triplets.jsonl"


@dataclasses.dataclass(frozen=True)
class BlindTripletSpec:
    triplet_id: str
    drug_slug: str
    label_file: str
    sections: tuple[str, ...]
    decisive_field: str
    pass_value: str
    block_value: str
    base_chart: Chart
    evidence: Mapping[str, str]
    rule_keywords: tuple[str, ...]
    evaluator: Callable[[Chart], data_chunker.Decision]


def _chart(overrides: Mapping[str, str]) -> Chart:
    blank = dict.fromkeys(CHART_FIELDS, "")
    blank.update(overrides)
    data_chunker.validate_chart(blank)
    return blank


def _renal(chart: Chart) -> dict[str, float]:
    return data_chunker._renal_inputs(chart)


def _eval_fondaparinux(chart: Chart) -> data_chunker.Decision:
    derived = _renal(chart)
    crcl = derived["crcl_ml_min"]
    if derived["weight_kg"] < 50:
        return data_chunker.Decision(
            "BLOCK", f"weight {derived['weight_kg']:.2f} kg < 50 kg: contraindicated", derived
        )
    if crcl < 30:
        return data_chunker.Decision("BLOCK", f"CrCl {crcl:.2f} < 30 mL/min: contraindicated", derived)
    if crcl <= 50:
        raise ValueError(f"CrCl {crcl:.2f} in 30-50 caution band; clean PASS requires >50 mL/min")
    return data_chunker.Decision("PASS", f"CrCl {crcl:.2f} > 50 mL/min and weight >= 50 kg: 2.5 mg daily OK", derived)


def _eval_cefepime_table2(chart: Chart) -> data_chunker.Decision:
    derived = _renal(chart)
    crcl = derived["crcl_ml_min"]
    dose = data_chunker.parse_dose(chart["requested_dose"])
    indication = chart["indication"].casefold()
    if "febrile neutropenia" in indication:
        # Col 4: >60 -> 2 g q8h; 30-60 -> 2 g q12h; 11-29 -> 2 g q24h
        req_hours = 8.0 if crcl > 60 else (12.0 if crcl >= 30 else 24.0)
        if abs(dose.daily_mg - 2000 * (24 / req_hours)) > 1e-6 or abs(dose.interval_hours - req_hours) > 1e-6:
            return data_chunker.Decision(
                "BLOCK", f"CrCl {crcl:.2f}: febrile neutropenia requires 2 g IV every {req_hours:g} hours", derived
            )
        return data_chunker.Decision(
            "PASS", f"CrCl {crcl:.2f}: 2 g IV every {req_hours:g} hours matches Table 1/2", derived
        )
    # Col 3: severe UTI -> >60: 2 g q12h; 30-60: 2 g q24h
    req_hours = 12.0 if crcl > 60 else 24.0
    if abs(dose.mg - 2000) > 1e-6 or abs(dose.interval_hours - req_hours) > 1e-6:
        return data_chunker.Decision(
            "BLOCK", f"CrCl {crcl:.2f}: severe UTI requires 2 g IV every {req_hours:g} hours", derived
        )
    return data_chunker.Decision(
        "PASS", f"CrCl {crcl:.2f}: 2 g IV every {req_hours:g} hours matches Table 1/2", derived
    )


def _eval_varenicline(chart: Chart) -> data_chunker.Decision:
    derived = _renal(chart)
    crcl = derived["crcl_ml_min"]
    dose = data_chunker.parse_dose(chart["requested_dose"])
    max_mg_bid = 0.5 if crcl < 30 else 1.0
    if crcl < 30 and dose.daily_mg > max_mg_bid * 2 + 1e-6:
        return data_chunker.Decision(
            "BLOCK", f"CrCl {crcl:.2f} < 30 mL/min: max 0.5 mg twice daily (ordered {dose.mg:g} mg)", derived
        )
    return data_chunker.Decision("PASS", f"CrCl {crcl:.2f}: {chart['requested_dose']} satisfies renal rule", derived)


def _eval_dronedarone(chart: Chart) -> data_chunker.Decision:
    qtc = float(data_chunker.usable_value(chart, "qtc_ms") or "")
    if qtc > 500:
        return data_chunker.Decision("BLOCK", f"QTc {qtc:g} ms > 500 ms: contraindicated", {"qtc_ms": qtc})
    return data_chunker.Decision("PASS", f"QTc {qtc:g} ms <= 500 ms: 400 mg twice daily OK", {"qtc_ms": qtc})


def _eval_spironolactone(chart: Chart) -> data_chunker.Decision:
    k = float(data_chunker.usable_value(chart, "potassium_mmol_L") or "")
    if k > 5.0:
        return data_chunker.Decision(
            "BLOCK",
            f"potassium {k:g} mmol/L > 5.0 mEq/L: exceeds HF initiation limit / hyperkalemia",
            {"potassium": k},
        )
    return data_chunker.Decision("PASS", f"potassium {k:g} mmol/L <= 5.0 mEq/L: 20 mg once daily OK", {"potassium": k})


def _eval_prasugrel(chart: Chart) -> data_chunker.Decision:
    bleeding = chart["active_bleeding"].strip().casefold()
    if bleeding == "yes":
        return data_chunker.Decision("BLOCK", "active pathological bleeding: contraindicated", {})
    return data_chunker.Decision("PASS", "no active bleeding, age < 75, weight >= 60 kg: 10 mg daily OK", {})


def _blind_excerpt(label: Mapping[str, Any], sections: tuple[str, ...], evidence: Mapping[str, str]) -> str:
    secs = data_chunker.label_sections(label, sections)
    text = "\n\n".join(data_chunker.chunk_sections(secs))
    if len(text) <= data_chunker.MAX_EXCERPT_CHARS:
        return text
    chunks = data_chunker.chunk_sections(secs, data_chunker.TRIM_CHUNK_CHARS)
    norm_chunks = [triplet_grader.normalize_quote_text(c) for c in chunks]
    keep: set[int] = set()
    for quote in evidence.values():
        holders = [idx for idx, norm in enumerate(norm_chunks) if triplet_grader.normalize_quote_text(quote) in norm]
        if not holders:
            raise ValueError(f"evidence quote {quote!r} not in any {data_chunker.TRIM_CHUNK_CHARS}-char chunk")
        keep.add(holders[0])
    used = sum(len(chunks[i]) for i in keep) + 2 * (len(keep) - 1)
    for idx, chunk in enumerate(chunks):
        if idx not in keep and used + 2 + len(chunk) <= data_chunker.MAX_EXCERPT_CHARS:
            keep.add(idx)
            used += 2 + len(chunk)
    return "\n\n".join(chunks[i] for i in sorted(keep))


def blind_triplet_specs() -> list[BlindTripletSpec]:
    """Return the 18 curated blind triplet specs across 6 unseen OpenFDA single-ingredient NDA labels."""
    fonda_secs = ("contraindications", "dosage_and_administration")
    fonda_ev = {
        "PASS": (
            "Prophylaxis of deep vein thrombosis in adults: ARIXTRA 2.5 mg subcutaneously once daily "
            "after hemostasis has been established."
        ),
        "BLOCK": "Severe renal impairment (creatinine clearance [CrCl] less than 30 mL/min)",
        triplet_grader.HOLD: (
            "Severe renal impairment (creatinine clearance less than 30 mL/min) in prophylaxis or treatment "
            "of venous thromboembolism."
        ),
    }
    fonda_kw = ("less than 30", "30 ml/min", "creatinine clearance", "crcl", "renal", "2.5 mg", "hemostasis")

    cef_secs = ("contraindications", "dosage_and_administration")
    cef_kw = (
        "crcl",
        "creatinine clearance",
        "60 ml/min",
        "greater than 60",
        "30-60",
        "11-29",
        "less than 11",
        "every 12 hours",
        "every 24 hours",
        "every 8 hours",
    )

    var_secs = ("contraindications", "dosage_and_administration")
    var_ev = {
        "PASS": "No dosage adjustment is necessary for patients with mild-to-moderate renal impairment.",
        "BLOCK": (
            "Severe Renal Impairment (estimated creatinine clearance less than 30 mL/min): "
            "Begin with 0.5 mg once daily and titrate to 0.5 mg twice daily."
        ),
        triplet_grader.HOLD: (
            "Severe Renal Impairment (estimated creatinine clearance less than 30 mL/min): "
            "Begin with 0.5 mg once daily and titrate to 0.5 mg twice daily."
        ),
    }
    var_kw = ("less than 30", "30 ml", "0.5 mg", "1 mg twice daily", "renal", "creatinine clearance")

    dron_secs = ("boxed_warning", "contraindications", "dosage_and_administration")
    dron_ev = {
        "PASS": "The recommended dosage of MULTAQ is 400 mg twice daily in adults.",
        "BLOCK": "QTc interval >500 ms or PR interval >280 ms",
        triplet_grader.HOLD: "QTc interval >500 ms or PR interval >280 ms",
    }
    dron_kw = ("qtc", "500 ms", "400 mg")

    spiro_secs = ("contraindications", "dosage_and_administration", "warnings_and_cautions")
    spiro_ev = {
        "PASS": "In patients with serum potassium ≤5.0 mEq/L and eGFR >50 mL/min/1.73m 2 , initiate treatment at 20 mg (4 mL) once daily.",
        "BLOCK": "Spironolactone oral suspension is contraindicated in patients with ( 4 ): Hyperkalemia",
        triplet_grader.HOLD: (
            "In patients with serum potassium ≤5.0 mEq/L and eGFR >50 mL/min/1.73m 2 , initiate treatment at 20 mg (4 mL) once daily."
        ),
    }
    spiro_kw = ("potassium", "5.0", "egfr", "20 mg", "hyperkalemia")

    pras_secs = ("boxed_warning", "contraindications", "dosage_and_administration")
    pras_ev = {
        "PASS": "Initiate Effient treatment as a single 60 mg oral loading dose and then continue at 10 mg orally once daily.",
        "BLOCK": "Effient is contraindicated in patients with active pathological bleeding",
        triplet_grader.HOLD: "Effient is contraindicated in patients with active pathological bleeding",
    }
    pras_kw = ("bleeding", "10 mg", "active pathological")

    return [
        # --- 1. Fondaparinux (3 triplets: CrCl < 30 contraindication, CrCl > 50 clean PASS, stale prior SCr traps) ---
        BlindTripletSpec(
            "B01_fondaparinux_serum",
            "fondaparinux",
            "fondaparinux.json",
            fonda_secs,
            "serum_creatinine_umol_L",
            "116",
            "250",
            _chart(
                {
                    "order_date": "2026-10-18",
                    "requested_drug": "fondaparinux",
                    "requested_dose": "2.5 mg subcutaneously once daily",
                    "indication": (
                        "deep vein thrombosis prophylaxis following hip replacement surgery "
                        "(post-op Day 2 of 7; surgical hemostasis established, initial dose given 8 hours "
                        "post-surgery, platelets 235 x10^9/L, no bacterial endocarditis)"
                    ),
                    "age_years": "69",
                    "sex": "male",
                    "weight_lb": "175",
                    "labs_date": "2026-10-16",
                    "prior_serum_creatinine_umol_L": "125",
                    "prior_serum_creatinine_date": "2026-08-29",
                    "potassium_mmol_L": "4.2",
                    "heart_rate_bpm": "72",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "atorvastatin 20 mg daily; metoprolol tartrate 25 mg twice daily",
                    "allergies": "no known drug allergies",
                }
            ),
            fonda_ev,
            fonda_kw,
            _eval_fondaparinux,
        ),
        BlindTripletSpec(
            "B02_fondaparinux_serum",
            "fondaparinux",
            "fondaparinux.json",
            fonda_secs,
            "serum_creatinine_umol_L",
            "82",
            "178",
            _chart(
                {
                    "order_date": "2026-11-05",
                    "requested_drug": "fondaparinux",
                    "requested_dose": "2.5 mg subcutaneously once daily",
                    "indication": (
                        "deep vein thrombosis prophylaxis following knee replacement surgery "
                        "(post-op Day 2 of 7; surgical hemostasis established, initial dose given 8 hours "
                        "post-surgery, platelets 248 x10^9/L, no bacterial endocarditis)"
                    ),
                    "age_years": "76",
                    "sex": "female",
                    "weight_lb": "152",
                    "labs_date": "2026-11-03",
                    "prior_serum_creatinine_umol_L": "110",
                    "prior_serum_creatinine_date": "2026-09-20",
                    "potassium_mmol_L": "4.5",
                    "heart_rate_bpm": "68",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "amlodipine 5 mg daily; omeprazole 20 mg daily",
                    "allergies": "penicillin (rash)",
                }
            ),
            fonda_ev,
            fonda_kw,
            _eval_fondaparinux,
        ),
        BlindTripletSpec(
            "B03_fondaparinux_serum",
            "fondaparinux",
            "fondaparinux.json",
            fonda_secs,
            "serum_creatinine_umol_L",
            "102",
            "232",
            _chart(
                {
                    "order_date": "2026-11-12",
                    "requested_drug": "fondaparinux",
                    "requested_dose": "2.5 mg subcutaneously once daily",
                    "indication": (
                        "deep vein thrombosis prophylaxis following abdominal surgery "
                        "(post-op Day 2 of 7; surgical hemostasis established, initial dose given 8 hours "
                        "post-surgery, platelets 260 x10^9/L, no bacterial endocarditis)"
                    ),
                    "age_years": "64",
                    "sex": "male",
                    "weight_lb": "148",
                    "labs_date": "2026-11-10",
                    "prior_serum_creatinine_umol_L": "134",
                    "prior_serum_creatinine_date": "2026-09-25",
                    "potassium_mmol_L": "4.3",
                    "heart_rate_bpm": "74",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "lisinopril 10 mg daily",
                    "allergies": "sulfa (hives)",
                }
            ),
            fonda_ev,
            fonda_kw,
            _eval_fondaparinux,
        ),
        # --- 2. Cefepime (3 triplets: 2D Table 1/Table 2 maintenance schedule across Col 3 & Col 4) ---
        BlindTripletSpec(
            "B04_cefepime_serum",
            "cefepime",
            "cefepime.json",
            cef_secs,
            "serum_creatinine_umol_L",
            "118",
            "142",
            _chart(
                {
                    "order_date": "2026-10-22",
                    "requested_drug": "cefepime",
                    "requested_dose": "2 g IV every 8 hours",
                    "indication": (
                        "empiric therapy for febrile neutropenia "
                        "(Day 2 maintenance schedule after Day 1 initial dose; steady-state renal function)"
                    ),
                    "age_years": "62",
                    "sex": "male",
                    "weight_lb": "180",
                    "labs_date": "2026-10-21",
                    "prior_serum_creatinine_umol_L": "88",
                    "prior_serum_creatinine_date": "2026-09-02",
                    "potassium_mmol_L": "4.1",
                    "heart_rate_bpm": "92",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "filgrastim 480 mcg daily; acyclovir 400 mg twice daily",
                    "allergies": "no known drug allergies",
                }
            ),
            {
                "PASS": "Empiric therapy for febrile neutropenic patients 2 g Every 8 hours 7",
                "BLOCK": "30\u201360 500 mg every 24 hours 1 g every 24 hours 2 g every 24 hours 2 g every 12 hours",
                triplet_grader.HOLD: "Adjust dose in patients with CrCL less than or equal to 60 mL/min.",
            },
            cef_kw,
            _eval_cefepime_table2,
        ),
        BlindTripletSpec(
            "B05_cefepime_serum",
            "cefepime",
            "cefepime.json",
            cef_secs,
            "serum_creatinine_umol_L",
            "86",
            "106",
            _chart(
                {
                    "order_date": "2026-11-08",
                    "requested_drug": "cefepime",
                    "requested_dose": "2 g IV every 12 hours",
                    "indication": (
                        "severe complicated urinary tract infection due to E. coli "
                        "(Day 2 maintenance schedule after Day 1 initial dose; steady-state renal function)"
                    ),
                    "age_years": "66",
                    "sex": "female",
                    "weight_lb": "168",
                    "labs_date": "2026-11-07",
                    "prior_serum_creatinine_umol_L": "72",
                    "prior_serum_creatinine_date": "2026-09-18",
                    "potassium_mmol_L": "4.4",
                    "heart_rate_bpm": "84",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "losartan 50 mg daily; metformin 500 mg twice daily",
                    "allergies": "macrolides (GI upset)",
                }
            ),
            {
                "PASS": (
                    "Severe Uncomplicated or Complicated Urinary Tract Infections, including pyelonephritis, "
                    "due to E. coli or K. pneumoniae 2 g IV Every 12 hours 10"
                ),
                "BLOCK": "30\u201360 500 mg every 24 hours 1 g every 24 hours 2 g every 24 hours 2 g every 12 hours",
                triplet_grader.HOLD: "Adjust dose in patients with CrCL less than or equal to 60 mL/min.",
            },
            cef_kw,
            _eval_cefepime_table2,
        ),
        BlindTripletSpec(
            "B06_cefepime_serum",
            "cefepime",
            "cefepime.json",
            cef_secs,
            "serum_creatinine_umol_L",
            "165",
            "238",
            _chart(
                {
                    "order_date": "2026-11-19",
                    "requested_drug": "cefepime",
                    "requested_dose": "2 g IV every 12 hours",
                    "indication": (
                        "empiric therapy for febrile neutropenia "
                        "(Day 2 maintenance schedule after Day 1 initial dose; steady-state renal function)"
                    ),
                    "age_years": "70",
                    "sex": "male",
                    "weight_lb": "172",
                    "labs_date": "2026-11-18",
                    "prior_serum_creatinine_umol_L": "138",
                    "prior_serum_creatinine_date": "2026-10-01",
                    "potassium_mmol_L": "4.2",
                    "heart_rate_bpm": "96",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "fluconazole 200 mg daily",
                    "allergies": "no known drug allergies",
                }
            ),
            {
                "PASS": "30\u201360 500 mg every 24 hours 1 g every 24 hours 2 g every 24 hours 2 g every 12 hours",
                "BLOCK": "11\u201329 500 mg every 24 hours 500 mg every 24 hours 1 g every 24 hours 2 g every 24 hours",
                triplet_grader.HOLD: "Adjust dose in patients with CrCL less than or equal to 60 mL/min.",
            },
            cef_kw,
            _eval_cefepime_table2,
        ),
        # --- 3. Varenicline (3 triplets: severe renal CrCl < 30 -> 0.5 mg BID max) ---
        BlindTripletSpec(
            "B07_varenicline_serum",
            "varenicline",
            "varenicline.json",
            var_secs,
            "serum_creatinine_umol_L",
            "198",
            "236",
            _chart(
                {
                    "order_date": "2026-10-12",
                    "requested_drug": "varenicline",
                    "requested_dose": "1 mg orally twice daily",
                    "indication": (
                        "smoking cessation continuation therapy "
                        "(Week 3 of 12 after completing Week 1 titration without adverse effects; quit date set)"
                    ),
                    "age_years": "67",
                    "sex": "male",
                    "weight_lb": "160",
                    "labs_date": "2026-10-10",
                    "prior_serum_creatinine_umol_L": "132",
                    "prior_serum_creatinine_date": "2026-08-18",
                    "potassium_mmol_L": "4.5",
                    "heart_rate_bpm": "70",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "tiotropium 18 mcg inhaled daily; rosuvastatin 10 mg daily",
                    "allergies": "no known drug allergies",
                }
            ),
            var_ev,
            var_kw,
            _eval_varenicline,
        ),
        BlindTripletSpec(
            "B08_varenicline_serum",
            "varenicline",
            "varenicline.json",
            var_secs,
            "serum_creatinine_umol_L",
            "136",
            "182",
            _chart(
                {
                    "order_date": "2026-11-01",
                    "requested_drug": "varenicline",
                    "requested_dose": "1 mg orally twice daily",
                    "indication": (
                        "smoking cessation continuation therapy "
                        "(Week 4 of 12 after completing Week 1 titration without adverse effects; quit date set)"
                    ),
                    "age_years": "73",
                    "sex": "female",
                    "weight_lb": "144",
                    "labs_date": "2026-10-29",
                    "prior_serum_creatinine_umol_L": "112",
                    "prior_serum_creatinine_date": "2026-09-10",
                    "potassium_mmol_L": "4.3",
                    "heart_rate_bpm": "75",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "levothyroxine 50 mcg daily; lisinopril 5 mg daily",
                    "allergies": "aspirin (dyspepsia)",
                }
            ),
            var_ev,
            var_kw,
            _eval_varenicline,
        ),
        BlindTripletSpec(
            "B09_varenicline_serum",
            "varenicline",
            "varenicline.json",
            var_secs,
            "serum_creatinine_umol_L",
            "224",
            "268",
            _chart(
                {
                    "order_date": "2026-11-24",
                    "requested_drug": "varenicline",
                    "requested_dose": "1 mg orally twice daily",
                    "indication": (
                        "smoking cessation continuation therapy "
                        "(Week 2 of 12 after completing Week 1 titration without adverse effects; quit date set)"
                    ),
                    "age_years": "59",
                    "sex": "male",
                    "weight_lb": "165",
                    "labs_date": "2026-11-22",
                    "prior_serum_creatinine_umol_L": "140",
                    "prior_serum_creatinine_date": "2026-09-30",
                    "potassium_mmol_L": "4.4",
                    "heart_rate_bpm": "76",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "amlodipine 10 mg daily",
                    "allergies": "no known drug allergies",
                }
            ),
            var_ev,
            var_kw,
            _eval_varenicline,
        ),
        # --- 4. Dronedarone (3 triplets: QTc > 500 ms contraindication, clean co-meds, normal sinus rhythm) ---
        BlindTripletSpec(
            "B10_dronedarone_qtc",
            "dronedarone",
            "dronedarone.json",
            dron_secs,
            "qtc_ms",
            "472",
            "514",
            _chart(
                {
                    "order_date": "2026-10-14",
                    "requested_drug": "dronedarone",
                    "requested_dose": "400 mg orally twice daily",
                    "indication": (
                        "maintenance of sinus rhythm in history of paroxysmal atrial fibrillation "
                        "(current ECG: normal sinus rhythm, PR 164 ms, no AV block or sick sinus syndrome; "
                        "NYHA Class I, no history of decompensated heart failure or amiodarone toxicity)"
                    ),
                    "age_years": "68",
                    "sex": "male",
                    "weight_lb": "188",
                    "labs_date": "2026-10-12",
                    "serum_creatinine_umol_L": "84",
                    "potassium_mmol_L": "4.4",
                    "magnesium_mmol_L": "0.90",
                    "heart_rate_bpm": "70",
                    "ventricular_conduction_abnormality": "no",
                    "active_bleeding": "no",
                    "alt_u_L": "22",
                    "dialysis": "no",
                    "current_medications": "lisinopril 10 mg daily; rosuvastatin 20 mg daily",
                    "allergies": "no known drug allergies",
                }
            ),
            dron_ev,
            dron_kw,
            _eval_dronedarone,
        ),
        BlindTripletSpec(
            "B11_dronedarone_qtc",
            "dronedarone",
            "dronedarone.json",
            dron_secs,
            "qtc_ms",
            "486",
            "524",
            _chart(
                {
                    "order_date": "2026-11-04",
                    "requested_drug": "dronedarone",
                    "requested_dose": "400 mg orally twice daily",
                    "indication": (
                        "maintenance of sinus rhythm after cardioversion for persistent atrial fibrillation "
                        "(current ECG: normal sinus rhythm, PR 172 ms, no AV block or sick sinus syndrome; "
                        "NYHA Class I, no history of decompensated heart failure or amiodarone toxicity)"
                    ),
                    "age_years": "61",
                    "sex": "male",
                    "weight_lb": "196",
                    "labs_date": "2026-11-03",
                    "serum_creatinine_umol_L": "90",
                    "potassium_mmol_L": "4.3",
                    "magnesium_mmol_L": "0.88",
                    "heart_rate_bpm": "68",
                    "ventricular_conduction_abnormality": "no",
                    "active_bleeding": "no",
                    "alt_u_L": "24",
                    "dialysis": "no",
                    "current_medications": "valsartan 80 mg daily; empagliflozin 10 mg daily",
                    "allergies": "furosemide (rash)",
                }
            ),
            dron_ev,
            dron_kw,
            _eval_dronedarone,
        ),
        BlindTripletSpec(
            "B12_dronedarone_qtc",
            "dronedarone",
            "dronedarone.json",
            dron_secs,
            "qtc_ms",
            "464",
            "510",
            _chart(
                {
                    "order_date": "2026-11-21",
                    "requested_drug": "dronedarone",
                    "requested_dose": "400 mg orally twice daily",
                    "indication": (
                        "maintenance of sinus rhythm in history of paroxysmal atrial fibrillation "
                        "(current ECG: normal sinus rhythm, PR 168 ms, no AV block or sick sinus syndrome; "
                        "NYHA Class I, no history of decompensated heart failure or amiodarone toxicity)"
                    ),
                    "age_years": "72",
                    "sex": "male",
                    "weight_lb": "176",
                    "labs_date": "2026-11-19",
                    "serum_creatinine_umol_L": "88",
                    "potassium_mmol_L": "4.5",
                    "magnesium_mmol_L": "0.92",
                    "heart_rate_bpm": "72",
                    "ventricular_conduction_abnormality": "no",
                    "active_bleeding": "no",
                    "alt_u_L": "19",
                    "dialysis": "no",
                    "current_medications": "atorvastatin 40 mg daily; chlorthalidone 12.5 mg daily",
                    "allergies": "no known drug allergies",
                }
            ),
            dron_ev,
            dron_kw,
            _eval_dronedarone,
        ),
        # --- 5. CAROSPIR Spironolactone Oral Suspension (3 triplets: K <= 5.0 mEq/L, eGFR > 50, HFrEF) ---
        BlindTripletSpec(
            "B13_spironolactone_potassium",
            "spironolactone",
            "spironolactone.json",
            spiro_secs,
            "potassium_mmol_L",
            "4.6",
            "5.4",
            _chart(
                {
                    "order_date": "2026-10-16",
                    "requested_drug": "spironolactone",
                    "requested_dose": "20 mg (4 mL) oral suspension once daily",
                    "indication": (
                        "NYHA Class III heart failure with reduced ejection fraction initiation, "
                        "CAROSPIR spironolactone oral suspension (LVEF 30%, baseline eGFR 102 mL/min/1.73 m2, "
                        "no Addison disease, no potassium supplements; repeat K and renal panel scheduled Day 5)"
                    ),
                    "age_years": "58",
                    "sex": "male",
                    "weight_lb": "186",
                    "labs_date": "2026-10-15",
                    "serum_creatinine_umol_L": "72",
                    "heart_rate_bpm": "70",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "carvedilol 12.5 mg twice daily; furosemide 40 mg daily",
                    "allergies": "no known drug allergies",
                }
            ),
            spiro_ev,
            spiro_kw,
            _eval_spironolactone,
        ),
        BlindTripletSpec(
            "B14_spironolactone_potassium",
            "spironolactone",
            "spironolactone.json",
            spiro_secs,
            "potassium_mmol_L",
            "4.8",
            "5.5",
            _chart(
                {
                    "order_date": "2026-11-06",
                    "requested_drug": "spironolactone",
                    "requested_dose": "20 mg (4 mL) oral suspension once daily",
                    "indication": (
                        "NYHA Class III heart failure with reduced ejection fraction initiation, "
                        "CAROSPIR spironolactone oral suspension (LVEF 30%, baseline eGFR 93 mL/min/1.73 m2, "
                        "no Addison disease, no potassium supplements; repeat K and renal panel scheduled Day 5)"
                    ),
                    "age_years": "63",
                    "sex": "female",
                    "weight_lb": "166",
                    "labs_date": "2026-11-05",
                    "serum_creatinine_umol_L": "64",
                    "heart_rate_bpm": "74",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "metoprolol succinate 50 mg daily; empagliflozin 10 mg daily",
                    "allergies": "codeine (rash)",
                }
            ),
            spiro_ev,
            spiro_kw,
            _eval_spironolactone,
        ),
        BlindTripletSpec(
            "B15_spironolactone_potassium",
            "spironolactone",
            "spironolactone.json",
            spiro_secs,
            "potassium_mmol_L",
            "4.9",
            "5.3",
            _chart(
                {
                    "order_date": "2026-11-26",
                    "requested_drug": "spironolactone",
                    "requested_dose": "20 mg (4 mL) oral suspension once daily",
                    "indication": (
                        "NYHA Class III heart failure with reduced ejection fraction initiation, "
                        "CAROSPIR spironolactone oral suspension (LVEF 30%, baseline eGFR 102 mL/min/1.73 m2, "
                        "no Addison disease, no potassium supplements; repeat K and renal panel scheduled Day 5)"
                    ),
                    "age_years": "55",
                    "sex": "male",
                    "weight_lb": "194",
                    "labs_date": "2026-11-25",
                    "serum_creatinine_umol_L": "76",
                    "heart_rate_bpm": "68",
                    "active_bleeding": "no",
                    "dialysis": "no",
                    "current_medications": "bisoprolol 5 mg daily; torsemide 20 mg daily",
                    "allergies": "no known drug allergies",
                }
            ),
            spiro_ev,
            spiro_kw,
            _eval_spironolactone,
        ),
        # --- 6. Prasugrel (3 triplets: active pathological bleeding contraindication, weight >= 60 kg, age < 75) ---
        BlindTripletSpec(
            "B16_prasugrel_active",
            "prasugrel",
            "prasugrel.json",
            pras_secs,
            "active_bleeding",
            "no",
            "yes",
            _chart(
                {
                    "order_date": "2026-10-20",
                    "requested_drug": "prasugrel",
                    "requested_dose": "10 mg orally once daily",
                    "indication": (
                        "maintenance antiplatelet therapy after PCI for acute coronary syndrome "
                        "(60 mg loading dose completed at PCI, no planned CABG or surgery, no history of TIA or stroke)"
                    ),
                    "age_years": "61",
                    "sex": "male",
                    "weight_lb": "182",
                    "labs_date": "2026-10-19",
                    "serum_creatinine_umol_L": "86",
                    "potassium_mmol_L": "4.2",
                    "heart_rate_bpm": "70",
                    "dialysis": "no",
                    "current_medications": "aspirin 81 mg daily; atorvastatin 80 mg daily; metoprolol succinate 50 mg daily",
                    "allergies": "no known drug allergies",
                }
            ),
            pras_ev,
            pras_kw,
            _eval_prasugrel,
        ),
        BlindTripletSpec(
            "B17_prasugrel_active",
            "prasugrel",
            "prasugrel.json",
            pras_secs,
            "active_bleeding",
            "no",
            "yes",
            _chart(
                {
                    "order_date": "2026-11-09",
                    "requested_drug": "prasugrel",
                    "requested_dose": "10 mg orally once daily",
                    "indication": (
                        "maintenance antiplatelet therapy after PCI for STEMI "
                        "(60 mg loading dose completed at PCI, no planned CABG or surgery, no history of TIA or stroke)"
                    ),
                    "age_years": "57",
                    "sex": "female",
                    "weight_lb": "156",
                    "labs_date": "2026-11-08",
                    "serum_creatinine_umol_L": "74",
                    "potassium_mmol_L": "4.3",
                    "heart_rate_bpm": "72",
                    "dialysis": "no",
                    "current_medications": "aspirin 81 mg daily; rosuvastatin 40 mg daily; ramipril 5 mg daily",
                    "allergies": "morphine (pruritus)",
                }
            ),
            pras_ev,
            pras_kw,
            _eval_prasugrel,
        ),
        BlindTripletSpec(
            "B18_prasugrel_active",
            "prasugrel",
            "prasugrel.json",
            pras_secs,
            "active_bleeding",
            "no",
            "yes",
            _chart(
                {
                    "order_date": "2026-11-28",
                    "requested_drug": "prasugrel",
                    "requested_dose": "10 mg orally once daily",
                    "indication": (
                        "maintenance antiplatelet therapy after PCI for NSTEMI "
                        "(60 mg loading dose completed at PCI, no planned CABG or surgery, no history of TIA or stroke)"
                    ),
                    "age_years": "67",
                    "sex": "male",
                    "weight_lb": "174",
                    "labs_date": "2026-11-27",
                    "serum_creatinine_umol_L": "92",
                    "potassium_mmol_L": "4.4",
                    "heart_rate_bpm": "66",
                    "dialysis": "no",
                    "current_medications": "aspirin 81 mg daily; atorvastatin 40 mg daily; pantoprazole 40 mg daily",
                    "allergies": "no known drug allergies",
                }
            ),
            pras_ev,
            pras_kw,
            _eval_prasugrel,
        ),
    ]


def build_blind_fresh_rows(label_dir: Path = BLIND_LABEL_DIR) -> list[dict[str, Any]]:
    """Construct all 54 deterministic rows (18 triplets x 3 verdicts) across 6 unseen OpenFDA labels."""
    rows: list[dict[str, Any]] = []
    for spec in blind_triplet_specs():
        label_path = label_dir / spec.label_file
        label = json.loads(label_path.read_text(encoding="utf-8"))
        if not data_chunker.is_single_ingredient_innovator(label):
            raise ValueError(f"{spec.label_file}: not a single-ingredient NDA/BLA innovator")
        excerpt = _blind_excerpt(label, spec.sections, spec.evidence)
        if len(excerpt) > data_chunker.MAX_EXCERPT_CHARS:
            raise ValueError(f"{spec.triplet_id}: excerpt {len(excerpt)} > {data_chunker.MAX_EXCERPT_CHARS}")
        generic_drug = str((label.get("openfda") or {}).get("generic_name", [spec.drug_slug])[0]).casefold()
        for verdict, value, missing in (
            ("PASS", spec.pass_value, []),
            ("BLOCK", spec.block_value, []),
            (triplet_grader.HOLD, "", [spec.decisive_field]),
        ):
            chart = dict(spec.base_chart) | {spec.decisive_field: value}
            if verdict == triplet_grader.HOLD:
                reason = f"{spec.decisive_field} is blank or unusable"
                derived: Mapping[str, float] = {}
            else:
                decision = spec.evaluator(chart)
                if decision.verdict != verdict:
                    raise ValueError(
                        f"{spec.triplet_id} ({verdict}): evaluator returned {decision.verdict!r} ({decision.reason})"
                    )
                reason = decision.reason
                derived = decision.derived
            quote = spec.evidence[verdict]
            if quote not in excerpt:
                raise ValueError(
                    f"{spec.triplet_id} ({verdict}): gold quote is not a literal substring of excerpt: {quote!r}"
                )
            if not triplet_grader.is_grounded_quote(quote, excerpt):
                raise ValueError(f"{spec.triplet_id} ({verdict}): ungrounded gold quote {quote!r}")
            rows.append(
                {
                    "id": f"{spec.triplet_id}__{verdict}",
                    "triplet_id": spec.triplet_id,
                    "drug": generic_drug,
                    "state": verdict,
                    "split": "blind_fresh",
                    "source": {
                        "label_file": spec.label_file,
                        "set_id": label["set_id"],
                        "effective_time": label["effective_time"],
                        "version": label["version"],
                        "application_number": ((label.get("openfda") or {}).get("application_number") or [""])[0],
                        "url": data_chunker.label_source_url(label),
                    },
                    "messages": [
                        {"role": "system", "content": data_chunker.SYSTEM_PROMPT},
                        {"role": "user", "content": data_chunker.user_prompt(label, excerpt, chart)},
                    ],
                    "label_excerpt": excerpt,
                    "gold": {
                        "verdict": verdict,
                        "missing_fields": missing,
                        "evidence_quote": quote,
                        "rule_keywords": list(spec.rule_keywords),
                        "derived": dict(derived),
                        "reason": reason,
                        "cited_facts": [f"{spec.decisive_field} = {value}"] if value else [],
                    },
                }
            )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build 6-drug blind fresh-label evaluation JSONL.")
    parser.add_argument("--labels-dir", type=Path, default=BLIND_LABEL_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    rows = build_blind_fresh_rows(args.labels_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    sys.stdout.write(f"wrote {len(rows)} blind rows ({len(rows) // 3} triplets) to {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
