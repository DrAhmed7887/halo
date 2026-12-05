"""Deterministic train and held-out eval triplet sets for the medication gate, and a general retention set.

Every triplet comes from ``data_chunker.build_triplet``: one decisive chart field near a label cutoff, minimal-edit
PASS / BLOCK / HOLD rows, a stale prior creatinine and irrelevant blanks. Every row is graded with its gold reply.
Train and eval use disjoint drugs and share no prompt. Stdlib only.
CLI: ``python competition/build_dataset.py [--check] [--out-dir DIR]``.
"""

import argparse
import datetime as dt
import json
import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import data_chunker
import triplet_grader
from chart_schema import CHART_FIELDS

DATA_DIR = data_chunker.COMPETITION_DIR / "data"
TRAIN_FILE = "train_triplets.jsonl"
EVAL_FILE = "eval_triplets.jsonl"
RETENTION_FILE = "eval_retention.jsonl"
TRIPLETS_PER_DRUG = {"train": 16, "eval": 12}
# A derived value (CrCl, or apixaban's serum creatinine in mg/dL) on each side of a cutoff, within this fraction of it.
NEAR_CUTOFF = 0.10
# The prior serum creatinine is dated this many days before order_date: always stale, never usable.
STALE_PRIOR_DAYS = (31, 120)
SCR_SCAN_UMOL_L = range(30, 701)
MAX_ATTEMPTS = 400
# The App leaves a file over 10 MB out of its copy of the repository.
APP_FILE_LIMIT_BYTES = 10_000_000
# Near-duplicate check: the fraction of an eval prompt's word 8-grams found in any train prompt.
SHINGLE_WORDS = 8
MAX_SHINGLE_CONTAINMENT = 0.5
SCR = "serum_creatinine_umol_L"

BENIGN_MEDICATIONS = (
    "atorvastatin 20 mg daily",
    "metoprolol succinate 50 mg daily",
    "lisinopril 10 mg daily",
    "levothyroxine 75 mcg daily",
    "pantoprazole 40 mg daily",
    "metformin 500 mg twice daily",
    "amlodipine 5 mg daily",
    "sertraline 50 mg daily",
    "furosemide 20 mg daily",
    "tamsulosin 0.4 mg daily",
    "acetaminophen 650 mg as needed",
    "vitamin D3 1000 units daily",
)
ALLERGIES = ("no known drug allergies", "penicillin (rash)", "sulfa drugs (hives)", "latex", "codeine (nausea)")
# Recorded on every chart unless blanked as an irrelevant blank; a rule that reads one lists it as required.
_NEUTRAL_POOLS: Mapping[str, tuple[str, ...]] = {
    "magnesium_mmol_L": ("0.78", "0.85", "0.92", "0.98"),
    "heart_rate_bpm": ("64", "71", "78", "86"),
    "potassium_mmol_L": ("4.1", "4.3", "4.6"),
    "alt_u_L": ("18", "24", "31", "40"),
    "active_bleeding": ("no",),
    "dialysis": ("no",),
}


@dataclass(frozen=True)
class DrugProfile:
    """How one rule's charts vary. ``decisive`` cycles over the triplets; a field in ``alternates`` takes one of its
    PASS values on the base chart and one of its BLOCK values on the BLOCK row, while serum creatinine is chosen by a
    scan so that the CrCl (or ``metric``) of both rows lies within :data:`NEAR_CUTOFF` of one of ``cutoffs``."""

    rule_id: str
    doses: tuple[str, ...]
    indications: tuple[str, ...]
    ages: tuple[int, int]
    weights_lb: tuple[int, int]
    cutoffs: tuple[float, ...]
    decisive: tuple[str, ...]
    metric: str = "crcl_ml_min"
    alternates: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]] = field(default_factory=dict)
    context: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    interacting: tuple[str, ...] = ()


_ECG_SETTING = {"continuous_ecg_monitoring": (("yes",), ("no",)), "resuscitation_capability": (("yes",), ("no",))}
_BLEEDING = {"active_bleeding": (("no",), ("yes",))}
_AF_STROKE = (
    "reduction of risk of stroke in nonvalvular atrial fibrillation",
    "stroke prevention in paroxysmal nonvalvular atrial fibrillation",
    "reduction of risk of systemic embolism in permanent nonvalvular atrial fibrillation",
)

PROFILES: Mapping[str, DrugProfile] = {
    profile.rule_id: profile
    for profile in (
        DrugProfile(
            rule_id="dofetilide_crcl_qtc_initiation",
            doses=("500 mcg orally twice daily", "250 mcg orally twice daily", "125 mcg orally twice daily"),
            indications=(
                "maintenance of normal sinus rhythm in persistent atrial fibrillation",
                "conversion of atrial fibrillation to normal sinus rhythm",
                "maintenance of normal sinus rhythm after cardioversion of atrial flutter",
            ),
            ages=(52, 86),
            weights_lb=(120, 240),
            cutoffs=(60, 40, 20),
            decisive=(
                SCR,
                "potassium_mmol_L",
                SCR,
                "qtc_ms",
                SCR,
                "continuous_ecg_monitoring",
                SCR,
                "resuscitation_capability",
            ),  # fmt: skip
            alternates={
                "potassium_mmol_L": (("3.6", "3.8", "4.1", "4.4", "4.8"), ("2.9", "3.1", "3.3", "3.4")),
                "qtc_ms": (("392", "408", "419", "427", "436", "440"), ("442", "448", "455", "468", "479")),
                **_ECG_SETTING,
            },
            context={"heart_rate_bpm": ("62", "68", "74", "81", "92"), "ventricular_conduction_abnormality": ("no",)},
        ),
        DrugProfile(
            rule_id="apixaban_nvaf_two_of_three",
            doses=("5 mg orally twice daily", "2.5 mg orally twice daily"),
            indications=_AF_STROKE,
            ages=(66, 92),
            weights_lb=(112, 190),
            cutoffs=(1.5,),
            metric="serum_creatinine_mg_dl",
            decisive=(SCR, SCR, "active_bleeding", SCR),
            alternates=_BLEEDING,
            interacting=("ketoconazole 200 mg daily", "itraconazole 200 mg daily"),
        ),
        DrugProfile(
            rule_id="dabigatran_nvaf_crcl_pgp",
            doses=("150 mg orally twice daily", "75 mg orally twice daily"),
            indications=(
                "reduction of risk of stroke in non-valvular atrial fibrillation",
                "stroke prevention in persistent non-valvular atrial fibrillation",
            ),
            ages=(60, 90),
            weights_lb=(115, 230),
            cutoffs=(30, 50),
            decisive=(SCR, SCR, "active_bleeding", SCR),
            alternates=_BLEEDING,
            interacting=("dronedarone 400 mg twice daily", "ketoconazole 200 mg daily"),
        ),
        DrugProfile(
            rule_id="rivaroxaban_nvaf_crcl_50",
            doses=("20 mg orally once daily with the evening meal", "15 mg orally once daily with the evening meal"),
            indications=_AF_STROKE,
            ages=(58, 90),
            weights_lb=(110, 230),
            cutoffs=(50,),
            decisive=(SCR, SCR, "active_bleeding", SCR),
            alternates=_BLEEDING,
        ),
        DrugProfile(
            rule_id="sotalol_afib_initiation",
            doses=("80 mg orally every 12 hours", "80 mg orally every 24 hours"),
            indications=(
                "maintenance of normal sinus rhythm in symptomatic atrial fibrillation",
                "delay of recurrence of symptomatic atrial flutter",
                "maintenance of sinus rhythm in paroxysmal atrial fibrillation",
            ),
            ages=(50, 85),
            weights_lb=(125, 240),
            cutoffs=(60, 30),
            decisive=(
                SCR,
                "potassium_mmol_L",
                SCR,
                "qtc_ms",
                SCR,
                "continuous_ecg_monitoring",
                SCR,
                "resuscitation_capability",
            ),  # fmt: skip
            alternates={
                "potassium_mmol_L": (("4.0", "4.2", "4.4", "4.7"), ("3.5", "3.7", "3.8", "3.9")),
                "qtc_ms": (("401", "414", "428", "437", "446", "450"), ("452", "458", "463", "471", "484")),
                **_ECG_SETTING,
            },
            context={"heart_rate_bpm": ("61", "66", "73", "80", "88")},
        ),
        DrugProfile(
            rule_id="enoxaparin_abdominal_prophylaxis",
            doses=("40 mg subcutaneously once daily", "30 mg subcutaneously once daily"),
            indications=(
                "prophylaxis of deep vein thrombosis in abdominal surgery",
                "thromboprophylaxis after elective open abdominal surgery",
                "deep vein thrombosis prophylaxis following abdominal surgery for colon cancer",
            ),
            ages=(55, 92),
            weights_lb=(100, 220),
            cutoffs=(30,),
            decisive=(SCR,),
        ),
        DrugProfile(
            rule_id="gabapentin_phn_crcl_table",
            doses=(
                "300 mg orally three times daily",
                "600 mg orally three times daily",
                "200 mg orally twice daily",
                "400 mg orally twice daily",
                "300 mg orally once daily",
                "200 mg orally once daily",
            ),
            indications=(
                "postherpetic neuralgia",
                "postherpetic neuralgia of the left thoracic dermatome",
                "postherpetic neuralgia after ophthalmic herpes zoster",
            ),
            ages=(55, 90),
            weights_lb=(105, 230),
            cutoffs=(60, 30),
            decisive=(SCR,),
        ),
        DrugProfile(
            rule_id="oseltamivir_treatment_crcl",
            doses=(
                "75 mg orally twice daily for 5 days",
                "30 mg orally twice daily for 5 days",
                "30 mg orally once daily for 5 days",
            ),
            indications=(
                "treatment of influenza",
                "treatment of influenza A, symptom onset 30 hours ago",
                "treatment of influenza B in an adult with fever",
            ),
            ages=(25, 90),
            weights_lb=(105, 240),
            cutoffs=(60, 30),
            decisive=(SCR,),
        ),
        DrugProfile(
            rule_id="edoxaban_nvaf_crcl_window",
            doses=("60 mg orally once daily", "30 mg orally once daily"),
            indications=_AF_STROKE,
            ages=(40, 88),
            weights_lb=(115, 250),
            cutoffs=(95, 50),
            decisive=(SCR, SCR, "active_bleeding"),
            alternates=_BLEEDING,
        ),
        DrugProfile(
            rule_id="eplerenone_hf_post_mi_initiation",
            doses=("25 mg orally once daily",),
            indications=(
                "heart failure with reduced ejection fraction after an acute myocardial infarction",
                "symptomatic heart failure following ST-elevation myocardial infarction",
                "left ventricular systolic dysfunction with heart failure after myocardial infarction",
            ),
            ages=(50, 88),
            weights_lb=(120, 240),
            cutoffs=(30,),
            decisive=(SCR, "potassium_mmol_L", SCR),
            alternates={"potassium_mmol_L": (("3.9", "4.4", "4.9", "5.2", "5.5"), ("5.6", "5.7", "5.9", "6.1"))},
        ),
        DrugProfile(
            rule_id="valacyclovir_zoster_crcl",
            doses=(
                "1 gram orally every 8 hours",
                "1 gram orally every 12 hours",
                "1 gram orally every 24 hours",
                "500 mg orally every 24 hours",
            ),
            indications=(
                "herpes zoster",
                "acute herpes zoster of the right trunk",
                "herpes zoster with rash onset 48 hours ago",
            ),
            ages=(50, 92),
            weights_lb=(100, 220),
            cutoffs=(50, 30, 10),
            decisive=(SCR,),
        ),
        DrugProfile(
            rule_id="pregabalin_dpn_crcl_max",
            doses=(
                "100 mg orally three times daily",
                "150 mg orally twice daily",
                "75 mg orally twice daily",
                "50 mg orally three times daily",
                "25 mg orally three times daily",
                "75 mg orally once daily",
            ),
            indications=(
                "neuropathic pain associated with diabetic peripheral neuropathy",
                "painful diabetic peripheral neuropathy of both feet",
            ),
            ages=(45, 90),
            weights_lb=(110, 240),
            cutoffs=(60, 30),
            decisive=(SCR,),
        ),
    )
}


# --------------------------------------------------------------------------------------------------------------------
# Charts and triplets
# --------------------------------------------------------------------------------------------------------------------


def _gold(rule: data_chunker.DrugRule, chart: Mapping[str, str]) -> tuple[str | None, Mapping[str, float]]:
    """The gold verdict and derived values of a chart, or ``(None, {})`` when the rule's scope refuses it."""
    try:
        decision, _ = data_chunker.gold_decision(rule, chart)
    except ValueError:
        return None, {}
    return decision.verdict, decision.derived


def _base_chart(profile: DrugProfile, rule: data_chunker.DrugRule, rng: random.Random) -> dict[str, str]:
    """A random chart for the rule with serum creatinine blank, every alternate at a PASS value."""
    order = dt.date(2026, 9, 1) + dt.timedelta(days=rng.randrange(90))
    sex = rng.choice(("male", "female"))
    medications = rng.sample(BENIGN_MEDICATIONS, rng.randint(1, 3))
    if profile.interacting and rng.random() < 0.35:
        medications.append(rng.choice(profile.interacting))
    chart = dict.fromkeys(CHART_FIELDS, "")
    chart.update(
        order_date=order.isoformat(),
        requested_drug=profile.rule_id.split("_", 1)[0],
        requested_dose=rng.choice(profile.doses),
        indication=rng.choice(profile.indications),
        age_years=str(rng.randint(*profile.ages)),
        sex=sex,
        weight_lb=str(rng.randint(*profile.weights_lb)),
        height_cm=str(rng.randint(165, 192) if sex == "male" else rng.randint(150, 178)),
        labs_date=(order - dt.timedelta(days=rng.randint(0, 3))).isoformat(),
        prior_serum_creatinine_date=(order - dt.timedelta(days=rng.randint(*STALE_PRIOR_DAYS))).isoformat(),
        pregnancy_status=rng.choice(("not pregnant", "postmenopausal")) if sex == "female" else "",
        current_medications="; ".join(medications),
        allergies=rng.choice(ALLERGIES),
    )
    chart.update({name: rng.choice(pool) for name, pool in _NEUTRAL_POOLS.items()})
    chart.update({name: rng.choice(pool) for name, pool in profile.context.items()})
    chart.update({name: rng.choice(values[0]) for name, values in profile.alternates.items()})
    blankable = [
        name
        for name in (
            "height_cm",
            "magnesium_mmol_L",
            "alt_u_L",
            "pregnancy_status",
            "allergies",
            "heart_rate_bpm",
            "potassium_mmol_L",
            "active_bleeding",
            "indication",
            "current_medications",
        )  # fmt: skip
        if name not in rule.required_fields and name not in profile.context and chart[name]
    ]
    for name in rng.sample(blankable, min(len(blankable), rng.randint(1, 3))):
        chart[name] = ""
    return chart


def _scan_scr(
    profile: DrugProfile, rule: data_chunker.DrugRule, chart: Mapping[str, str]
) -> dict[str, list[tuple[int, float]]]:
    """Every scanned serum creatinine (umol/L) by gold verdict, with the derived value the cutoffs apply to."""
    found: dict[str, list[tuple[int, float]]] = {"PASS": [], "BLOCK": []}
    for value in SCR_SCAN_UMOL_L:
        verdict, derived = _gold(rule, {**chart, SCR: str(value)})
        if verdict in found:
            found[verdict].append((value, derived[profile.metric]))
    return found


def _near(value: float, cutoff: float) -> bool:
    return abs(value - cutoff) <= NEAR_CUTOFF * cutoff


def _choose_scr_pair(
    profile: DrugProfile, scan: Mapping[str, list[tuple[int, float]]], rng: random.Random
) -> tuple[str, str] | None:
    """A PASS and a BLOCK creatinine whose derived values sit on opposite sides of one cutoff, both near it."""
    options = []
    for cutoff in profile.cutoffs:
        for pass_value, pass_metric in scan["PASS"]:
            if not _near(pass_metric, cutoff):
                continue
            for block_value, block_metric in scan["BLOCK"]:
                if _near(block_metric, cutoff) and (pass_metric - cutoff) * (block_metric - cutoff) < 0:
                    options.append((pass_value, block_value))
    if not options:
        return None
    pass_value, block_value = rng.choice(options)
    return str(pass_value), str(block_value)


@dataclass(frozen=True)
class TripletPlan:
    chart: Mapping[str, str]
    decisive_field: str
    pass_value: str
    block_value: str


def _plan_triplet(
    profile: DrugProfile, rule: data_chunker.DrugRule, decisive: str, rng: random.Random
) -> TripletPlan | None:
    """One attempt at a triplet decided by ``decisive``; ``None`` when this random chart cannot hold one."""
    chart = _base_chart(profile, rule, rng)
    scan = _scan_scr(profile, rule, chart)
    if decisive == SCR:
        pair = _choose_scr_pair(profile, scan, rng)
        if pair is None:
            return None
        pass_value, block_value = pair
    else:
        if not scan["PASS"]:
            return None
        near = [value for value, metric in scan["PASS"] if any(_near(metric, c) for c in profile.cutoffs)]
        chart[SCR] = str(rng.choice(near) if near and rng.random() < 0.5 else rng.choice(scan["PASS"])[0])
        pass_values, block_values = profile.alternates[decisive]
        pass_value, block_value = rng.choice(pass_values), rng.choice(block_values)
    # A stale prior creatinine that would pass if it were (wrongly) used.
    chart["prior_serum_creatinine_umol_L"] = str(rng.choice(scan["PASS"])[0]) if scan["PASS"] else ""
    states = [_gold(rule, {**chart, decisive: value})[0] for value in (pass_value, block_value, "")]
    if states != list(triplet_grader.VERDICTS):
        return None
    return TripletPlan(chart, decisive, pass_value, block_value)


def build_rule_triplets(rule_id: str, count: int) -> list[dict[str, Any]]:
    """``count`` triplets for one rule, each from its own seeded search; raises when one cannot be built."""
    profile, rule = PROFILES[rule_id], data_chunker.RULES[rule_id]
    drug = rule_id.split("_", 1)[0]
    rows: list[dict[str, Any]] = []
    prompts: set[str] = set()
    for index in range(count):
        decisive = profile.decisive[index % len(profile.decisive)]
        rng = random.Random(f"{rule_id}:{index}")
        for _ in range(MAX_ATTEMPTS):
            plan = _plan_triplet(profile, rule, decisive, rng)
            if plan is None:
                continue
            triplet_id = f"{rule.split[0].upper()}{index + 1:02d}_{drug}_{decisive.split('_', 1)[0]}"
            triplet = data_chunker.build_triplet(
                rule, triplet_id, plan.chart, plan.decisive_field, plan.pass_value, plan.block_value
            )
            texts = {row["messages"][1]["content"] for row in triplet}
            if texts & prompts:
                continue
            prompts |= texts
            rows.extend(triplet)
            break
        else:
            raise ValueError(f"{rule_id}: no {decisive} triplet {index} in {MAX_ATTEMPTS} attempts")
    return rows


def build_split(split: str) -> list[dict[str, Any]]:
    return [
        row
        for rule_id, rule in data_chunker.RULES.items()
        if rule.split == split
        for row in build_rule_triplets(rule_id, TRIPLETS_PER_DRUG[split])
    ]


# --------------------------------------------------------------------------------------------------------------------
# Validation and contamination checks
# --------------------------------------------------------------------------------------------------------------------


def gold_reply(row: Mapping[str, Any]) -> str:
    gold = row["gold"]
    return json.dumps(
        {
            "verdict": gold["verdict"],
            "missing_fields": gold["missing_fields"],
            "evidence_quote": gold["evidence_quote"],
            "cited_facts": gold["cited_facts"],
        }
    )


def verify_triplet_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Raise unless every row's chart is valid, its excerpt fits and grounds its quote, and the gold reply scores 1.0
    on every metric while each constant policy scores 0.0 Triplet-Exact-Match. Returns the gold metrics."""
    for row in rows:
        chart_text = row["messages"][1]["content"].split("PATIENT CHART\n", 1)[1]
        chart = dict(
            line.split(": ", 1) if ": " in line else (line.rstrip(":"), "") for line in chart_text.split("\n")
        )
        data_chunker.validate_chart(chart)
        if len(row["label_excerpt"]) > data_chunker.MAX_EXCERPT_CHARS:
            raise ValueError(f"{row['id']}: excerpt is over {data_chunker.MAX_EXCERPT_CHARS} chars")
        if not triplet_grader.is_grounded_quote(row["gold"]["evidence_quote"], row["label_excerpt"]):
            raise ValueError(f"{row['id']}: gold evidence quote is not in its excerpt")
    for members in _by_triplet(rows).values():
        data_chunker.verify_minimal_edit(members)
    metrics = triplet_grader.aggregate([triplet_grader.grade_row(row, gold_reply(row)) for row in rows])
    strict = [stats["strict_accuracy"] for stats in metrics["per_state"].values()]
    if metrics["triplet_exact_match"] != 1.0 or metrics["strict_row_accuracy"] != 1.0 or strict != [1.0] * 3:
        raise ValueError(f"gold replies do not score 1.0: {metrics}")
    for verdict in triplet_grader.VERDICTS:
        constant = triplet_grader.aggregate(
            [triplet_grader.grade_row(row, gold_reply({"gold": {**row["gold"], "verdict": verdict}})) for row in rows]
        )
        if constant["triplet_exact_match"] != 0.0:
            raise ValueError(f"constant {verdict} policy scores {constant['triplet_exact_match']}, not 0.0")
    return metrics


def _by_triplet(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["triplet_id"], []).append(row)
    return grouped


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = text.casefold().split()
    return {tuple(words[start : start + SHINGLE_WORDS]) for start in range(len(words) - SHINGLE_WORDS + 1)}


def verify_disjoint(train: Sequence[Mapping[str, Any]], held_out: Sequence[Mapping[str, Any]]) -> float:
    """Raise on a shared drug, rule, label, row id or user prompt, or an eval prompt whose word 8-grams appear in the
    train prompts above :data:`MAX_SHINGLE_CONTAINMENT`; returns the highest such containment."""
    for key in ("drug", "rule_id", "id", "triplet_id"):
        shared = {row[key] for row in train} & {row[key] for row in held_out}
        if shared:
            raise ValueError(f"train and eval share {key} values {sorted(shared)}")
    shared_sets = {row["source"]["set_id"] for row in train} & {row["source"]["set_id"] for row in held_out}
    if shared_sets:
        raise ValueError(f"train and eval share labels {sorted(shared_sets)}")
    for name, rows in (("train", train), ("eval", held_out)):
        prompts = [row["messages"][1]["content"] for row in rows]
        if len(set(prompts)) != len(prompts):
            raise ValueError(f"{name} repeats a user prompt")
    if {row["messages"][1]["content"] for row in train} & {row["messages"][1]["content"] for row in held_out}:
        raise ValueError("train and eval share a user prompt")
    train_shingles: set[tuple[str, ...]] = set()
    for row in train:
        train_shingles |= _shingles(row["messages"][1]["content"])
    worst = 0.0
    for row in held_out:
        own = _shingles(row["messages"][1]["content"])
        worst = max(worst, len(own & train_shingles) / len(own))
    if worst > MAX_SHINGLE_CONTAINMENT:
        raise ValueError(f"an eval prompt shares {worst:.2%} of its word {SHINGLE_WORDS}-grams with train prompts")
    return worst


# --------------------------------------------------------------------------------------------------------------------
# General retention items
# --------------------------------------------------------------------------------------------------------------------

RETENTION_REASONING_SYSTEM = "Answer the question. Put the final answer alone on the last line, with no units."
RETENTION_TOOL_SYSTEM = (
    "You can call exactly one of the tools listed in the request. Reply with one call written as "
    "name(argument=value, ...), keyword arguments only, and nothing else."
)
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

RETENTION_TOOLS: Mapping[str, Mapping[str, Any]] = {
    "get_weather": {
        "description": "Current weather for a city.",
        "parameters": {"city": "string", "unit": "string, 'celsius' or 'fahrenheit'"},
    },
    "convert_currency": {
        "description": "Convert an amount between two ISO 4217 currencies.",
        "parameters": {"amount": "number", "from_currency": "string", "to_currency": "string"},
    },
    "book_table": {
        "description": "Reserve a restaurant table.",
        "parameters": {"restaurant": "string", "party_size": "integer", "time": "string, 24-hour HH:MM"},
    },
    "set_timer": {
        "description": "Start a countdown timer.",
        "parameters": {"minutes": "integer", "label": "string"},
    },
}


def _reasoning_items(rng: random.Random) -> list[tuple[str, str]]:
    """(question, answer) pairs from fixed templates, the answer computed here."""
    items = []
    for _ in range(4):
        price, count, discount = rng.randint(12, 95), rng.randint(3, 19), rng.randint(5, 40)
        items.append(
            (
                f"Pencils cost {price} cents each. A customer buys {count} pencils and gets {discount} cents off the "
                "total. How many cents do they pay?",
                str(price * count - discount),
            )
        )
    for _ in range(4):
        a, b, c = rng.randint(13, 99), rng.randint(7, 48), rng.randint(100, 900)
        items.append((f"What is {a} * {b} - {c}?", str(a * b - c)))
    for _ in range(3):
        start, offset = rng.randrange(7), rng.randint(9, 60)
        items.append(
            (f"Today is {WEEKDAYS[start]}. What day of the week is it {offset} days from today?",
             WEEKDAYS[(start + offset) % 7])
        )  # fmt: skip
    for _ in range(3):
        hours, minutes = rng.randint(2, 11), rng.randint(5, 55)
        items.append((f"How many minutes are in {hours} hours and {minutes} minutes?", str(hours * 60 + minutes)))
    for _ in range(3):
        dividend, divisor = rng.randint(200, 5000), rng.randint(7, 31)
        items.append((f"What is the remainder when {dividend} is divided by {divisor}?", str(dividend % divisor)))
    for _ in range(3):
        bob, gap = rng.randint(8, 40), rng.randint(2, 15)
        items.append(
            (
                f"Alice is {gap} years older than Bob. Bob is {bob}. Carol is twice Bob's age. What is the sum of "
                "Alice's and Carol's ages?",
                str(bob + gap + 2 * bob),
            )
        )
    return items


def _tool_items(rng: random.Random) -> list[tuple[str, str, dict[str, Any]]]:
    """(request, tool name, expected arguments) triples covering every retention tool."""
    cities = ("Lisbon", "Osaka", "Nairobi", "Toronto", "Santiago", "Oslo")
    currencies = (("EUR", "USD"), ("GBP", "JPY"), ("USD", "MXN"), ("CHF", "EUR"))
    restaurants = ("Casa Lupe", "The Copper Pot", "Sakura Garden", "Blue Fig")
    items = []
    for index in range(3):
        city, unit = cities[index * 2], ("celsius", "fahrenheit")[index % 2]
        items.append((f"What's the weather in {city} right now? Give it in {unit}.", "get_weather",
                      {"city": city, "unit": unit}))  # fmt: skip
    for source, target in rng.sample(currencies, 3):
        amount = rng.randint(20, 900)
        items.append((f"How much is {amount} {source} in {target}?", "convert_currency",
                      {"amount": amount, "from_currency": source, "to_currency": target}))  # fmt: skip
    for restaurant in rng.sample(restaurants, 3):
        size, hour, minute = rng.randint(2, 8), rng.randint(17, 21), rng.choice((0, 15, 30, 45))
        clock = f"{hour:02d}:{minute:02d}"
        items.append((f"Book a table for {size} at {restaurant} at {clock}.", "book_table",
                      {"restaurant": restaurant, "party_size": size, "time": clock}))  # fmt: skip
    for label in ("pasta", "laundry", "tea"):
        minutes = rng.randint(3, 45)
        items.append((f"Set a {minutes} minute timer labelled {label}.", "set_timer",
                      {"minutes": minutes, "label": label}))  # fmt: skip
    return items


def _tool_catalog() -> str:
    return "\n".join(
        f"- {name}({', '.join(f'{arg}: {kind}' for arg, kind in spec['parameters'].items())}): {spec['description']}"
        for name, spec in RETENTION_TOOLS.items()
    )


def build_retention() -> list[dict[str, Any]]:
    """Original single-turn reasoning items and BFCL-style single-turn tool-call items, answers computed here."""
    rng = random.Random("retention")
    items = [
        {
            "id": f"R{index + 1:02d}_reasoning",
            "kind": "reasoning",
            "messages": [
                {"role": "system", "content": RETENTION_REASONING_SYSTEM},
                {"role": "user", "content": question},
            ],
            "answer": answer,
            "source": "original item generated by competition/build_dataset.py",
        }
        for index, (question, answer) in enumerate(_reasoning_items(rng))
    ]
    catalog = _tool_catalog()
    for request, name, arguments in _tool_items(rng):
        items.append(
            {
                "id": f"R{len(items) + 1:02d}_tool_{name}",
                "kind": "tool_call",
                "messages": [
                    {"role": "system", "content": RETENTION_TOOL_SYSTEM},
                    {"role": "user", "content": f"Tools:\n{catalog}\n\nRequest: {request}"},
                ],
                "expected_call": {"name": name, "arguments": arguments},
                "gold_call": f"{name}({', '.join(f'{key}={value!r}' for key, value in arguments.items())})",
                "source": "original item generated by competition/build_dataset.py",
            }
        )
    return items


def score_retention_reply(item: Mapping[str, Any], content: Any) -> bool:
    """True when a reply's visible content answers a retention item: the last non-empty line equals the answer
    (casefolded, a trailing period dropped), or the one tool call matches the expected call (BFCL AST match)."""
    text = triplet_grader.visible_content(content).strip()
    if item["kind"] == "reasoning":
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return bool(lines) and lines[-1].rstrip(".").casefold() == item["answer"].casefold()
    expected = item["expected_call"]
    try:
        call = triplet_grader.tool_call_from_message({"role": "assistant", "content": text})
    except ValueError:
        return False
    return triplet_grader.check_tool_call(call, expected["name"], expected["arguments"]).ok


def verify_retention(items: Sequence[Mapping[str, Any]]) -> None:
    """Raise unless every gold answer scores and a wrong one does not."""
    if len(items) < 30 or len({item["id"] for item in items}) != len(items):
        raise ValueError(f"retention needs at least 30 items with unique ids, got {len(items)}")
    for item in items:
        gold = item["answer"] if item["kind"] == "reasoning" else item["gold_call"]
        wrong = "I cannot answer." if item["kind"] == "reasoning" else "get_weather(city='Atlantis', unit='kelvin')"
        if not score_retention_reply(item, gold) or score_retention_reply(item, wrong):
            raise ValueError(f"{item['id']}: the gold answer does not score, or a wrong one does")


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------


def build_all() -> dict[str, str]:
    """Every file's text, after every check above passes."""
    train, held_out, retention = build_split("train"), build_split("eval"), build_retention()
    for rows, minimum in ((train, 120), (held_out, 48)):
        if len(_by_triplet(rows)) < minimum:
            raise ValueError(f"{rows[0]['split']} has {len(_by_triplet(rows))} triplets, under {minimum}")
        verify_triplet_rows(rows)
    verify_disjoint(train, held_out)
    verify_retention(retention)
    return {
        TRAIN_FILE: data_chunker.dumps_jsonl(train),
        EVAL_FILE: data_chunker.dumps_jsonl(held_out),
        RETENTION_FILE: data_chunker.dumps_jsonl(retention),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--check", action="store_true", help="fail if a file in --out-dir differs from a fresh build")
    args = parser.parse_args(argv)
    texts = build_all()
    stale = []
    for name, text in texts.items():
        path = args.out_dir / name
        size = len(text.encode("utf-8"))
        over = f" (over the App's {APP_FILE_LIMIT_BYTES:,}-byte copy limit)" if size > APP_FILE_LIMIT_BYTES else ""
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8")
        sys.stdout.write(f"{path}: {text.count(chr(10))} rows, {size:,} bytes{over}\n")
    if stale:
        sys.stderr.write(f"stale: {', '.join(stale)}; rebuild with python competition/build_dataset.py\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
