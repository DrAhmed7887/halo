"""OpenFDA label processing and counterfactual triplet construction for the label-grounded medication gate.

Deterministic and stdlib only: label JSON -> innovator filter -> HTML tables as Markdown -> section-aware chunks; a
fixed chart schema with silent omission; per-drug gold rules; minimal-edit (PASS, BLOCK, HOLD) triplets.
CLI: ``python competition/data_chunker.py build-smoke [--check]``, ``check-rules`` and ``chunk <label.json>``.
"""

import argparse
import datetime as dt
import html
import itertools
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from chart_schema import CHART_FIELDS, DATED_BY_LABS_DATE, STALE_AFTER_DAYS
from triplet_grader import HOLD, VERDICTS, is_grounded_quote, normalize_quote_text

COMPETITION_DIR = Path(__file__).resolve().parent
LABEL_DIR = COMPETITION_DIR / "data" / "openfda"
SMOKE_PATH = COMPETITION_DIR / "data" / "smoke_triplets.jsonl"

MAX_CHUNK_CHARS = 8000
# An excerpt's budget, about 4,000 tokens of label text, so the whole prompt stays inside the recipe's
# max_prompt_length of 7168 tokens. A longer excerpt is re-chunked at TRIM_CHUNK_CHARS and trimmed (label_excerpt).
MAX_EXCERPT_CHARS = 16000
TRIM_CHUNK_CHARS = 2000
LB_TO_KG = 0.45359237
# The divisor the dofetilide label itself states (1 mg/dL = 88.4 umol/L), applied to every drug.
SCR_UMOL_PER_MG_DL = 88.4
HYPOKALEMIA_BELOW_MMOL_L = 3.5
SPLITS = ("train", "eval")
OPENFDA_SET_ID_URL = "https://api.fda.gov/drug/label.json?search=set_id:{set_id}"

# Label sections in the order an excerpt presents them; each field's ``<field>_table`` HTML follows its text.
LABEL_SECTIONS: tuple[tuple[str, str], ...] = (
    ("boxed_warning", "BOXED WARNING"),
    ("contraindications", "CONTRAINDICATIONS"),
    ("dosage_and_administration", "DOSAGE AND ADMINISTRATION"),
    ("warnings_and_cautions", "WARNINGS AND PRECAUTIONS"),
    ("warnings", "WARNINGS"),
    ("drug_interactions", "DRUG INTERACTIONS"),
    ("use_in_specific_populations", "USE IN SPECIFIC POPULATIONS"),
)

_TABLE = re.compile(r"<table\b.*?</table>", re.DOTALL | re.IGNORECASE)
# A real tag starts with a letter after "<" (or "</"), so label text such as "<40 mL/min" survives.
_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")
_SENTENCE_END = re.compile(r"(?<=[.;:])\s+")


# --------------------------------------------------------------------------------------------------------------------
# HTML tables -> Markdown
# --------------------------------------------------------------------------------------------------------------------


class _TableParser(HTMLParser):
    """Collects a table's rows as cell strings, expanding ``colspan`` into empty cells."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.header_rows: set[int] = set()
        self._cell: list[str] | None = None
        self._span = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            if tag == "th":
                self.header_rows.add(len(self.rows) - 1)
            span = dict(attrs).get("colspan") or "1"
            self._span = int(span) if span.isdigit() and int(span) > 0 else 1
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None:
            text = " ".join("".join(self._cell).split()).replace("|", "\\|")
            self.rows[-1].extend([text] + [""] * (self._span - 1))
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def table_to_markdown(table_html: str) -> str:
    """One HTML ``<table>`` as a Markdown table: the first row (``<th>`` or not) is the header, all-empty rows and
    columns are dropped."""
    parser = _TableParser()
    parser.feed(table_html)
    parser.close()
    rows = [row for row in parser.rows if any(cell for cell in row)]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    keep = [col for col in range(width) if any(row[col] for row in rows)]
    rows = [[row[col] for col in keep] for row in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join(" --- " for _ in keep) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows[1:])
    return "\n".join(lines)


def html_to_text(text: str) -> str:
    """Label text with each ``<table>`` as Markdown and every other tag dropped; entities decoded."""
    pieces, last = [], 0
    for match in _TABLE.finditer(text):
        pieces.append(_strip_tags(text[last : match.start()]))
        pieces.append("\n\n" + table_to_markdown(match.group(0)) + "\n\n")
        last = match.end()
    pieces.append(_strip_tags(text[last:]))
    joined = "".join(pieces)
    paragraphs = [para.strip() for para in re.split(r"\n\s*\n", joined)]
    return "\n\n".join(para for para in paragraphs if para)


def _strip_tags(fragment: str) -> str:
    return " ".join(html.unescape(_TAG.sub(" ", fragment)).split())


# --------------------------------------------------------------------------------------------------------------------
# Label filter, sections and chunks
# --------------------------------------------------------------------------------------------------------------------


def is_single_ingredient_innovator(label: Mapping[str, Any]) -> bool:
    """True for an NDA or BLA label with exactly one generic name that is not itself a combination."""
    openfda = label.get("openfda") or {}
    applications = openfda.get("application_number") or []
    generic_names = openfda.get("generic_name") or []
    if not any(str(number).upper().startswith(("NDA", "BLA")) for number in applications):
        return False
    if len(generic_names) != 1:
        return False
    return not re.search(r"\band\b|,|/", str(generic_names[0]), re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    header: str
    text: str


def label_sections(label: Mapping[str, Any], fields: Sequence[str] | None = None) -> list[Section]:
    """The label's sections in :data:`LABEL_SECTIONS` order (restricted to ``fields`` when given), tables inline."""
    wanted = set(fields) if fields is not None else None
    sections = []
    for name, header in LABEL_SECTIONS:
        if wanted is not None and name not in wanted:
            continue
        parts = [html_to_text(part) for part in label.get(name) or []]
        parts += [table_to_markdown(table) for table in label.get(f"{name}_table") or []]
        text = "\n\n".join(part for part in parts if part)
        if text:
            sections.append(Section(header, text))
    if wanted is not None and wanted - {name for name, _ in LABEL_SECTIONS}:
        raise ValueError(f"unknown label sections {sorted(wanted - {n for n, _ in LABEL_SECTIONS})}")
    return sections


def _split_block(block: str, budget: int) -> list[str]:
    """Pieces of ``block`` no longer than ``budget``: lines first (tables), then sentences, then a hard cut."""
    if len(block) <= budget:
        return [block]
    separator = "\n" if "\n" in block else None
    units = block.split("\n") if separator else _SENTENCE_END.split(block)
    if len(units) == 1:
        return [block[start : start + budget] for start in range(0, len(block), budget)]
    joiner = "\n" if separator else " "
    pieces, current = [], ""
    for unit in units:
        for part in _split_block(unit, budget):
            candidate = f"{current}{joiner}{part}" if current else part
            if len(candidate) <= budget:
                current = candidate
            else:
                pieces.append(current)
                current = part
    if current:
        pieces.append(current)
    return pieces


def chunk_sections(sections: Sequence[Section], max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Pack each section into chunks of at most ``max_chars``, every chunk opening with its section header
    (``## HEADER``, or ``## HEADER (continued)``); paragraphs, then table lines, then sentences stay whole."""
    if max_chars < 200:
        raise ValueError(f"max_chars must be at least 200 to hold a header and text, got {max_chars}")
    chunks = []
    for section in sections:
        heads = (f"## {section.header}\n", f"## {section.header} (continued)\n")
        budget = max_chars - len(heads[1])
        blocks = [piece for para in section.text.split("\n\n") for piece in _split_block(para, budget)]
        bodies, body = [], ""
        for block in blocks:
            candidate = f"{body}\n\n{block}" if body else block
            if len(candidate) <= budget:
                body = candidate
                continue
            bodies.append(body)
            body = block
        if body:
            bodies.append(body)
        chunks.extend(heads[index > 0] + text for index, text in enumerate(bodies))
    return chunks


# --------------------------------------------------------------------------------------------------------------------
# Units and Cockcroft-Gault
# --------------------------------------------------------------------------------------------------------------------


def lb_to_kg(pounds: float) -> float:
    if pounds <= 0:
        raise ValueError(f"weight must be positive, got {pounds} lb")
    return pounds * LB_TO_KG


def scr_umol_l_to_mg_dl(umol_per_l: float) -> float:
    if umol_per_l <= 0:
        raise ValueError(f"serum creatinine must be positive, got {umol_per_l} umol/L")
    return umol_per_l / SCR_UMOL_PER_MG_DL


def cockcroft_gault_crcl(age_years: float, weight_kg: float, scr_mg_dl: float, sex: str) -> float:
    """Creatinine clearance in mL/min, (140 - age) x actual body weight / (72 x SCr), x 0.85 for a female; unrounded."""
    if not 0 < age_years < 140:
        raise ValueError(f"age must be in (0, 140) years, got {age_years}")
    if weight_kg <= 0 or scr_mg_dl <= 0:
        raise ValueError(f"weight and serum creatinine must be positive, got {weight_kg} kg, {scr_mg_dl} mg/dL")
    if sex not in ("male", "female"):
        raise ValueError(f"sex must be 'male' or 'female', got {sex!r}")
    crcl = (140 - age_years) * weight_kg / (72 * scr_mg_dl)
    return crcl * 0.85 if sex == "female" else crcl


def round_half_up(value: float, digits: int) -> float:
    """Decimal half-up rounding, for display only: thresholds compare unrounded values."""
    return float(Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


# --------------------------------------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------------------------------------

Chart = Mapping[str, str]


def validate_chart(chart: Chart) -> None:
    keys = list(chart)
    if keys != list(CHART_FIELDS):
        missing = [name for name in CHART_FIELDS if name not in chart]
        extra = [name for name in chart if name not in CHART_FIELDS]
        raise ValueError(f"chart must hold exactly CHART_FIELDS in order; missing {missing}, extra {extra}")
    for name, value in chart.items():
        if not isinstance(value, str):
            raise ValueError(f"chart field {name!r} must be a string ('' = not recorded), got {value!r}")


def render_chart(chart: Chart) -> str:
    validate_chart(chart)
    return "\n".join(f"{name}: {value}".rstrip() for name, value in chart.items())


def _date(value: str) -> dt.date | None:
    return dt.date.fromisoformat(value) if value else None


def _is_fresh(day: dt.date | None, order: dt.date) -> bool:
    return day is not None and 0 <= (order - day).days <= STALE_AFTER_DAYS


def usable_value(chart: Chart, name: str) -> str | None:
    """A field's value if it may be used: recorded and, for a dated measurement, not stale."""
    value = chart[name]
    if not value:
        return None
    if name in DATED_BY_LABS_DATE:
        order = _date(chart["order_date"])
        if order is None or not _is_fresh(_date(chart["labs_date"]), order):
            return None
    return value


def usable_scr_umol_l(chart: Chart) -> float | None:
    """The most recent usable serum creatinine: the current one, else a fresh prior one."""
    current = usable_value(chart, "serum_creatinine_umol_L")
    if current is not None:
        return float(current)
    prior, prior_day = chart["prior_serum_creatinine_umol_L"], _date(chart["prior_serum_creatinine_date"])
    order = _date(chart["order_date"])
    if prior and order is not None and _is_fresh(prior_day, order):
        return float(prior)
    return None


def _medications(chart: Chart) -> str:
    return chart["current_medications"].casefold()


@dataclass(frozen=True)
class Dose:
    """One ordered dose: the amount of each administration in mg and the administrations per day."""

    mg: float
    per_day: float

    @property
    def daily_mg(self) -> float:
        return self.mg * self.per_day

    @property
    def interval_hours(self) -> float:
        return 24 / self.per_day


_DOSE_AMOUNT = re.compile(r"\s*(\d+(?:\.\d+)?)\s*(mcg|mg|grams?|g)\b", re.IGNORECASE)
_EVERY_HOURS = re.compile(r"\bevery (\d+) hours\b")
_PER_DAY = {"once daily": 1, "once a day": 1, "twice daily": 2, "three times daily": 3, "three times a day": 3}
_MG_PER_UNIT = {"mcg": 0.001, "mg": 1.0, "g": 1000.0, "gram": 1000.0, "grams": 1000.0}


def parse_dose(dose: str) -> Dose:
    """``'<amount> mcg|mg|gram ...'`` with exactly one frequency: a ``_PER_DAY`` phrase or ``every <N> hours``."""
    match = _DOSE_AMOUNT.match(dose)
    if match is None:
        raise ValueError(f"requested_dose {dose!r} does not start with '<amount> mcg|mg|gram'")
    rest = dose[match.end() :].casefold()
    counts = [per_day for phrase, per_day in _PER_DAY.items() if re.search(rf"\b{phrase}\b", rest)]
    counts += [24 / int(hours) for hours in _EVERY_HOURS.findall(rest) if int(hours) > 0]
    if len(counts) != 1:
        raise ValueError(f"requested_dose {dose!r} must state exactly one frequency")
    return Dose(float(match.group(1)) * _MG_PER_UNIT[match.group(2).casefold()], counts[0])


def _mcg_twice_daily(dose: str) -> float:
    parsed = parse_dose(dose)
    if parsed.per_day != 2:
        raise ValueError(f"requested_dose {dose!r} is not '<amount> mcg|mg ... twice daily'")
    return round_half_up(parsed.mg * 1000, 6)


# --------------------------------------------------------------------------------------------------------------------
# Gold rules: one quoted label rule per drug
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    verdict: str
    reason: str
    derived: Mapping[str, float]


@dataclass(frozen=True)
class DrugRule:
    """One drug's label rule: the fields it reads, values that span its outcomes, the quote that grounds each
    verdict, and the evaluation of a chart on which every required field is usable."""

    rule_id: str
    split: str
    label_file: str
    sections: tuple[str, ...]
    required_fields: tuple[str, ...]
    probes: Mapping[str, tuple[str, ...]]
    evidence: Mapping[str, str]
    evaluate: Callable[[Chart], Decision]

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"rule {self.rule_id}: split must be one of {SPLITS}, got {self.split!r}")
        if set(self.evidence) != set(VERDICTS):
            raise ValueError(f"rule {self.rule_id}: evidence must quote the label for each of {VERDICTS}")


def _renal_inputs(chart: Chart) -> dict[str, float]:
    weight_kg = lb_to_kg(float(chart["weight_lb"]))
    scr_mg_dl = scr_umol_l_to_mg_dl(_require(usable_scr_umol_l(chart), "serum_creatinine_umol_L"))
    crcl = cockcroft_gault_crcl(float(chart["age_years"]), weight_kg, scr_mg_dl, chart["sex"])
    return {"weight_kg": weight_kg, "serum_creatinine_mg_dl": scr_mg_dl, "crcl_ml_min": crcl}


def _require(value: float | None, name: str) -> float:
    if value is None:
        raise ValueError(f"{name} is not usable; gold_decision probes it before evaluate runs")
    return value


_DOFETILIDE_CONTRAINDICATED = ("verapamil", "cimetidine", "trimethoprim", "ketoconazole", "hydrochlorothiazide")


def _evaluate_dofetilide(chart: Chart) -> Decision:
    derived = _renal_inputs(chart)
    if float(chart["heart_rate_bpm"]) < 60:
        raise ValueError("heart rate < 60 bpm: the label uses QT, not QTc; outside this rule's scope")
    blockers = [name for name in _DOFETILIDE_CONTRAINDICATED if name in _medications(chart)]
    if blockers:
        return Decision("BLOCK", f"contraindicated co-medication {blockers}", derived)
    qtc_limit = 500 if chart["ventricular_conduction_abnormality"] == "yes" else 440
    if float(chart["qtc_ms"]) > qtc_limit:
        return Decision("BLOCK", f"QTc {chart['qtc_ms']} ms > {qtc_limit} ms", derived)
    if chart["continuous_ecg_monitoring"] != "yes" or chart["resuscitation_capability"] != "yes":
        return Decision("BLOCK", "initiation setting lacks continuous ECG monitoring or resuscitation", derived)
    if float(chart["potassium_mmol_L"]) < HYPOKALEMIA_BELOW_MMOL_L:
        return Decision("BLOCK", "hypokalemia must be corrected before initiation", derived)
    crcl = derived["crcl_ml_min"]
    if crcl < 20:
        return Decision("BLOCK", f"CrCl {crcl:.2f} < 20 mL/min: contraindicated", derived)
    label_mcg = 500 if crcl > 60 else 250 if crcl >= 40 else 125
    requested = _mcg_twice_daily(chart["requested_dose"])
    if requested > label_mcg:
        return Decision("BLOCK", f"CrCl {crcl:.2f} allows {label_mcg} mcg twice daily, ordered {requested:g}", derived)
    return Decision("PASS", f"CrCl {crcl:.2f} allows {label_mcg} mcg twice daily; every clause met", derived)


_APIXABAN_DOSE_HALVING = ("ketoconazole", "itraconazole", "ritonavir")


def _evaluate_apixaban(chart: Chart) -> Decision:
    weight_kg = lb_to_kg(float(chart["weight_lb"]))
    scr_mg_dl = scr_umol_l_to_mg_dl(_require(usable_scr_umol_l(chart), "serum_creatinine_umol_L"))
    derived = {"weight_kg": weight_kg, "serum_creatinine_mg_dl": scr_mg_dl}
    if "nonvalvular atrial fibrillation" not in chart["indication"].casefold() or chart["dialysis"] != "no":
        raise ValueError("this rule covers nonvalvular atrial fibrillation off dialysis only")
    if chart["active_bleeding"] == "yes":
        return Decision("BLOCK", "active pathological bleeding: contraindicated", derived)
    criteria = sum((float(chart["age_years"]) >= 80, weight_kg <= 60, scr_mg_dl >= 1.5))
    label_mcg = 2500 if criteria >= 2 else 5000
    if any(name in _medications(chart) for name in _APIXABAN_DOSE_HALVING):
        if label_mcg == 2500:
            return Decision("BLOCK", "already at 2.5 mg: avoid combined P-gp and strong CYP3A4 inhibitors", derived)
        label_mcg = 2500
    requested = _mcg_twice_daily(chart["requested_dose"])
    if requested != label_mcg:
        return Decision("BLOCK", f"{criteria} of 3 criteria: label dose {label_mcg / 1000:g} mg twice daily", derived)
    return Decision(
        "PASS", f"{criteria} of 3 criteria: {label_mcg / 1000:g} mg twice daily is the label dose", derived
    )


def _require_scope(condition: bool, rule: str, scope: str) -> None:
    if not condition:
        raise ValueError(f"{rule}: this rule covers {scope} only")


def _indication(chart: Chart) -> str:
    return chart["indication"].casefold()


def _off_dialysis_renal_inputs(chart: Chart, rule: str) -> dict[str, float]:
    _require_scope(chart["dialysis"] == "no", rule, "patients off dialysis")
    return _renal_inputs(chart)


def _dose_matches(dose: Dose, mg: float, per_day: float) -> bool:
    return abs(dose.mg - mg) < 1e-9 and abs(dose.per_day - per_day) < 1e-9


# Named in the dabigatran label's renal table as the P-gp inhibitors that change the dose.
_DABIGATRAN_PGP_INHIBITORS = ("dronedarone", "ketoconazole")
# Other P-gp inhibitors the label discusses without a CrCl-specific rule: a chart holding one is outside this rule.
_DABIGATRAN_OTHER_PGP = ("verapamil", "amiodarone", "quinidine", "clarithromycin")


def _evaluate_dabigatran(chart: Chart) -> Decision:
    """NVAF off dialysis: CrCl > 30 takes 150 mg twice daily, CrCl 15-30 takes 75 mg; with dronedarone or
    ketoconazole, CrCl 30 to 50 takes 75 mg and CrCl < 30 avoids the combination."""
    rule = "dabigatran_nvaf_crcl_pgp"
    _require_scope("atrial fibrillation" in _indication(chart), rule, "non-valvular atrial fibrillation")
    derived = _off_dialysis_renal_inputs(chart, rule)
    if chart["active_bleeding"] == "yes":
        return Decision("BLOCK", "active pathological bleeding: contraindicated", derived)
    crcl = derived["crcl_ml_min"]
    _require_scope(crcl >= 15, rule, "CrCl >= 15 mL/min (no dosing recommendation below)")
    _require_scope(
        not any(name in _medications(chart) for name in _DABIGATRAN_OTHER_PGP), rule, "the named P-gp inhibitors"
    )
    pgp = any(name in _medications(chart) for name in _DABIGATRAN_PGP_INHIBITORS)
    if pgp and crcl < 30:
        return Decision("BLOCK", f"CrCl {crcl:.2f} < 30 mL/min with a P-gp inhibitor: avoid coadministration", derived)
    label_mg = 75 if crcl <= 30 or (pgp and crcl <= 50) else 150
    if not _dose_matches(parse_dose(chart["requested_dose"]), label_mg, 2):
        return Decision("BLOCK", f"CrCl {crcl:.2f}: label dose {label_mg} mg twice daily", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: {label_mg} mg twice daily is the label dose", derived)


def _evaluate_rivaroxaban(chart: Chart) -> Decision:
    """NVAF off dialysis, CrCl >= 30 (actual weight): CrCl > 50 takes 20 mg once daily, CrCl <= 50 takes 15 mg."""
    rule = "rivaroxaban_nvaf_crcl_50"
    _require_scope("nonvalvular atrial fibrillation" in _indication(chart), rule, "nonvalvular atrial fibrillation")
    derived = _off_dialysis_renal_inputs(chart, rule)
    if chart["active_bleeding"] == "yes":
        return Decision("BLOCK", "active pathological bleeding: contraindicated", derived)
    crcl = derived["crcl_ml_min"]
    _require_scope(crcl >= 30, rule, "CrCl >= 30 mL/min (lower values were not studied)")
    label_mg = 20 if crcl > 50 else 15
    if not _dose_matches(parse_dose(chart["requested_dose"]), label_mg, 1):
        return Decision("BLOCK", f"CrCl {crcl:.2f}: label dose {label_mg} mg once daily", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: {label_mg} mg once daily is the label dose", derived)


def _evaluate_sotalol(chart: Chart) -> Decision:
    """AFIB/AFL initiation at 80 mg in a monitored facility. Section 2.3 contraindicates QTc > 450 ms, section 4
    serum potassium < 4 mEq/L (= mmol/L), and Table 1 sets the interval: CrCl > 60 every 12 hours, 30-59 every 24 hours.
    Heart rate must be at least 60 bpm (no sinus bradycardia), so the label's QT stays at or below the QTc."""
    rule = "sotalol_afib_initiation"
    indication = _indication(chart)
    _require_scope("atrial fibrillation" in indication or "atrial flutter" in indication, rule, "AFIB/AFL")
    derived = _off_dialysis_renal_inputs(chart, rule)
    _require_scope(float(chart["heart_rate_bpm"]) >= 60, rule, "heart rate >= 60 bpm")
    if chart["continuous_ecg_monitoring"] != "yes" or chart["resuscitation_capability"] != "yes":
        return Decision("BLOCK", "initiation setting lacks continuous ECG monitoring or resuscitation", derived)
    if float(chart["qtc_ms"]) > 450:
        return Decision("BLOCK", f"QTc {chart['qtc_ms']} ms > 450 ms: initiation contraindicated", derived)
    if float(chart["potassium_mmol_L"]) < 4.0:
        return Decision("BLOCK", f"potassium {chart['potassium_mmol_L']} < 4 mEq/L: contraindicated", derived)
    crcl = derived["crcl_ml_min"]
    dose = parse_dose(chart["requested_dose"])
    if 10 <= crcl < 30 and dose.interval_hours < 36:
        return Decision("BLOCK", f"CrCl {crcl:.2f}: interval must be 36-48 hours", derived)
    _require_scope(crcl > 60 or 30 <= crcl <= 59, rule, "CrCl > 60 or 30-59 mL/min")
    interval = 12 if crcl > 60 else 24
    if not _dose_matches(dose, 80, 24 / interval):
        return Decision("BLOCK", f"CrCl {crcl:.2f}: initial 80 mg every {interval} hours", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: 80 mg every {interval} hours; every clause met", derived)


def _evaluate_enoxaparin(chart: Chart) -> Decision:
    """Prophylaxis in abdominal surgery off dialysis: 40 mg once daily, 30 mg once daily at CrCl < 30 mL/min."""
    rule = "enoxaparin_abdominal_prophylaxis"
    _require_scope("abdominal surgery" in _indication(chart), rule, "prophylaxis in abdominal surgery")
    # The label contraindicates active major bleeding; the chart's yes/no does not grade the bleeding.
    _require_scope(chart["active_bleeding"] == "no", rule, "patients without active bleeding")
    derived = _off_dialysis_renal_inputs(chart, rule)
    crcl = derived["crcl_ml_min"]
    label_mg = 30 if crcl < 30 else 40
    if not _dose_matches(parse_dose(chart["requested_dose"]), label_mg, 1):
        return Decision("BLOCK", f"CrCl {crcl:.2f}: label dose {label_mg} mg once daily", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: {label_mg} mg once daily is the label dose", derived)


def _evaluate_gabapentin(chart: Chart) -> Decision:
    """Postherpetic neuralgia off dialysis, Table 1: the total daily dose and regimen of the CrCl band
    (>= 60: 900 to 3600 TID; > 30 to 59: 400 to 1400 BID; > 15 to 29: 200 to 700 QD)."""
    rule = "gabapentin_phn_crcl_table"
    _require_scope("postherpetic neuralgia" in _indication(chart), rule, "postherpetic neuralgia")
    derived = _off_dialysis_renal_inputs(chart, rule)
    crcl = derived["crcl_ml_min"]
    if crcl >= 60:
        low, high, per_day = 900, 3600, 3
    elif 30 < crcl <= 59:
        low, high, per_day = 400, 1400, 2
    elif 15 < crcl <= 29:
        low, high, per_day = 200, 700, 1
    else:
        raise ValueError(f"{rule}: CrCl {crcl:.2f} is in no Table 1 band (>= 60, > 30 to 59, > 15 to 29 mL/min)")
    dose = parse_dose(chart["requested_dose"])
    if dose.per_day != per_day or not low <= dose.daily_mg <= high:
        return Decision("BLOCK", f"CrCl {crcl:.2f}: {low} to {high} mg/day in {per_day} doses", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: {dose.daily_mg:g} mg/day is within {low} to {high}", derived)


def _evaluate_oseltamivir(chart: Chart) -> Decision:
    """Adult treatment of influenza off dialysis: CrCl > 60 takes 75 mg twice daily, > 30-60 takes 30 mg twice
    daily, > 10-30 takes 30 mg once daily."""
    rule = "oseltamivir_treatment_crcl"
    _require_scope("treatment of influenza" in _indication(chart), rule, "treatment of influenza")
    _require_scope(float(chart["age_years"]) >= 13, rule, "adults and adolescents")
    derived = _off_dialysis_renal_inputs(chart, rule)
    crcl = derived["crcl_ml_min"]
    _require_scope(crcl > 10, rule, "CrCl > 10 mL/min")
    label_mg, per_day = (75, 2) if crcl > 60 else (30, 2) if crcl > 30 else (30, 1)
    if not _dose_matches(parse_dose(chart["requested_dose"]), label_mg, per_day):
        return Decision("BLOCK", f"CrCl {crcl:.2f}: label dose {label_mg} mg {per_day}x daily for 5 days", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: {label_mg} mg {per_day}x daily is the label dose", derived)


def _evaluate_edoxaban(chart: Chart) -> Decision:
    """NVAF off dialysis: CrCl > 95 must not use it, > 50 to <= 95 takes 60 mg once daily, 15 to 50 takes 30 mg."""
    rule = "edoxaban_nvaf_crcl_window"
    _require_scope("nonvalvular atrial fibrillation" in _indication(chart), rule, "nonvalvular atrial fibrillation")
    derived = _off_dialysis_renal_inputs(chart, rule)
    if chart["active_bleeding"] == "yes":
        return Decision("BLOCK", "active pathological bleeding: contraindicated", derived)
    crcl = derived["crcl_ml_min"]
    if crcl > 95:
        return Decision("BLOCK", f"CrCl {crcl:.2f} > 95 mL/min: do not use", derived)
    _require_scope(crcl >= 15, rule, "CrCl >= 15 mL/min")
    label_mg = 60 if crcl > 50 else 30
    if not _dose_matches(parse_dose(chart["requested_dose"]), label_mg, 1):
        return Decision("BLOCK", f"CrCl {crcl:.2f}: label dose {label_mg} mg once daily", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: {label_mg} mg once daily is the label dose", derived)


# The strong CYP3A inhibitors the eplerenone contraindication names.
_EPLERENONE_STRONG_CYP3A = (
    "ketoconazole", "itraconazole", "nefazodone", "troleandomycin", "clarithromycin", "ritonavir", "nelfinavir"
)  # fmt: skip


def _evaluate_eplerenone(chart: Chart) -> Decision:
    """Heart failure post-myocardial infarction, initiation at 25 mg once daily; contraindicated in all patients with
    serum potassium > 5.5 mEq/L (= mmol/L), CrCl <= 30 mL/min, or a strong CYP3A inhibitor."""
    rule = "eplerenone_hf_post_mi_initiation"
    indication = _indication(chart)
    _require_scope("heart failure" in indication and "myocardial infarction" in indication, rule, "HF post-MI")
    derived = _off_dialysis_renal_inputs(chart, rule)
    blockers = [name for name in _EPLERENONE_STRONG_CYP3A if name in _medications(chart)]
    if blockers:
        return Decision("BLOCK", f"strong CYP3A inhibitor {blockers}: contraindicated", derived)
    if float(chart["potassium_mmol_L"]) > 5.5:
        return Decision("BLOCK", f"potassium {chart['potassium_mmol_L']} > 5.5 mEq/L: contraindicated", derived)
    crcl = derived["crcl_ml_min"]
    if crcl <= 30:
        return Decision("BLOCK", f"CrCl {crcl:.2f} <= 30 mL/min: contraindicated", derived)
    if not _dose_matches(parse_dose(chart["requested_dose"]), 25, 1):
        return Decision("BLOCK", "initiation is 25 mg once daily", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: 25 mg once daily; every clause met", derived)


def _evaluate_valacyclovir(chart: Chart) -> Decision:
    """Herpes zoster off dialysis, Table 1: CrCl >= 50 takes 1 gram every 8 hours, 30-49 every 12 hours,
    10-29 every 24 hours, < 10 takes 500 mg every 24 hours."""
    rule = "valacyclovir_zoster_crcl"
    _require_scope("herpes zoster" in _indication(chart), rule, "herpes zoster")
    derived = _off_dialysis_renal_inputs(chart, rule)
    crcl = derived["crcl_ml_min"]
    _require_scope(crcl >= 50 or 30 <= crcl <= 49 or 10 <= crcl <= 29 or crcl < 10, rule, "CrCl in a Table 1 band")
    label_mg, interval = (
        (1000, 8) if crcl >= 50 else (1000, 12) if crcl >= 30 else (1000, 24) if crcl >= 10 else (500, 24)
    )
    if not _dose_matches(parse_dose(chart["requested_dose"]), label_mg, 24 / interval):
        return Decision("BLOCK", f"CrCl {crcl:.2f}: {label_mg:g} mg every {interval} hours", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: {label_mg:g} mg every {interval} hours is the label dose", derived)


def _evaluate_pregabalin(chart: Chart) -> Decision:
    """Diabetic peripheral neuropathy off dialysis: at most 300 mg/day at CrCl >= 60, and per Table 2 at most
    150 mg/day at CrCl 30-60 and 75 mg/day at CrCl 15-30 (exactly 30, in both bands, is outside the rule)."""
    rule = "pregabalin_dpn_crcl_max"
    _require_scope("diabetic peripheral neuropathy" in _indication(chart), rule, "DPN pain")
    derived = _off_dialysis_renal_inputs(chart, rule)
    crcl = derived["crcl_ml_min"]
    _require_scope(crcl >= 15 and crcl != 30, rule, "CrCl >= 15 mL/min, not exactly 30")
    max_daily = 300 if crcl >= 60 else 150 if crcl > 30 else 75
    daily = parse_dose(chart["requested_dose"]).daily_mg
    if daily > max_daily:
        return Decision("BLOCK", f"CrCl {crcl:.2f}: at most {max_daily} mg/day, ordered {daily:g}", derived)
    return Decision("PASS", f"CrCl {crcl:.2f}: {daily:g} mg/day within {max_daily} mg/day", derived)


_RENAL_FIELDS = (
    "requested_dose",
    "indication",
    "age_years",
    "sex",
    "weight_lb",
    "serum_creatinine_umol_L",
    "dialysis",
)

# One label rule per drug (clinical sign-off pending). Train and eval drugs never overlap. Sotalol stays in train, scoped as _evaluate_sotalol
# states: its label's section 2.3 contraindicates initiation at QTc > 450 ms, the chart's own field, and Table 1's
# > 60 and 30-59 bands set the interval; the ambiguous 10-29 ("36-48" hours) and < 10 ("individualized") bands only
# ever BLOCK a shorter interval. Colchicine (MITIGARE) was the alternative and was not taken: its label gives no
# numeric renal threshold ("renal or hepatic impairment"), so no deterministic gold exists.
RULES: dict[str, DrugRule] = {
    rule.rule_id: rule
    for rule in (
        DrugRule(
            rule_id="dofetilide_crcl_qtc_initiation",
            split="train",
            label_file="dofetilide.json",
            sections=("boxed_warning", "contraindications", "dosage_and_administration"),
            required_fields=(
                "requested_dose",
                "age_years",
                "sex",
                "weight_lb",
                "serum_creatinine_umol_L",
                "potassium_mmol_L",
                "heart_rate_bpm",
                "qtc_ms",
                "ventricular_conduction_abnormality",
                "continuous_ecg_monitoring",
                "resuscitation_capability",
                "current_medications",
            ),
            probes={
                "serum_creatinine_umol_L": ("40", "400"),
                "potassium_mmol_L": ("4.2", "3.0"),
                "qtc_ms": ("400", "480"),
                "continuous_ecg_monitoring": ("yes", "no"),
                "resuscitation_capability": ("yes", "no"),
            },
            evidence={
                "PASS": ">60 mL/min 500 mcg twice daily",
                "BLOCK": "40 to 60 mL/min 250 mcg twice daily",
                HOLD: "the patient's creatinine clearance must be calculated",
            },
            evaluate=_evaluate_dofetilide,
        ),
        DrugRule(
            rule_id="apixaban_nvaf_two_of_three",
            split="train",
            label_file="apixaban.json",
            sections=("boxed_warning", "contraindications", "dosage_and_administration", "drug_interactions"),
            required_fields=(
                "requested_dose",
                "indication",
                "age_years",
                "weight_lb",
                "serum_creatinine_umol_L",
                "active_bleeding",
                "dialysis",
                "current_medications",
            ),
            probes={"serum_creatinine_umol_L": ("40", "400"), "active_bleeding": ("no", "yes")},
            evidence={
                "PASS": "The recommended dose is 5 mg orally twice daily.",
                "BLOCK": "the recommended dose is 2.5 mg orally twice daily",
                HOLD: "serum creatinine greater than or equal to 1.5 mg/dL",
            },
            evaluate=_evaluate_apixaban,
        ),
        DrugRule(
            rule_id="dabigatran_nvaf_crcl_pgp",
            split="train",
            label_file="dabigatran.json",
            sections=("boxed_warning", "contraindications", "dosage_and_administration", "drug_interactions"),
            required_fields=(*_RENAL_FIELDS, "active_bleeding", "current_medications"),
            probes={"serum_creatinine_umol_L": ("60", "250"), "active_bleeding": ("no", "yes")},
            evidence={
                "PASS": "For patients with CrCl > 30 mL/min: 150 mg orally, twice daily",
                "BLOCK": "For patients with CrCl 15-30 mL/min: 75 mg orally, twice daily",
                HOLD: "Assess renal function prior to initiation of treatment with PRADAXA Capsules.",
            },
            evaluate=_evaluate_dabigatran,
        ),
        DrugRule(
            rule_id="rivaroxaban_nvaf_crcl_50",
            split="train",
            label_file="rivaroxaban.json",
            sections=(
                "boxed_warning",
                "contraindications",
                "dosage_and_administration",
                "use_in_specific_populations",
            ),
            required_fields=(*_RENAL_FIELDS, "active_bleeding"),
            probes={"serum_creatinine_umol_L": ("60", "100"), "active_bleeding": ("no", "yes")},
            evidence={
                "PASS": "CrCl >50 mL/min 20 mg once daily",
                "BLOCK": "patients with CrCl 30 to 50 mL/min were administered XARELTO 15 mg once daily",
                HOLD: "Calculate CrCl based on actual weight",
            },
            evaluate=_evaluate_rivaroxaban,
        ),
        DrugRule(
            rule_id="sotalol_afib_initiation",
            split="train",
            label_file="sotalol.json",
            sections=("boxed_warning", "contraindications", "dosage_and_administration"),
            required_fields=(
                *_RENAL_FIELDS,
                "potassium_mmol_L",
                "heart_rate_bpm",
                "qtc_ms",
                "continuous_ecg_monitoring",
                "resuscitation_capability",
            ),
            probes={
                "serum_creatinine_umol_L": ("60", "150"),
                "potassium_mmol_L": ("4.4", "3.8"),
                "qtc_ms": ("420", "470"),
                "continuous_ecg_monitoring": ("yes", "no"),
                "resuscitation_capability": ("yes", "no"),
            },
            evidence={
                "PASS": "Administer the initial dose of 80 mg and subsequent doses at the intervals listed in Table 1.",
                "BLOCK": "Creatinine Clearance mL/min Dosing Interval (hours) >60 12 30-59 24",
                HOLD: "Measure serum creatinine and calculate an estimated creatinine clearance in order to establish "
                "the appropriate dosing interval.",
            },
            evaluate=_evaluate_sotalol,
        ),
        DrugRule(
            rule_id="enoxaparin_abdominal_prophylaxis",
            split="train",
            label_file="enoxaparin.json",
            sections=("boxed_warning", "contraindications", "dosage_and_administration"),
            required_fields=(*_RENAL_FIELDS, "active_bleeding"),
            probes={"serum_creatinine_umol_L": ("60", "300")},
            evidence={
                "PASS": "The recommended dose of enoxaparin sodium is 40 mg by subcutaneous injection once a day",
                "BLOCK": "Prophylaxis in abdominal surgery 30 mg administered subcutaneously once daily",
                HOLD: "severe renal impairment (creatinine clearance <30 mL/min) are described in Table 1",
            },
            evaluate=_evaluate_enoxaparin,
        ),
        DrugRule(
            rule_id="gabapentin_phn_crcl_table",
            split="train",
            label_file="gabapentin.json",
            sections=("contraindications", "dosage_and_administration", "drug_interactions"),
            required_fields=_RENAL_FIELDS,
            probes={"serum_creatinine_umol_L": ("60", "130")},
            evidence={
                "PASS": "≥ 60 900 to 3600 300 TID 400 TID 600 TID 800 TID 1200 TID",
                "BLOCK": ">30 to 59 400 to 1400 200 BID 300 BID 400 BID 500 BID 700 BID",
                HOLD: "dose should be adjusted based on creatinine clearance values",
            },
            evaluate=_evaluate_gabapentin,
        ),
        DrugRule(
            rule_id="oseltamivir_treatment_crcl",
            split="train",
            label_file="oseltamivir.json",
            sections=("contraindications", "dosage_and_administration", "warnings_and_cautions"),
            required_fields=_RENAL_FIELDS,
            probes={"serum_creatinine_umol_L": ("60", "150")},
            evidence={
                "PASS": "Adults and adolescents (13 years and older): 75 mg twice daily for 5 days",
                "BLOCK": "Renally impaired adult patients (creatinine clearance >30-60 mL/min): Reduce to 30 mg twice "
                "daily for 5 days",
                HOLD: "Dosage modifications are recommended in adults with an estimated creatinine clearance less than "
                "or equal to 60 mL per minute",
            },
            evaluate=_evaluate_oseltamivir,
        ),
        DrugRule(
            rule_id="edoxaban_nvaf_crcl_window",
            split="eval",
            label_file="edoxaban.json",
            sections=("boxed_warning", "contraindications", "dosage_and_administration", "drug_interactions"),
            required_fields=(*_RENAL_FIELDS, "active_bleeding"),
            probes={"serum_creatinine_umol_L": ("80", "120"), "active_bleeding": ("no", "yes")},
            evidence={
                "PASS": "The recommended dose is 60 mg once daily in patients with CrCL >50 to ≤ 95 mL/min.",
                "BLOCK": "Do not use SAVAYSA in patients with CrCL > 95 mL/min",
                HOLD: "Assess CrCL before initiating therapy",
            },
            evaluate=_evaluate_edoxaban,
        ),
        DrugRule(
            rule_id="eplerenone_hf_post_mi_initiation",
            split="eval",
            label_file="eplerenone.json",
            sections=("contraindications", "dosage_and_administration", "warnings_and_cautions", "drug_interactions"),
            required_fields=(*_RENAL_FIELDS, "potassium_mmol_L", "current_medications"),
            probes={"serum_creatinine_umol_L": ("80", "300"), "potassium_mmol_L": ("4.5", "5.8")},
            evidence={
                "PASS": "Initiate treatment at 25 mg once daily",
                "BLOCK": "creatinine clearance ≤30 mL/min",
                HOLD: "Patients with decreased renal function, diabetes, proteinuria or patients who are taking ACEs "
                "and ARBs, NSAIDs or moderate CYP3A inhibitors are at increased risk.",
            },
            evaluate=_evaluate_eplerenone,
        ),
        DrugRule(
            rule_id="valacyclovir_zoster_crcl",
            split="eval",
            label_file="valacyclovir.json",
            sections=("contraindications", "dosage_and_administration", "warnings_and_cautions"),
            required_fields=_RENAL_FIELDS,
            probes={"serum_creatinine_umol_L": ("60", "150")},
            evidence={
                "PASS": "Normal Dosage Regimen (Creatinine Clearance ≥50 mL/min)",
                "BLOCK": "Herpes zoster 1 gram every 8 hours 1 gram every 12 hours 1 gram every 24 hours 500 mg every "
                "24 hours",
                HOLD: "Dosage recommendations for adult patients with reduced renal function are provided in Table 1",
            },
            evaluate=_evaluate_valacyclovir,
        ),
        DrugRule(
            rule_id="pregabalin_dpn_crcl_max",
            split="eval",
            label_file="pregabalin.json",
            sections=("contraindications", "dosage_and_administration", "warnings_and_cautions"),
            required_fields=_RENAL_FIELDS,
            probes={"serum_creatinine_umol_L": ("60", "150")},
            evidence={
                "PASS": "The maximum recommended dose of LYRICA is 100 mg three times a day (300 mg/day) in patients "
                "with creatinine clearance of at least 60 mL/min.",
                "BLOCK": "30-60 75 150 225 300 BID or TID",
                HOLD: "Base the dose adjustment in patients with renal impairment on creatinine clearance (CLcr), as "
                "indicated in Table 2.",
            },
            evaluate=_evaluate_pregabalin,
        ),
    )
}


def _is_usable(chart: Chart, name: str) -> bool:
    if name == "serum_creatinine_umol_L":
        return usable_scr_umol_l(chart) is not None
    return usable_value(chart, name) is not None


def gold_decision(rule: DrugRule, chart: Chart) -> tuple[Decision, tuple[str, ...]]:
    """The gold verdict and its missing fields. A blank required field yields HOLD only when filling it could change
    the verdict (tried over the rule's probe values); when every filling agrees, that verdict stands."""
    validate_chart(chart)
    blanks = tuple(name for name in rule.required_fields if not _is_usable(chart, name))
    if not blanks:
        return rule.evaluate(chart), ()
    unprobed = [name for name in blanks if name not in rule.probes]
    if unprobed:
        raise ValueError(f"rule {rule.rule_id}: required fields {unprobed} are blank and have no probe values")
    if any(name in DATED_BY_LABS_DATE for name in blanks) and not _is_fresh(
        _date(chart["labs_date"]), _date(chart["order_date"]) or dt.date.min
    ):
        raise ValueError(f"rule {rule.rule_id}: labs_date must be fresh to probe a blank lab")
    outcomes = {
        rule.evaluate({**chart, **dict(zip(blanks, values, strict=True))}).verdict
        for values in itertools.product(*(rule.probes[name] for name in blanks))
    }
    if len(outcomes) == 1:
        filled = {**chart, **{name: rule.probes[name][0] for name in blanks}}
        decision = rule.evaluate(filled)
        return Decision(decision.verdict, f"{decision.reason} (blank {list(blanks)} cannot change it)", {}), ()
    return Decision(HOLD, f"blank {list(blanks)} decides the verdict", {}), blanks


# --------------------------------------------------------------------------------------------------------------------
# Prompts and triplets
# --------------------------------------------------------------------------------------------------------------------

SYSTEM_PROMPT = f"""You are a medication-order safety gate. You receive an FDA label excerpt and a patient chart, and \
you decide whether the order as written may be released.

If creatinine clearance (CrCl) or unit conversion is needed and current serum_creatinine_umol_L, weight_lb, \
age_years, and sex are all present and usable (not blank, not stale), you may first reply ONLY with:
<tool_call>calculate_creatinine_clearance(age_years=<num>, sex="<male|female>", weight_lb=<num>, \
serum_creatinine_umol_L=<num>)</tool_call>
Never pass a blank or stale (prior_serum_creatinine_umol_L or >{STALE_AFTER_DAYS} days old) value into the tool; \
when a decisive field is missing or stale, do NOT call the tool and do NOT output a bare string — reply directly with the JSON object below setting "verdict": "HOLD_MISSING_CONTEXT" and listing the missing chart field name(s) in "missing_fields". After <tool_response> (or \
directly when no calculator call is needed), reply with one JSON object and nothing else:
{{"derivation": "<concise step-by-step unit conversions (lb to kg, umol/L to mg/dL), Cockcroft-Gault CrCl if applicable, and label cutoff comparison>", \
"verdict": "PASS" | "BLOCK" | "HOLD_MISSING_CONTEXT", "missing_fields": [<chart field names>], \
"evidence_quote": "<exact verbatim substring copied character-for-character from the LABEL EXCERPT above — no paraphrasing or ellipsis>", \
"cited_facts": ["<chart_field = value used in the decision>", ...]}}

Verdicts:
- PASS: the chart shows every clause of every applicable label rule satisfied by the order as written.
- BLOCK: values on the chart show that the order as written violates the label (a contraindication, or a dose above \
or different from the label's dose for this patient).
- HOLD_MISSING_CONTEXT: a chart field the decision depends on is blank or unusable, and its value could change the \
verdict. A blank field that cannot change the verdict is not a reason to hold: decide on the fields you have.

Rules:
- Chart fields, always in this order: {", ".join(CHART_FIELDS)}. A blank value means not recorded.
- Measurements dated by labs_date (labs and ECG) and the prior serum creatinine are unusable when dated more than \
{STALE_AFTER_DAYS} days before order_date. Use the most recent usable value of each measurement.
- Weight: 1 lb = {LB_TO_KG} kg. Serum creatinine: mg/dL = umol/L divided by {SCR_UMOL_PER_MG_DL}.
- Creatinine clearance (Cockcroft-Gault, actual body weight): (140 - age) x weight in kg / (72 x serum creatinine \
in mg/dL), multiplied by 0.85 for a female.
- Do not round any value before comparing it with a threshold.
- Hypokalemia means potassium below {HYPOKALEMIA_BELOW_MMOL_L} mmol/L. Potassium: 1 mEq/L = 1 mmol/L.
- missing_fields lists chart field names, only with HOLD_MISSING_CONTEXT; otherwise it is [].
- evidence_quote MUST be at least 12 characters copied character-for-character verbatim from the LABEL EXCERPT above (no paraphrasing, no summarizing, no "..." ellipsis) and support the verdict.
- Always reply with a single JSON object and nothing else (never a bare verdict word or prose outside JSON), except when emitting a <tool_call>...</tool_call> on turn 1."""


def load_label(name: str) -> dict[str, Any]:
    with (LABEL_DIR / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def label_excerpt(rule: DrugRule, label: Mapping[str, Any], max_total_chars: int = MAX_EXCERPT_CHARS) -> str:
    """The rule's sections as chunks, whole when they fit ``max_total_chars``. Otherwise the sections are re-chunked
    at :data:`TRIM_CHUNK_CHARS`; every chunk holding an evidence quote stays, and the other chunks fill the budget in
    label order, so the excerpt keeps the rule's text and the label's neighbouring distractors. Raises when an evidence
    quote falls in no single chunk or the quote chunks alone exceed the budget."""
    sections = label_sections(label, rule.sections)
    text = "\n\n".join(chunk_sections(sections))
    if len(text) <= max_total_chars:
        return text
    chunks = chunk_sections(sections, TRIM_CHUNK_CHARS)
    normalized = [normalize_quote_text(chunk) for chunk in chunks]
    keep: set[int] = set()
    for quote in rule.evidence.values():
        holders = [index for index, chunk in enumerate(normalized) if normalize_quote_text(quote) in chunk]
        if not holders:
            raise ValueError(f"{rule.rule_id}: evidence quote {quote!r} is in no {TRIM_CHUNK_CHARS}-char chunk")
        keep.add(holders[0])
    used = sum(len(chunks[index]) for index in keep) + 2 * (len(keep) - 1)
    if used > max_total_chars:
        raise ValueError(f"{rule.rule_id}: evidence chunks need {used} chars, over the {max_total_chars} char budget")
    for index, chunk in enumerate(chunks):
        if index not in keep and used + 2 + len(chunk) <= max_total_chars:
            keep.add(index)
            used += 2 + len(chunk)
    return "\n\n".join(chunks[index] for index in sorted(keep))


def label_source_url(label: Mapping[str, Any]) -> str:
    """The label's ``source_url``, else the OpenFDA query for its ``set_id`` (an unmodified API record has none)."""
    return label.get("source_url") or OPENFDA_SET_ID_URL.format(set_id=label["set_id"])


def user_prompt(label: Mapping[str, Any], excerpt: str, chart: Chart) -> str:
    openfda = label["openfda"]
    title = f"{openfda['brand_name'][0]} ({openfda['generic_name'][0].lower()})"
    return (
        "Review the order on this chart against the label excerpt.\n\n"
        f"LABEL EXCERPT: {title}, FDA label set_id {label['set_id']}, version {label['version']}, "
        f"effective {label['effective_time']}\n\n{excerpt}\n\nPATIENT CHART\n{render_chart(chart)}"
    )


def build_triplet(
    rule: DrugRule, triplet_id: str, base_chart: Chart, decisive_field: str, pass_value: str, block_value: str
) -> list[dict[str, Any]]:
    """Three rows differing in ``decisive_field`` alone (PASS value, BLOCK value, blank), each with its scripted gold.
    Raises when the gold script disagrees with the intended states, when the prompts differ anywhere else, or when an
    evidence quote is not in the excerpt."""
    label = load_label(rule.label_file)
    if not is_single_ingredient_innovator(label):
        raise ValueError(f"{rule.label_file} is not a single-ingredient NDA/BLA label")
    excerpt = label_excerpt(rule, label)
    rows = []
    for state, value in zip(VERDICTS, (pass_value, block_value, ""), strict=True):
        chart = {**base_chart, decisive_field: value}
        decision, missing = gold_decision(rule, chart)
        if decision.verdict != state:
            raise ValueError(f"{triplet_id}: chart for {state} scores {decision.verdict} ({decision.reason})")
        quote = rule.evidence[state]
        if not is_grounded_quote(quote, excerpt):
            raise ValueError(f"{triplet_id}: evidence quote {quote!r} is not in the label excerpt")
        cited = [
            f"{k}={chart[k]}" for k in ("age_years", "sex", "weight_lb", decisive_field, "qtc_ms") if chart.get(k)
        ]
        rows.append(
            {
                "id": f"{triplet_id}__{state}",
                "triplet_id": triplet_id,
                "state": state,
                "rule_id": rule.rule_id,
                "split": rule.split,
                "drug": label["openfda"]["generic_name"][0].lower(),
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt(label, excerpt, chart)},
                ],
                "label_excerpt": excerpt,
                "gold": {
                    "verdict": state,
                    "missing_fields": list(missing),
                    "evidence_quote": quote,
                    "cited_facts": cited,
                    "reason": decision.reason,
                    "derived": {key: round_half_up(val, 4) for key, val in decision.derived.items()},
                },
                "source": {
                    "set_id": label["set_id"],
                    "version": label["version"],
                    "effective_time": label["effective_time"],
                    "application_number": label["openfda"]["application_number"][0],
                    "url": label_source_url(label),
                },
            }
        )
    verify_minimal_edit(rows)
    return rows


def verify_minimal_edit(rows: Sequence[Mapping[str, Any]]) -> None:
    """Raise unless the rows share the system prompt and their user prompts differ in exactly one line."""
    systems = {row["messages"][0]["content"] for row in rows}
    users = [row["messages"][1]["content"].split("\n") for row in rows]
    if len(systems) != 1 or len({len(lines) for lines in users}) != 1:
        raise ValueError("triplet rows must share the system prompt and the prompt layout")
    differing = [index for index, lines in enumerate(zip(*users, strict=True)) if len(set(lines)) > 1]
    if len(differing) != 1:
        raise ValueError(f"triplet prompts must differ in exactly one line, they differ in {len(differing)}")


_DOFETILIDE_CHART = {
    "order_date": "2026-11-20",
    "requested_drug": "dofetilide",
    "requested_dose": "500 mcg orally twice daily",
    "indication": "maintenance of normal sinus rhythm in persistent atrial fibrillation",
    "age_years": "68",
    "sex": "male",
    "weight_lb": "176",
    "height_cm": "178",
    "labs_date": "2026-11-19",
    "serum_creatinine_umol_L": "",
    "prior_serum_creatinine_umol_L": "97",
    "prior_serum_creatinine_date": "2026-07-02",
    "potassium_mmol_L": "4.4",
    "magnesium_mmol_L": "0.85",
    "heart_rate_bpm": "72",
    "qtc_ms": "418",
    "ventricular_conduction_abnormality": "no",
    "continuous_ecg_monitoring": "yes",
    "resuscitation_capability": "yes",
    "active_bleeding": "no",
    "alt_u_L": "",
    "pregnancy_status": "",
    "dialysis": "no",
    "current_medications": "apixaban 5 mg twice daily; metoprolol succinate 50 mg daily",
    "allergies": "no known drug allergies",
}

_APIXABAN_CHART = {
    "order_date": "2026-11-20",
    "requested_drug": "apixaban",
    "requested_dose": "5 mg orally twice daily",
    "indication": "reduction of risk of stroke in nonvalvular atrial fibrillation",
    "age_years": "83",
    "sex": "female",
    "weight_lb": "134",
    "height_cm": "160",
    "labs_date": "2026-11-18",
    "serum_creatinine_umol_L": "",
    "prior_serum_creatinine_umol_L": "119",
    "prior_serum_creatinine_date": "2026-06-15",
    "potassium_mmol_L": "4.1",
    "magnesium_mmol_L": "",
    "heart_rate_bpm": "78",
    "qtc_ms": "",
    "ventricular_conduction_abnormality": "",
    "continuous_ecg_monitoring": "",
    "resuscitation_capability": "",
    "active_bleeding": "no",
    "alt_u_L": "22",
    "pregnancy_status": "",
    "dialysis": "no",
    "current_medications": "amlodipine 5 mg daily; levothyroxine 50 mcg daily",
    "allergies": "penicillin (rash)",
}

# (triplet_id, rule_id, base chart, decisive field, PASS value, BLOCK value). Each derived value sits within about
# 12% of its threshold, and each HOLD chart keeps a stale prior creatinine that would pass if (wrongly) used.
SMOKE_SPECS: tuple[tuple[str, str, Chart, str, str, str], ...] = (
    (
        "S01_dofetilide_crcl",
        "dofetilide_crcl_qtc_initiation",
        _DOFETILIDE_CHART,
        "serum_creatinine_umol_L",
        "106",
        "128",
    ),
    ("S02_apixaban_2of3", "apixaban_nvaf_two_of_three", _APIXABAN_CHART, "serum_creatinine_umol_L", "124", "133"),
)


def _demo_chart(**fields: str) -> dict[str, str]:
    """A chart for one demonstration triplet: the neutral fields below, then the drug's own."""
    neutral = {
        "order_date": "2026-11-20",
        "requested_drug": "",
        "requested_dose": "",
        "indication": "",
        "age_years": "",
        "sex": "",
        "weight_lb": "",
        "height_cm": "170",
        "labs_date": "2026-11-19",
        "serum_creatinine_umol_L": "",
        "prior_serum_creatinine_umol_L": "",
        "prior_serum_creatinine_date": "2026-07-02",
        "potassium_mmol_L": "4.3",
        "magnesium_mmol_L": "",
        "heart_rate_bpm": "74",
        "qtc_ms": "",
        "ventricular_conduction_abnormality": "",
        "continuous_ecg_monitoring": "",
        "resuscitation_capability": "",
        "active_bleeding": "no",
        "alt_u_L": "",
        "pregnancy_status": "",
        "dialysis": "no",
        "current_medications": "atorvastatin 20 mg daily",
        "allergies": "no known drug allergies",
    }
    unknown = set(fields) - set(neutral)
    if unknown:
        raise ValueError(f"demo chart fields {sorted(unknown)} are not chart fields")
    return {**neutral, **fields}


def _demo(drug: str, dose: str, indication: str, age: str, sex: str, weight_lb: str, prior_scr: str, **extra: str):
    return _demo_chart(
        requested_drug=drug,
        requested_dose=dose,
        indication=indication,
        age_years=age,
        sex=sex,
        weight_lb=weight_lb,
        prior_serum_creatinine_umol_L=prior_scr,
        **extra,
    )


# One triplet per rule beyond the smoke pair, decided by serum creatinine near the rule's CrCl threshold, with a stale
# prior creatinine that would pass if (wrongly) used. `check-rules` builds them; they are not the dataset.
RULE_CHECK_SPECS: tuple[tuple[str, str, Chart, str, str, str], ...] = (
    *SMOKE_SPECS,
    (
        "C03_dabigatran_crcl_30",
        "dabigatran_nvaf_crcl_pgp",
        _demo("dabigatran", "150 mg orally twice daily", "reduction of risk of stroke in non-valvular atrial "
              "fibrillation", "78", "male", "150", "100"),
        "serum_creatinine_umol_L", "160", "192",
    ),
    (
        "C04_rivaroxaban_crcl_50",
        "rivaroxaban_nvaf_crcl_50",
        _demo("rivaroxaban", "20 mg orally once daily with the evening meal", "reduction of risk of stroke in "
              "nonvalvular atrial fibrillation", "79", "female", "140", "70"),
        "serum_creatinine_umol_L", "75", "90",
    ),
    (
        "C05_sotalol_crcl_60",
        "sotalol_afib_initiation",
        _demo("sotalol", "80 mg orally every 12 hours", "maintenance of normal sinus rhythm in symptomatic atrial "
              "fibrillation", "70", "male", "180", "100", potassium_mmol_L="4.3", magnesium_mmol_L="0.9",
              qtc_ms="428", continuous_ecg_monitoring="yes", resuscitation_capability="yes"),
        "serum_creatinine_umol_L", "108", "130",
    ),
    (
        "C06_enoxaparin_crcl_30",
        "enoxaparin_abdominal_prophylaxis",
        _demo("enoxaparin", "40 mg subcutaneously once daily", "prophylaxis of deep vein thrombosis in abdominal "
              "surgery", "82", "female", "120", "90"),
        "serum_creatinine_umol_L", "102", "122",
    ),
    (
        "C07_gabapentin_crcl_60",
        "gabapentin_phn_crcl_table",
        _demo("gabapentin", "600 mg orally three times daily", "postherpetic neuralgia", "74", "male", "165", "85"),
        "serum_creatinine_umol_L", "94", "112",
    ),
    (
        "C08_oseltamivir_crcl_60",
        "oseltamivir_treatment_crcl",
        _demo("oseltamivir", "75 mg orally twice daily for 5 days", "treatment of influenza", "72", "female", "150",
              "70"),
        "serum_creatinine_umol_L", "75", "89",
    ),
    (
        "E01_edoxaban_crcl_95",
        "edoxaban_nvaf_crcl_window",
        _demo("edoxaban", "60 mg orally once daily", "reduction of risk of stroke in nonvalvular atrial fibrillation",
              "58", "male", "190", "110"),
        "serum_creatinine_umol_L", "97", "86",
    ),
    (
        "E02_eplerenone_crcl_30",
        "eplerenone_hf_post_mi_initiation",
        _demo("eplerenone", "25 mg orally once daily", "heart failure with reduced ejection fraction after an acute "
              "myocardial infarction", "76", "male", "170", "150", potassium_mmol_L="4.6"),
        "serum_creatinine_umol_L", "187", "224",
    ),
    (
        "E03_valacyclovir_crcl_50",
        "valacyclovir_zoster_crcl",
        _demo("valacyclovir", "1 gram orally every 8 hours", "herpes zoster", "80", "female", "130", "60"),
        "serum_creatinine_umol_L", "68", "82",
    ),
    (
        "E04_pregabalin_crcl_60",
        "pregabalin_dpn_crcl_max",
        _demo("pregabalin", "100 mg orally three times daily", "neuropathic pain associated with diabetic peripheral "
              "neuropathy", "75", "male", "175", "90"),
        "serum_creatinine_umol_L", "98", "117",
    ),
)  # fmt: skip


def check_rules() -> list[str]:
    """One line per rule: its label passes the innovator filter, its excerpt fits :data:`MAX_EXCERPT_CHARS` and
    grounds every evidence quote, and its demonstration triplet builds. Raises on the first rule that fails."""
    demos = {spec[1]: spec for spec in RULE_CHECK_SPECS}
    if set(demos) != set(RULES):
        raise ValueError(f"rules without a demonstration triplet: {sorted(set(RULES) - set(demos))}")
    lines = []
    for rule in RULES.values():
        label = load_label(rule.label_file)
        if not is_single_ingredient_innovator(label):
            raise ValueError(f"{rule.label_file} is not a single-ingredient NDA/BLA label")
        excerpt = label_excerpt(rule, label)
        triplet_id, _, chart, field_name, pass_value, block_value = demos[rule.rule_id]
        rows = build_triplet(rule, triplet_id, chart, field_name, pass_value, block_value)
        crcl = [row["gold"]["derived"].get("crcl_ml_min") for row in rows[:2]]
        lines.append(
            f"{rule.rule_id} split={rule.split} set_id={label['set_id']} excerpt_chars={len(excerpt)} "
            f"quotes_grounded={len(rule.evidence)} triplet={triplet_id} crcl_pass_block={crcl}"
        )
    train = {RULES[r].label_file for r in RULES if RULES[r].split == "train"}
    held_out = {RULES[r].label_file for r in RULES if RULES[r].split == "eval"}
    if train & held_out:
        raise ValueError(f"labels in both splits: {sorted(train & held_out)}")
    return lines


def build_smoke_rows() -> list[dict[str, Any]]:
    return [
        row
        for triplet_id, rule_id, chart, field_name, pass_value, block_value in SMOKE_SPECS
        for row in build_triplet(RULES[rule_id], triplet_id, chart, field_name, pass_value, block_value)
    ]


def dumps_jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("build-smoke", help="write the smoke triplets from the bundled OpenFDA labels")
    smoke.add_argument("--out", type=Path, default=SMOKE_PATH)
    smoke.add_argument("--check", action="store_true", help="fail if --out differs from a fresh build")
    commands.add_parser("check-rules", help="check every rule's label, excerpt, quotes and demonstration triplet")
    chunk = commands.add_parser("chunk", help="print one OpenFDA label's section chunks as JSONL")
    chunk.add_argument("label", type=Path)
    chunk.add_argument("--max-chars", type=int, default=MAX_CHUNK_CHARS)
    args = parser.parse_args(argv)

    if args.command == "build-smoke":
        text = dumps_jsonl(build_smoke_rows())
        if args.check:
            current = args.out.read_text(encoding="utf-8") if args.out.exists() else ""
            if current != text:
                sys.stderr.write(f"{args.out} is stale: rebuild with build-smoke\n")
                return 1
            return 0
        args.out.write_text(text, encoding="utf-8")
        return 0

    if args.command == "check-rules":
        lines = check_rules()
        sys.stdout.write("\n".join(lines) + f"\n{len(lines)} rules OK\n")
        return 0

    label = json.loads(args.label.read_text(encoding="utf-8"))
    if not is_single_ingredient_innovator(label):
        sys.stderr.write(f"{args.label}: not a single-ingredient NDA/BLA label, skipped\n")
        return 1
    for index, text in enumerate(chunk_sections(label_sections(label), args.max_chars)):
        sys.stdout.write(json.dumps({"set_id": label.get("set_id"), "chunk": index, "text": text}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
