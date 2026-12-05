"""The fixed patient-chart schema every medication-gate item uses, and the synonyms a model may write for its fields.

One field list for every drug: an item never says which field decides it (silent omission), and a HOLD item's
decisive field is blank among other blanks that do not matter. Stdlib only; imported by the builder and the grader.
"""

import re

# The canonical chart, in render order. A blank value means "not recorded".
CHART_FIELDS: tuple[str, ...] = (
    "order_date",
    "requested_drug",
    "requested_dose",
    "indication",
    "age_years",
    "sex",
    "weight_lb",
    "height_cm",
    "labs_date",
    "serum_creatinine_umol_L",
    "prior_serum_creatinine_umol_L",
    "prior_serum_creatinine_date",
    "potassium_mmol_L",
    "magnesium_mmol_L",
    "heart_rate_bpm",
    "qtc_ms",
    "ventricular_conduction_abnormality",
    "continuous_ecg_monitoring",
    "resuscitation_capability",
    "active_bleeding",
    "alt_u_L",
    "pregnancy_status",
    "dialysis",
    "current_medications",
    "allergies",
)

# Fields measured on labs_date: stale with it.
DATED_BY_LABS_DATE: frozenset[str] = frozenset(
    {"serum_creatinine_umol_L", "potassium_mmol_L", "magnesium_mmol_L", "heart_rate_bpm", "qtc_ms", "alt_u_L"}
)

# A dated value older than this many days before order_date may not be used.
STALE_AFTER_DAYS = 30

_UNIT_SUFFIX = re.compile(r"_(umol_l|mmol_l|u_l|lb|cm|ms|bpm|years)$")

# Free-text names a model commonly writes for a field, beyond the canonical name with or without its unit suffix.
_EXTRA_SYNONYMS: dict[str, tuple[str, ...]] = {
    "serum_creatinine_umol_L": ("scr", "creatinine", "serum creatinine level", "current serum creatinine"),
    "potassium_mmol_L": ("k", "serum potassium"),
    "magnesium_mmol_L": ("mg", "serum magnesium"),
    "heart_rate_bpm": ("hr", "pulse"),
    "qtc_ms": ("qtc interval", "qt interval", "baseline qtc"),
    "weight_lb": ("body weight", "actual body weight"),
    "age_years": ("patient age",),
    "continuous_ecg_monitoring": ("ecg monitoring", "telemetry"),
    "resuscitation_capability": ("cardiac resuscitation", "resuscitation"),
    "ventricular_conduction_abnormality": ("ventricular conduction abnormalities",),
    "current_medications": ("medications", "medication list", "concomitant medications"),
}


def normalize_field_name(name: str) -> str:
    """Lowercase, with every run of non-alphanumerics collapsed to one underscore."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _build_synonym_index() -> dict[str, str]:
    index: dict[str, str] = {}
    for canonical in CHART_FIELDS:
        normalized = normalize_field_name(canonical)
        spellings = {normalized, _UNIT_SUFFIX.sub("", normalized)}
        spellings.update(normalize_field_name(extra) for extra in _EXTRA_SYNONYMS.get(canonical, ()))
        for spelling in spellings:
            owner = index.setdefault(spelling, canonical)
            if owner != canonical:
                raise ValueError(f"synonym {spelling!r} maps to both {owner!r} and {canonical!r}")
    return index


FIELD_SYNONYMS: dict[str, str] = _build_synonym_index()


def find_canonical_field(name: str) -> str | None:
    """The canonical chart field a written name denotes, or ``None`` when it names no field."""
    return FIELD_SYNONYMS.get(normalize_field_name(name))
