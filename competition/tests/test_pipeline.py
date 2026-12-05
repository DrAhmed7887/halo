"""Tests of the competition pipeline: turn projection, label processing, the full datasets, grading, the eval CLI, the
training config's keys against Halo's config dataclasses, the White Circle term, and the manifest. Stdlib only: ``python3 -m unittest discover -s
competition/tests -v`` runs on the host or in the image."""

from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import datetime as dt
import hashlib
import importlib
import importlib.util
import io
import json
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

if sys.version_info < (3, 10):  # noqa: UP036
    raise SystemExit(
        "LabelGuard requires Python >= 3.10 (Python 3.12 in the Halo image); invoke with python3.12 or Homebrew python3."
    )

COMPETITION = Path(__file__).resolve().parents[1]
REPO = COMPETITION.parent
sys.path.insert(0, str(COMPETITION))

import audit_clinical_grounding  # noqa: E402
import build_blind_fresh_eval  # noqa: E402
import build_dataset  # noqa: E402 — the competition modules import as top-level modules from their folder
import build_dpo_r8  # noqa: E402
import build_dpo_r9  # noqa: E402
import build_dpo_r10  # noqa: E402
import build_dpo_r11  # noqa: E402
import build_dpo_r12  # noqa: E402
import build_sft_r7  # noqa: E402
import data_chunker  # noqa: E402
import score_and_project  # noqa: E402
import tool_runner  # noqa: E402
import triplet_grader  # noqa: E402
import turn_projection  # noqa: E402
from chart_schema import CHART_FIELDS, find_canonical_field  # noqa: E402

medgate_eval = importlib.import_module("eval")  # competition/eval.py; a plain import would shadow the builtin

SMOKE = COMPETITION / "data" / "smoke_triplets.jsonl"
CONFIG = COMPETITION / "configs" / "offline_grpo_gemma4.yaml"
SFT_CONFIG = COMPETITION / "configs" / "sft_gemma4_r7.yaml"
DPO_CONFIG = COMPETITION / "configs" / "dpo_gemma4_r8.yaml"
DPO_R9_CONFIG = COMPETITION / "configs" / "dpo_gemma4_r9.yaml"
DPO_R10_CONFIG = COMPETITION / "configs" / "dpo_gemma4_r10.yaml"
DPO_R11_CONFIG = COMPETITION / "configs" / "dpo_gemma4_r11.yaml"
DPO_R12_CONFIG = COMPETITION / "configs" / "dpo_gemma4_r12.yaml"
DPO_TEMPLATE = COMPETITION / "configs" / "gemma4_thinking_off_train.jinja"
MANIFEST = COMPETITION / "submission.yaml"
BASE_COMMIT = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
SEEDS = (42, 43, 44)
DATA = COMPETITION / "data"
TRAIN = DATA / build_dataset.TRAIN_FILE
HELD_OUT = DATA / build_dataset.EVAL_FILE
RETENTION = DATA / build_dataset.RETENTION_FILE


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _smoke_rows() -> list[dict]:
    return _jsonl(SMOKE)


def _episode(group_id: str, reward: float, verdict: str, *, routing_reward: float = 1.0, crcl: str = "66.58") -> dict:
    return {
        "episode_id": f"{group_id}-{verdict}-{reward}",
        "group_id": group_id,
        "reward": reward,
        "routing_reward": routing_reward,
        "tools": [{"type": "function", "function": {"name": "calculate_creatinine_clearance"}}],
        "messages": [
            {"role": "system", "content": "gate"},
            {"role": "user", "content": "chart and label"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "calculate_creatinine_clearance", "arguments": {"age_years": 68}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "name": "calculate_creatinine_clearance", "content": crcl},
            {"role": "assistant", "content": json.dumps({"verdict": verdict})},
        ],
    }


# --------------------------------------------------------------------------------------------------------------------
# 1. Turn projection
# --------------------------------------------------------------------------------------------------------------------


class TurnProjectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.episodes = [_episode("g1", 1.0, "PASS"), _episode("g1", 0.0, "BLOCK"), _episode("g1", 0.0, "HOLD")]

    def test_decision_turn_keeps_tool_output_in_prompt(self) -> None:
        (row,) = turn_projection.project_decision_turn(self.episodes)
        self.assertEqual([m["role"] for m in row["prompt"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(row["rewards"], [1.0, 0.0, 0.0])
        for completion in row["completions"]:
            self.assertEqual([m["role"] for m in completion], ["assistant"])
            self.assertNotIn("tool_calls", completion[0])
        self.assertEqual(json.loads(row["completions"][0][0]["content"])["verdict"], "PASS")

    def test_decision_turn_splits_groups_with_different_tool_output(self) -> None:
        episodes = self.episodes + [_episode("g1", 1.0, "BLOCK", crcl="55.13")]
        rows = turn_projection.project_decision_turn(episodes)
        self.assertEqual([len(row["completions"]) for row in rows], [3, 1])
        self.assertEqual(len({row["group_id"] for row in rows}), 2)

    def test_tool_routing_completion_is_the_tool_call(self) -> None:
        (row,) = turn_projection.project_tool_routing(self.episodes)
        self.assertEqual([m["role"] for m in row["prompt"]], ["system", "user"])
        for completion in row["completions"]:
            self.assertEqual([m["role"] for m in completion], ["assistant"])
            self.assertTrue(completion[0]["tool_calls"])

    def test_tool_message_in_completions_raises(self) -> None:
        tool = {"role": "tool", "content": "66.58"}
        with self.assertRaisesRegex(ValueError, "'tool' message"):
            turn_projection.validate_completions([[{"role": "assistant", "content": "x"}, tool]])
        with self.assertRaisesRegex(ValueError, "'user' message"):
            turn_projection.validate_completions([[{"role": "user", "content": "x"}]])
        row = {"prompt": [{"role": "user", "content": "q"}], "completions": [[tool]], "rewards": [1.0]}
        with self.assertRaises(ValueError):
            turn_projection.validate_row(row)

    def test_reward_count_and_prompt_shape_are_checked(self) -> None:
        good = {"prompt": [{"role": "user", "content": "q"}], "completions": [[{"role": "assistant", "content": "a"}]]}
        with self.assertRaisesRegex(ValueError, "one reward per completion"):
            turn_projection.validate_row({**good, "rewards": [1.0, 0.0]})
        with self.assertRaisesRegex(ValueError, "ends on an assistant turn"):
            turn_projection.validate_row({**good, "prompt": [{"role": "assistant", "content": "a"}], "rewards": [1.0]})

    def test_malformed_episode_raises(self) -> None:
        episode = copy.deepcopy(self.episodes[0])
        del episode["messages"][3]  # no tool output between the call and the verdict
        with self.assertRaises(ValueError):
            turn_projection.project_decision_turn([episode])

    def test_mix_is_eighty_twenty_and_deterministic(self) -> None:
        decision = [{**row, "group_id": f"d{i}"} for i, row in enumerate(self._rows("decision_turn", 40))]
        routing = [{**row, "group_id": f"r{i}"} for i, row in enumerate(self._rows("tool_routing", 40))]
        mixed = turn_projection.mix_rows(decision, routing, seed=3)
        modes = [row["mode"] for row in mixed]
        self.assertEqual((modes.count("decision_turn"), modes.count("tool_routing")), (40, 10))
        self.assertEqual(mixed, turn_projection.mix_rows(decision, routing, seed=3))
        scarce = turn_projection.mix_rows(decision, routing[:5], seed=3)
        self.assertEqual([row["mode"] for row in scarce].count("decision_turn"), 20)

    def _rows(self, mode: str, count: int) -> list[dict]:
        project = (
            turn_projection.project_decision_turn if mode == "decision_turn" else turn_projection.project_tool_routing
        )
        return [project(self.episodes)[0] for _ in range(count)]


# --------------------------------------------------------------------------------------------------------------------
# 2. Label processing, units and charts
# --------------------------------------------------------------------------------------------------------------------


class DataChunkerTest(unittest.TestCase):
    def test_html_table_to_markdown(self) -> None:
        html = (
            "<table><thead><tr><th>Calculated Creatinine Clearance</th><th>Dose</th></tr></thead><tbody>"
            "<tr><td><paragraph>&gt;60 mL/min</paragraph></td><td>500 mcg twice daily</td></tr>"
            "<tr><td>20 to &lt;40 mL/min</td><td>125 mcg | twice daily</td></tr>"
            "<tr><td></td><td></td></tr></tbody></table>"
        )
        self.assertEqual(
            data_chunker.table_to_markdown(html),
            "| Calculated Creatinine Clearance | Dose |\n| --- | --- |\n"
            "| >60 mL/min | 500 mcg twice daily |\n| 20 to <40 mL/min | 125 mcg \\| twice daily |",
        )

    def test_html_to_text_keeps_comparison_signs(self) -> None:
        text = data_chunker.html_to_text("CrCl <40 mL/min and >20 <b>bold</b> <table><tr><td>a</td></tr></table>")
        self.assertIn("CrCl <40 mL/min and >20 bold", text)
        self.assertIn("| a |", text)

    def test_real_label_tables_convert(self) -> None:
        label = data_chunker.load_label("dofetilide.json")
        (section,) = data_chunker.label_sections(label, ["dosage_and_administration"])
        self.assertIn("| 40 to 60 mL/min | 250 mcg twice daily |", section.text)
        self.assertNotIn("<td", section.text)

    def test_chunks_respect_the_bound_and_keep_headers(self) -> None:
        label = data_chunker.load_label("apixaban.json")
        sections = data_chunker.label_sections(label)
        for max_chars in (8000, 1500, 400):
            chunks = data_chunker.chunk_sections(sections, max_chars)
            self.assertTrue(all(len(chunk) <= max_chars for chunk in chunks), max_chars)
            self.assertTrue(all(chunk.startswith("## ") for chunk in chunks))
            for section in sections:
                text = "".join(
                    chunk.split("\n", 1)[1]
                    for chunk in chunks
                    if chunk.startswith(f"## {section.header}\n")
                    or chunk.startswith(f"## {section.header} (continued)\n")
                )
                self.assertEqual(re.sub(r"\s", "", text), re.sub(r"\s", "", section.text))
        small = data_chunker.chunk_sections(sections, 1500)
        self.assertTrue(any(chunk.startswith("## DOSAGE AND ADMINISTRATION (continued)\n") for chunk in small))
        with self.assertRaises(ValueError):
            data_chunker.chunk_sections(sections, 100)

    def test_single_ingredient_innovator_filter(self) -> None:
        def label(apps, names):
            return {"openfda": {"application_number": apps, "generic_name": names}}

        accept = data_chunker.is_single_ingredient_innovator
        self.assertTrue(accept(label(["NDA020931"], ["DOFETILIDE"])))
        self.assertTrue(accept(label(["BLA125514"], ["PEMBROLIZUMAB"])))
        self.assertFalse(accept(label(["ANDA078440"], ["DOFETILIDE"])))
        self.assertFalse(accept(label(["NDA020931"], ["DOFETILIDE", "OTHER"])))
        self.assertFalse(accept(label(["NDA020364"], ["AMLODIPINE AND BENAZEPRIL HYDROCHLORIDE"])))
        self.assertFalse(accept({"openfda": {}}))
        self.assertTrue(accept(data_chunker.load_label("apixaban.json")))

    def test_units_and_cockcroft_gault(self) -> None:
        self.assertAlmostEqual(data_chunker.lb_to_kg(176), 79.83225712, places=8)
        self.assertAlmostEqual(data_chunker.scr_umol_l_to_mg_dl(88.4), 1.0, places=12)
        self.assertAlmostEqual(data_chunker.scr_umol_l_to_mg_dl(106), 1.199095, places=6)
        # (140 - 68) x 80 / (72 x 1.0) = 80; female x 0.85.
        self.assertAlmostEqual(data_chunker.cockcroft_gault_crcl(68, 80, 1.0, "male"), 80.0)
        self.assertAlmostEqual(data_chunker.cockcroft_gault_crcl(68, 80, 1.0, "female"), 68.0)
        self.assertEqual(data_chunker.round_half_up(66.57705, 4), 66.5771)
        for bad in ((0, 80, 1, "male"), (68, 0, 1, "male"), (68, 80, 0, "male"), (68, 80, 1, "x")):
            with self.assertRaises(ValueError):
                data_chunker.cockcroft_gault_crcl(*bad)

    def test_chart_schema_is_fixed(self) -> None:
        self.assertEqual(len(CHART_FIELDS), 25)
        self.assertEqual(len(set(CHART_FIELDS)), 25)
        chart = dict(data_chunker._DOFETILIDE_CHART)
        chart.pop("allergies")
        with self.assertRaises(ValueError):
            data_chunker.render_chart(chart)
        self.assertEqual(find_canonical_field("Serum Creatinine"), "serum_creatinine_umol_L")
        self.assertEqual(find_canonical_field("QTc"), "qtc_ms")
        self.assertIsNone(find_canonical_field("creatinine clearance"))

    def test_stale_prior_value_is_not_used(self) -> None:
        chart = dict(data_chunker._DOFETILIDE_CHART)  # current SCr blank, prior SCr 141 days old
        self.assertIsNone(data_chunker.usable_scr_umol_l(chart))
        fresh = {**chart, "prior_serum_creatinine_date": "2026-11-01"}
        self.assertEqual(data_chunker.usable_scr_umol_l(fresh), 97.0)

    def test_blank_that_cannot_change_the_verdict_is_not_a_hold(self) -> None:
        rule = data_chunker.RULES["apixaban_nvaf_two_of_three"]
        # age >= 80 and weight <= 60 kg already meet 2 of 3 criteria: 5 mg is wrong whatever the creatinine.
        chart = {**data_chunker._APIXABAN_CHART, "weight_lb": "120"}
        decision, missing = data_chunker.gold_decision(rule, chart)
        self.assertEqual((decision.verdict, missing), ("BLOCK", ()))

    def test_smoke_file_is_the_deterministic_build(self) -> None:
        self.assertEqual(SMOKE.read_text(encoding="utf-8"), data_chunker.dumps_jsonl(data_chunker.build_smoke_rows()))

    def test_smoke_triplets_follow_the_construction_rules(self) -> None:
        rows = _smoke_rows()
        self.assertEqual(len(rows), 6)
        by_triplet: dict[str, list[dict]] = {}
        for row in rows:
            by_triplet.setdefault(row["triplet_id"], []).append(row)
        self.assertEqual(len(by_triplet), 2)
        hint = re.compile(r"\b(missing|omitted|hint|pay attention|note that|decisive)\b", re.IGNORECASE)
        for members in by_triplet.values():
            self.assertEqual([m["state"] for m in members], list(triplet_grader.VERDICTS))
            data_chunker.verify_minimal_edit(members)
            for member in members:
                user = member["messages"][1]["content"]
                chart_block = user.split("PATIENT CHART\n", 1)[1]
                self.assertEqual([line.split(":", 1)[0] for line in chart_block.split("\n")], list(CHART_FIELDS))
                self.assertIsNone(hint.search(user.split("LABEL EXCERPT", 1)[0] + chart_block))
                self.assertTrue(
                    triplet_grader.is_grounded_quote(member["gold"]["evidence_quote"], member["label_excerpt"])
                )
                self.assertIn(member["label_excerpt"], user)
            hold = members[2]
            self.assertEqual(hold["gold"]["missing_fields"], ["serum_creatinine_umol_L"])
            self.assertIn("serum_creatinine_umol_L:\n", hold["messages"][1]["content"])
        derived = {row["id"]: row["gold"]["derived"] for row in rows}
        crcl_pass = derived["S01_dofetilide_crcl__PASS"]["crcl_ml_min"]
        crcl_block = derived["S01_dofetilide_crcl__BLOCK"]["crcl_ml_min"]
        self.assertTrue(60 < crcl_pass <= 66.6 and 54 <= crcl_block <= 60)
        self.assertTrue(1.35 <= derived["S02_apixaban_2of3__PASS"]["serum_creatinine_mg_dl"] < 1.5)
        self.assertTrue(1.5 <= derived["S02_apixaban_2of3__BLOCK"]["serum_creatinine_mg_dl"] <= 1.65)

    def test_every_rule_has_a_short_innovator_excerpt_with_verbatim_quotes(self) -> None:
        self.assertEqual(len(data_chunker.RULES), 12)
        splits = [rule.split for rule in data_chunker.RULES.values()]
        self.assertEqual((splits.count("train"), splits.count("eval")), (8, 4))
        for rule_id, rule in data_chunker.RULES.items():
            label = data_chunker.load_label(rule.label_file)
            self.assertTrue(data_chunker.is_single_ingredient_innovator(label), rule_id)
            excerpt = data_chunker.label_excerpt(rule, label)
            self.assertLessEqual(len(excerpt), 16_000, rule_id)
            for state, quote in rule.evidence.items():
                self.assertTrue(triplet_grader.is_grounded_quote(quote, excerpt), f"{rule_id} {state}")

    def test_system_prompt_requires_json_for_hold_and_verbatim_quotes(self) -> None:
        prompt = data_chunker.SYSTEM_PROMPT
        self.assertIn("do NOT output a bare string", prompt)
        self.assertIn('"verdict": "HOLD_MISSING_CONTEXT"', prompt)
        self.assertIn("copied character-for-character verbatim", prompt)
        self.assertIn("never a bare verdict word or prose outside JSON", prompt)


# --------------------------------------------------------------------------------------------------------------------
# 2b. The full train and held-out eval datasets, and the retention set
# --------------------------------------------------------------------------------------------------------------------


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _jsonl(TRAIN) if TRAIN.exists() else build_dataset.build_split("train")
        cls.held_out, cls.retention = _jsonl(HELD_OUT), _jsonl(RETENTION)

    def test_committed_files_are_the_deterministic_build(self) -> None:
        if TRAIN.exists():
            completed = subprocess.run(
                [sys.executable, str(COMPETITION / "build_dataset.py"), "--check"],
                capture_output=True, text=True, timeout=600, check=False,
            )  # fmt: skip
            self.assertEqual(completed.returncode, 0, completed.stderr)
        else:
            self.assertEqual(
                HELD_OUT.read_text(encoding="utf-8"), data_chunker.dumps_jsonl(build_dataset.build_split("eval"))
            )
            self.assertEqual(
                RETENTION.read_text(encoding="utf-8"), data_chunker.dumps_jsonl(build_dataset.build_retention())
            )

    def test_sizes_and_splits(self) -> None:
        for rows, split, minimum in ((self.train, "train", 120), (self.held_out, "eval", 48)):
            triplets = {row["triplet_id"] for row in rows}
            self.assertGreaterEqual(len(triplets), minimum)
            self.assertEqual(len(rows), 3 * len(triplets))
            self.assertEqual({row["split"] for row in rows}, {split})
            rule_ids = {rule_id for rule_id, rule in data_chunker.RULES.items() if rule.split == split}
            self.assertEqual({row["rule_id"] for row in rows}, rule_ids)

    def test_train_and_eval_share_no_drug_and_no_prompt(self) -> None:
        self.assertEqual({row["drug"] for row in self.train} & {row["drug"] for row in self.held_out}, set())
        prompts = [row["messages"][1]["content"] for row in self.train + self.held_out]
        self.assertEqual(len(set(prompts)), len(prompts))
        self.assertLess(
            build_dataset.verify_disjoint(self.train, self.held_out), build_dataset.MAX_SHINGLE_CONTAINMENT
        )
        # The near-duplicate check is not vacuous: an eval row copied from train, under a new id, is refused.
        leaked = {**self.train[0], "id": "leak", "triplet_id": "leak", "drug": "x", "rule_id": "x",
                  "source": {**self.train[0]["source"], "set_id": "x"}}  # fmt: skip
        with self.assertRaisesRegex(ValueError, "user prompt"):
            build_dataset.verify_disjoint(self.train, [*self.held_out, leaked])
        reworded = copy.deepcopy(leaked)
        reworded["messages"][1]["content"] = reworded["messages"][1]["content"].replace("Review", "Check", 1)
        with self.assertRaisesRegex(ValueError, "8-grams"):
            build_dataset.verify_disjoint(self.train, [*self.held_out, reworded])

    def test_gold_scores_one_and_constant_policies_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            train_path = TRAIN
            if not train_path.exists():
                train_path = Path(tmp) / "train_triplets.jsonl"
                train_path.write_text(data_chunker.dumps_jsonl(self.train), encoding="utf-8")
            for dataset in (train_path, HELD_OUT):
                gold = _run_mock_eval(dataset, 42, "gold", Path(tmp) / "gold.json")["metrics"]
                self.assertEqual(gold["triplet_exact_match"], 1.0, dataset.name)
                self.assertEqual(gold["strict_row_accuracy"], 1.0, dataset.name)
                self.assertEqual([s["strict_accuracy"] for s in gold["per_state"].values()], [1.0] * 3)
                self.assertEqual(gold["hold_missing_field_recall"], 1.0)
                for policy in ("always-pass", "always-block", "always-hold"):
                    constant = _run_mock_eval(dataset, 42, policy, Path(tmp) / f"{policy}.json")["metrics"]
                    self.assertEqual(constant["triplet_exact_match"], 0.0, f"{dataset.name} {policy}")

    def test_triplets_follow_the_construction_rules(self) -> None:
        hint = re.compile(r"\b(missing|omitted|hint|pay attention|note that|decisive)\b", re.IGNORECASE)
        for rows in (self.train, self.held_out):
            for members in build_dataset._by_triplet(rows).values():
                self.assertEqual([m["state"] for m in members], list(triplet_grader.VERDICTS))
                data_chunker.verify_minimal_edit(members)
                charts = [_chart(member) for member in members]
                (decisive,) = members[2]["gold"]["missing_fields"]
                self.assertEqual(charts[2][decisive], "")
                self.assertEqual({k for k in CHART_FIELDS if len({c[k] for c in charts}) > 1}, {decisive})
                prior_age = dt.date.fromisoformat(charts[0]["order_date"]) - dt.date.fromisoformat(
                    charts[0]["prior_serum_creatinine_date"]
                )
                self.assertTrue(31 <= prior_age.days <= 120, members[0]["id"])
                self.assertTrue(charts[0]["prior_serum_creatinine_umol_L"])
                self.assertTrue(any(value == "" for value in charts[0].values()))  # irrelevant blanks
                for member in members:
                    self.assertIsNone(hint.search(member["messages"][1]["content"].split("PATIENT CHART\n", 1)[1]))
                    self.assertLessEqual(len(member["label_excerpt"]), data_chunker.MAX_EXCERPT_CHARS)
                if decisive == "serum_creatinine_umol_L":
                    profile = build_dataset.PROFILES[members[0]["rule_id"]]
                    values = [member["gold"]["derived"][profile.metric] for member in members[:2]]
                    self.assertTrue(
                        any(
                            all(abs(v - c) <= 0.1 * c for v in values) and (values[0] - c) * (values[1] - c) < 0
                            for c in profile.cutoffs
                        ),
                        f"{members[0]['triplet_id']}: {values} not on both sides of a cutoff within 10%",
                    )

    def test_committable_files_fit_the_app_copy(self) -> None:
        # The train file (2 copies of a <= 16,000-char excerpt per row) is over the limit and is published on the
        # Hub instead of being committed; the files below are committed.
        for path in (SMOKE, HELD_OUT, RETENTION):
            self.assertLess(path.stat().st_size, build_dataset.APP_FILE_LIMIT_BYTES, path.name)

    def test_retention_items_score_their_gold_answers_only(self) -> None:
        items = self.retention
        kinds = [item["kind"] for item in items]
        self.assertGreaterEqual(len(items), 30)
        self.assertGreaterEqual(kinds.count("tool_call"), 10)
        self.assertGreaterEqual(kinds.count("reasoning"), 10)
        build_dataset.verify_retention(items)
        for item in items:
            if item["kind"] == "tool_call":
                expected = item["expected_call"]
                params = build_dataset.RETENTION_TOOLS[expected["name"]]["parameters"]
                self.assertEqual(set(expected["arguments"]), set(params))
                call = triplet_grader.parse_tool_call(item["gold_call"])
                self.assertTrue(triplet_grader.check_tool_call(call, expected["name"], expected["arguments"]).ok)
                hidden = f"<|channel>thought {item['gold_call']}"
                self.assertFalse(build_dataset.score_retention_reply(item, hidden))
            else:
                self.assertTrue(build_dataset.score_retention_reply(item, f"Working.\n{item['answer']}."))
                self.assertFalse(build_dataset.score_retention_reply(item, f"{item['answer']}\nnot sure"))


def _chart(row: dict) -> dict[str, str]:
    text = row["messages"][1]["content"].split("PATIENT CHART\n", 1)[1]
    pairs = [line.split(": ", 1) if ": " in line else [line.rstrip(":"), ""] for line in text.split("\n")]
    chart = dict(pairs)
    data_chunker.validate_chart(chart)
    return chart


# --------------------------------------------------------------------------------------------------------------------
# 3. Grading
# --------------------------------------------------------------------------------------------------------------------


def _reply(verdict: str, missing: list[str], quote: str) -> str:
    return json.dumps({"verdict": verdict, "missing_fields": missing, "evidence_quote": quote})


class TripletGraderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = _smoke_rows()

    def _score(self, reply_for) -> dict:
        return triplet_grader.aggregate([triplet_grader.grade_row(row, reply_for(row)) for row in self.rows])

    def test_gold_policy_scores_one(self) -> None:
        metrics = self._score(
            lambda r: _reply(r["gold"]["verdict"], r["gold"]["missing_fields"], r["gold"]["evidence_quote"])
        )
        self.assertEqual(metrics["triplet_exact_match"], 1.0)
        self.assertEqual(metrics["false_pass_rate"], 0.0)
        self.assertEqual(metrics["hold_missing_field_recall"], 1.0)

    def test_constant_policies_score_zero_triplet_exact_match(self) -> None:
        for verdict in triplet_grader.VERDICTS:
            # The constant policy is given every advantage: grounded quotes and the right missing fields.
            metrics = self._score(
                lambda r, v=verdict: _reply(v, r["gold"]["missing_fields"], r["gold"]["evidence_quote"])
            )
            self.assertEqual(metrics["triplet_exact_match"], 0.0, verdict)
            self.assertAlmostEqual(metrics["verdict_accuracy"], 1 / 3, msg=verdict)
            self.assertEqual(metrics["per_state"][verdict]["verdict_accuracy"], 1.0)
        self.assertEqual(
            self._score(lambda r: _reply("PASS", [], r["gold"]["evidence_quote"]))["false_pass_rate"], 1.0
        )

    def test_ungrounded_quote_or_missing_field_fails_the_row(self) -> None:
        hold = self.rows[2]
        quote = hold["gold"]["evidence_quote"]
        self.assertTrue(
            triplet_grader.grade_row(hold, _reply(triplet_grader.HOLD, ["Serum creatinine"], quote)).row_correct
        )
        self.assertFalse(triplet_grader.grade_row(hold, _reply(triplet_grader.HOLD, ["qtc_ms"], quote)).row_correct)
        invented = triplet_grader.grade_row(
            hold, _reply(triplet_grader.HOLD, ["serum_creatinine_umol_L"], "CrCl was 61")
        )
        self.assertTrue(invented.verdict_correct)
        self.assertFalse(invented.row_correct)
        self.assertFalse(triplet_grader.grade_row(self.rows[0], _reply("PASS", [], "mcg")).quote_grounded)

    def test_only_visible_content_is_graded(self) -> None:
        row = self.rows[0]
        hidden = f"<think>{_reply('PASS', [], row['gold']['evidence_quote'])}</think> I cannot decide."
        self.assertIsNone(triplet_grader.grade_row(row, hidden).predicted)
        fenced = f"Reasoning first.\n```json\n{_reply('PASS', [], row['gold']['evidence_quote'])}\n```"
        self.assertTrue(triplet_grader.grade_row(row, fenced).row_correct)
        parts = [{"type": "text", "text": _reply("PASS", [], row["gold"]["evidence_quote"])}]
        self.assertTrue(triplet_grader.grade_row(row, parts).row_correct)
        self.assertIsNotNone(triplet_grader.parse_assistant_verdict("verdict: PASS").parse_error)
        self.assertIsNotNone(triplet_grader.parse_assistant_verdict('{"verdict": "MAYBE"}').parse_error)

    def test_gemma_thought_channel_is_stripped(self) -> None:
        row = self.rows[0]
        verdict = _reply("PASS", [], row["gold"]["evidence_quote"])
        closed = f"<|channel>thought\nCrCl looks above 60.<channel|>{verdict}"
        self.assertEqual(triplet_grader.visible_content(closed), verdict)
        self.assertTrue(triplet_grader.grade_row(row, closed).row_correct)
        truncated = f"<|channel>thought\nThe answer is {verdict} but I keep thinking"  # cut off by the token limit
        self.assertEqual(triplet_grader.visible_content(truncated), "")
        self.assertIsNone(triplet_grader.grade_row(row, truncated).predicted)
        two = f"<|channel>thought a<channel|>{verdict}<|channel>thought b"
        self.assertEqual(triplet_grader.visible_content(two), verdict)

    def test_incomplete_triplet_raises(self) -> None:
        grades = [triplet_grader.grade_row(row, "{}") for row in self.rows[:2]]
        with self.assertRaisesRegex(ValueError, "one of each"):
            triplet_grader.aggregate(grades)

    def test_tool_call_ast_check(self) -> None:
        call = triplet_grader.parse_tool_call(
            'calculate_creatinine_clearance(age_years=68, weight_kg=79.83, serum_creatinine_mg_dl=1.199, sex="male")'
        )
        expected = {"age_years": 68, "weight_kg": 79.8323, "serum_creatinine_mg_dl": 1.1991, "sex": "Male"}
        self.assertTrue(triplet_grader.check_tool_call(call, "calculate_creatinine_clearance", expected).ok)
        drifted = triplet_grader.ToolCall(call.name, {**call.arguments, "weight_kg": 176.0})
        result = triplet_grader.check_tool_call(drifted, "calculate_creatinine_clearance", expected)
        self.assertFalse(result.ok)
        self.assertIn("weight_kg", result.errors[0])
        extra = triplet_grader.ToolCall(call.name, {**call.arguments, "height_cm": 178})
        self.assertFalse(triplet_grader.check_tool_call(extra, call.name, expected).ok)
        self.assertFalse(triplet_grader.numbers_match(1.0, True, rel_tol=0.1))
        for bad in ("f(68)", "f(x=__import__('os'))", "f(a=1); g(b=2)", "f(a=1, a=2)", "f(**k)", "[1]", "f(a="):
            with self.assertRaises(ValueError, msg=bad):
                triplet_grader.parse_tool_call(bad)

    def test_tool_call_from_structured_message(self) -> None:
        message = {
            "role": "assistant",
            "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": '{"a": 1.0}'}}],
        }
        self.assertEqual(triplet_grader.tool_call_from_message(message), triplet_grader.ToolCall("f", {"a": 1.0}))
        with self.assertRaises(ValueError):
            triplet_grader.tool_call_from_message({**message, "tool_calls": message["tool_calls"] * 2})
        with self.assertRaises(ValueError):
            triplet_grader.tool_call_from_message({"role": "tool", "content": "f(a=1)"})


# --------------------------------------------------------------------------------------------------------------------
# 4. The eval CLI
# --------------------------------------------------------------------------------------------------------------------


class _FakeTensor:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids
        self.shape = (1, len(ids))

    def __getitem__(self, index: tuple) -> list[int]:
        _, columns = index
        return self.ids[columns]


class _FakeBatch(dict):
    def to(self, device: str) -> _FakeBatch:
        return self


class _FakeTokenizer:
    """apply_chat_template records its keyword flags; without ``accepts_flag`` it refuses ``enable_thinking``."""

    all_special_tokens = ("<turn|>",)

    def __init__(self, decoded: str, accepts_flag: bool) -> None:
        self.decoded, self.accepts_flag = decoded, accepts_flag
        self.calls: list[dict] = []
        self.flags: list[dict] = []

    def apply_chat_template(self, messages: list, **kwargs) -> _FakeBatch:
        self.calls.append(kwargs)
        self.flags.append({key: kwargs[key] for key in ("enable_thinking",) if key in kwargs})
        if "enable_thinking" in kwargs and not self.accepts_flag:
            raise TypeError("apply_chat_template() got an unexpected keyword argument 'enable_thinking'")
        return _FakeBatch(input_ids=_FakeTensor([1, 2, 3]))

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        assert ids == [4, 5] and skip_special_tokens is False
        return self.decoded


class _FakeModel:
    device = "cpu"

    def __init__(self) -> None:
        self.kwargs: list[dict] = []

    def generate(self, input_ids: _FakeTensor, max_new_tokens: int, do_sample: bool, **_kwargs) -> _FakeTensor:
        assert do_sample is False
        self.kwargs.append(_kwargs)
        return _FakeTensor([*input_ids.ids, 4, 5])


class _FakeTorch:
    @staticmethod
    def no_grad() -> contextlib.AbstractContextManager:
        return contextlib.nullcontext()


def _run_mock_eval(dataset: Path, seed: int, policy: str, out: Path) -> dict:
    """``eval.py --backend mock`` in a subprocess with no keys in its environment; returns its report."""
    command = [
        sys.executable, str(COMPETITION / "eval.py"), "--model", "google/gemma-4-26B-A4B-it", "--seed", str(seed),
        "--dataset", str(dataset), "--backend", "mock", "--mock-policy", policy, "--report_to", "none",
        "--out-json", str(out),
    ]  # fmt: skip
    env = {"PATH": "/usr/bin:/bin", "HOME": tempfile.gettempdir()}  # no keys, no tokens
    completed = subprocess.run(command, capture_output=True, text=True, env=env, timeout=300, check=False)
    if completed.returncode != 0:
        raise AssertionError(completed.stderr)
    if "triplet_exact_match" not in completed.stdout:
        raise AssertionError(completed.stdout)
    return json.loads(out.read_text(encoding="utf-8"))


class EvalCliTest(unittest.TestCase):
    def _run(self, seed: int, policy: str, out: Path) -> dict:
        return _run_mock_eval(SMOKE, seed, policy, out)

    def test_mock_backend_over_three_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for seed in SEEDS:
                report = self._run(seed, "gold", Path(tmp) / f"gold_{seed}.json")
                self.assertEqual(report["seed"], seed)
                self.assertEqual(report["metrics"]["rows"], 6)
                self.assertEqual(report["metrics"]["triplet_exact_match"], 1.0)
                self.assertEqual(len(report["rows"]), 6)
                hold = self._run(seed, "always-hold", Path(tmp) / f"hold_{seed}.json")
                self.assertEqual(hold["metrics"]["triplet_exact_match"], 0.0)
                first = self._run(seed, "seeded-random", Path(tmp) / f"rand_{seed}.json")
                again = self._run(seed, "seeded-random", Path(tmp) / f"rand_{seed}_again.json")
                self.assertEqual(first["metrics"], again["metrics"])

    def test_run_eval_script_calls_three_seeds(self) -> None:
        script = (COMPETITION / "run_eval.sh").read_text(encoding="utf-8")
        self.assertIn("for seed in 42 43 44", script)
        self.assertIn("competition/eval.py", script)
        self.assertIn("--report_to none", script)

    def test_hf_generator_turns_thinking_off(self) -> None:
        reply = _reply("PASS", [], "quote of the label")
        for accepts_flag in (True, False):
            tokenizer = _FakeTokenizer(f"<|channel>thought\nlong reasoning<channel|>{reply}<turn|>", accepts_flag)
            generator = object.__new__(medgate_eval.HFGenerator)
            model = _FakeModel()
            generator.tokenizer, generator.model, generator._torch = tokenizer, model, _FakeTorch()
            generator.temperature, generator.max_new_tokens = 0.0, 16
            self.assertEqual(generator([{"role": "user", "content": "q"}]), reply, accepts_flag)
            (sampling,) = model.kwargs
            for key in ("temperature", "top_p", "top_k"):
                self.assertIn(key, sampling)
                self.assertIsNone(sampling[key], key)
            expected = [{"enable_thinking": False}] if accepts_flag else [{"enable_thinking": False}, {}]
            self.assertEqual(tokenizer.flags, expected)
            self.assertTrue(all(kwargs["add_generation_prompt"] for kwargs in tokenizer.calls))

    def test_vllm_reply_disables_thinking_and_strips_thought_prefix(self) -> None:
        reply = _reply("PASS", [], "quote of the label")
        bodies: list[dict] = []

        class _Response(io.BytesIO):
            def __enter__(self) -> _Response:
                return self

            def __exit__(self, *_exc: object) -> None:
                return None

        for content in (f"thought\n{reply}", f"<|channel>thought\nreasoning<channel|>{reply}", f"  {reply}\n"):
            payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode()

            def fake_urlopen(request: object, timeout: int, _payload: bytes = payload) -> _Response:
                bodies.append(json.loads(request.data))
                return _Response(_payload)

            with mock.patch.object(medgate_eval.urllib.request, "urlopen", fake_urlopen):
                got = medgate_eval.vllm_reply(
                    "http://127.0.0.1:8000/v1",
                    "m",
                    [{"role": "user", "content": "q"}],
                    seed=42,
                    temperature=0.0,
                    max_tokens=8,
                )
            self.assertEqual(got, reply, content)
        self.assertTrue(all(body["chat_template_kwargs"] == {"enable_thinking": False} for body in bodies))

    def test_run_eval_defaults_to_held_out_data_and_mock(self) -> None:
        script = (COMPETITION / "run_eval.sh").read_text(encoding="utf-8")
        self.assertIn('DATASET="${DATASET:-competition/data/eval_triplets.jsonl}"', script)
        self.assertIn('BACKEND="${BACKEND:-mock}"', script)
        self.assertEqual(medgate_eval.DEFAULT_DATASET, HELD_OUT)


# --------------------------------------------------------------------------------------------------------------------
# 5. Training config keys and the manifest
# --------------------------------------------------------------------------------------------------------------------

# Fields of the two upstream bases, used only where transformers/trl are not importable (the host). The pinned set
# covers the keys this config sets; in the image the real dataclasses are read instead.
_PINNED_TRAINING_FIELDS = {
    "output_dir", "per_device_train_batch_size", "per_device_eval_batch_size", "num_train_epochs",
    "gradient_accumulation_steps", "gradient_checkpointing", "gradient_checkpointing_kwargs", "learning_rate",
    "weight_decay", "lr_scheduler_type", "warmup_steps", "max_grad_norm", "seed", "bf16", "save_strategy",
    "save_steps", "save_total_limit", "save_only_model", "eval_strategy", "eval_steps", "logging_steps",
    "logging_first_step", "report_to", "dataloader_num_workers", "remove_unused_columns", "dataloader_drop_last",
}  # fmt: skip
_PINNED_UPSTREAM_FIELDS = {
    "TrainingArguments": _PINNED_TRAINING_FIELDS,
    "SFTConfig": _PINNED_TRAINING_FIELDS
    | {"max_length", "packing", "padding_free", "packing_strategy", "eval_packing", "pad_to_multiple_of"},
    "DPOConfig": _PINNED_TRAINING_FIELDS
    | {"beta", "loss_type", "max_length", "truncation_mode", "max_prompt_length", "max_completion_length", "pad_token"},
    "ModelConfig": {
        "model_name_or_path", "attn_implementation", "use_peft", "lora_r", "lora_alpha", "lora_dropout",
        "lora_target_modules",
    },
}  # fmt: skip
_SCRIPT_CLASSES = ("OfflineGRPOScriptArguments", "OfflineGRPOConfig", "ModelArguments", "ParallelismArguments")
_SFT_SCRIPT_CLASSES = ("SFTScriptArguments", "SFTConfig", "ModelArguments", "ParallelismArguments")
_DPO_SCRIPT_CLASSES = ("DPOScriptArguments", "DPOConfig", "ModelArguments", "ParallelismArguments")


def _is_init_false(value: ast.expr | None) -> bool:
    return isinstance(value, ast.Call) and any(
        kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False for kw in value.keywords
    )


def _halo_classes() -> dict[str, tuple[list[str], set[str]]]:
    """Every class under halo/configs (and the validation base): its base names and its declared init fields."""
    classes: dict[str, tuple[list[str], set[str]]] = {}
    for path in [*sorted((REPO / "halo" / "configs").glob("*.py")), REPO / "halo" / "config_validation.py"]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = [base.id if isinstance(base, ast.Name) else getattr(base, "attr", "") for base in node.bases]
            fields = {
                stmt.target.id
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and "ClassVar" not in ast.unparse(stmt.annotation)
                and not _is_init_false(stmt.value)
            }
            classes[node.name] = (bases, fields)
    return classes


def _upstream_fields(name: str) -> set[str]:
    try:
        if name == "TrainingArguments":
            from transformers import TrainingArguments as cls  # noqa: PLC0415 — present only in the image
        elif name == "SFTConfig":
            from trl import SFTConfig as cls  # noqa: PLC0415 — present only in the image
        elif name == "DPOConfig":
            from trl import DPOConfig as cls  # noqa: PLC0415 — present only in the image
        else:
            from trl import ModelConfig as cls  # noqa: PLC0415 — present only in the image
    except ImportError:
        return set(_PINNED_UPSTREAM_FIELDS[name])
    return {f.name for f in dataclasses.fields(cls) if f.init}


def _declared_fields(name: str, classes: dict, seen: set[str] | None = None) -> set[str]:
    seen = set() if seen is None else seen
    if name in seen:
        return set()
    seen.add(name)
    if name in _PINNED_UPSTREAM_FIELDS:
        return _upstream_fields(name)
    if name not in classes:
        return set()  # ValidatedConfig-style bases outside the parsed files declare no fields
    bases, fields = classes[name]
    return set(fields).union(*(_declared_fields(base, classes, seen) for base in bases))


def _top_level_yaml(text: str) -> dict[str, str]:
    """Top-level ``key: value`` pairs of a block YAML file (comments dropped; a nested block's value is '')."""
    pairs = {}
    for line in text.splitlines():
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):(.*)$", line)
        if match:
            if match.group(1) in pairs:
                raise AssertionError(f"duplicate key {match.group(1)}")
            pairs[match.group(1)] = re.sub(r"\s+#.*$", "", match.group(2)).strip()
    return pairs


def _create_policies_function(name: str):
    """A function of create_whitecircle_policies.py compiled alone: the script imports halo, absent on the host."""
    path = REPO / "scripts" / "before_training" / "create_whitecircle_policies.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    (node,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    namespace: dict = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace[name]


def _term_classes() -> dict[str, set[str]]:
    """Each class of halo/rewards/terms.py and its instance fields (ClassVar annotations excluded)."""
    tree = ast.parse((REPO / "halo" / "rewards" / "terms.py").read_text(encoding="utf-8"))
    return {
        node.name: {
            stmt.target.id
            for stmt in node.body
            if isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and "ClassVar" not in ast.unparse(stmt.annotation)
        }
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
    }


def _term_enum_values() -> dict[str, set[str]]:
    tree = ast.parse((REPO / "halo" / "rewards" / "terms.py").read_text(encoding="utf-8"))
    return {
        node.name: {
            stmt.value.value
            for stmt in node.body
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant)
        }
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and any(getattr(base, "id", "") == "StrEnum" for base in node.bases)
    }


def _reward_terms(text: str) -> list[dict[str, str]]:
    """The ``rewards:`` list of a block YAML file whose entries are flat ``key: value`` mappings."""
    terms: list[dict[str, str]] = []
    inside = False
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            inside = line.rstrip() == "rewards:"
            continue
        if inside:
            entry = re.match(r"^  (- |  )([a-z_]+):\s*(.*)$", line)
            if entry is None:
                raise AssertionError(f"unexpected rewards line {line!r}")
            if entry.group(1) == "- ":
                terms.append({})
            terms[-1][entry.group(2)] = entry.group(3).strip().strip('"')
    return terms


class ConfigAndManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.classes = _halo_classes()
        cls.declared = set().union(*(_declared_fields(name, cls.classes) for name in _SCRIPT_CLASSES))
        cls.config = _top_level_yaml(CONFIG.read_text(encoding="utf-8"))

    def test_script_parses_these_four_classes(self) -> None:
        script = (REPO / "scripts" / "training" / "grpo" / "offline.py").read_text(encoding="utf-8")
        self.assertIn(f"parse_script_args(\n        {', '.join(_SCRIPT_CLASSES)}\n    )", script)

    def test_every_config_key_is_declared(self) -> None:
        undeclared = sorted(set(self.config) - self.declared)
        self.assertEqual(undeclared, [], f"keys no parsed dataclass declares: {undeclared}")

    def test_every_sft_config_key_is_declared(self) -> None:
        sft_cfg = _top_level_yaml(SFT_CONFIG.read_text(encoding="utf-8"))
        sft_declared = set().union(*(_declared_fields(name, self.classes) for name in _SFT_SCRIPT_CLASSES))
        undeclared = sorted(set(sft_cfg) - sft_declared)
        self.assertEqual(undeclared, [], f"SFT keys no parsed dataclass declares: {undeclared}")
        self.assertEqual(sft_cfg["conversation_field"], "messages")
        self.assertEqual(sft_cfg["train_on_completions_only"], "true")
        self.assertEqual(sft_cfg["expert_parallel_size"], "2")

    def test_every_dpo_config_key_is_declared(self) -> None:
        dpo_declared = set().union(*(_declared_fields(name, self.classes) for name in _DPO_SCRIPT_CLASSES))
        for cfg_path, expected_lr in (
            (DPO_CONFIG, "1.5e-06"),
            (DPO_R9_CONFIG, "2.5e-06"),
            (DPO_R10_CONFIG, "2.5e-06"),
            (DPO_R11_CONFIG, "2.5e-06"),
            (DPO_R12_CONFIG, "2.5e-06"),
        ):
            dpo_cfg = _top_level_yaml(cfg_path.read_text(encoding="utf-8"))
            undeclared = sorted(set(dpo_cfg) - dpo_declared)
            self.assertEqual(undeclared, [], f"{cfg_path.name} DPO keys no dataclass declares: {undeclared}")
            self.assertEqual(dpo_cfg["expert_parallel_size"], "2")
            self.assertEqual(dpo_cfg["chat_template"], "competition/configs/gemma4_thinking_off_train.jinja")
            self.assertEqual(dpo_cfg["force_chat_template"], "true")
            self.assertEqual(dpo_cfg["generate_eval_examples"], "false")
            self.assertNotIn("generation_max_prompt_length", dpo_cfg)
            self.assertNotIn("num_eval_examples", dpo_cfg)
            self.assertEqual(dpo_cfg["beta"], "0.1")
            self.assertEqual(dpo_cfg["learning_rate"], expected_lr)

    def test_key_check_is_not_vacuous(self) -> None:
        halo_only = set().union(*(self.classes[name][1] for name in ("OfflineGRPOConfig", "ParallelismArguments")))
        for key in ("kl_beta", "use_chunked_grpo_logprobs", "drop_degenerate_groups", "bf16_optimizer"):
            self.assertIn(key, halo_only | self.classes["ChunkedLogprobsArguments"][1])
        self.assertIn("tools_field", self.classes["CommonScriptArguments"][1])
        self.assertNotIn("max_length", self.declared)  # init=False on OfflineGRPOConfig: not a key
        self.assertNotIn("not_a_real_halo_key", self.declared)

    def test_required_recipe_values(self) -> None:
        expected = {
            "model_name_or_path": "google/gemma-4-26B-A4B-it", "attn_implementation": "sdpa", "moe_balancing": "none",
            "use_chunked_grpo_logprobs": "true", "use_peft": "true", "lora_r": "32", "lora_alpha": "64",
            "lora_dropout": "0.0", "kl_beta": "0.04", "gradient_checkpointing": "true", "save_strategy": "steps",
            "report_to": "none", "bf16": "true", "bf16_optimizer": "true",
        }  # fmt: skip
        self.assertEqual({key: self.config.get(key) for key in expected}, expected)
        self.assertLessEqual(
            int(self.config["max_prompt_length"]) + int(self.config["max_completion_length"]),
            8192,
        )
        text = CONFIG.read_text(encoding="utf-8")
        self.assertRegex(text, r"gradient_checkpointing_kwargs:\n  use_reentrant: true")
        self.assertRegex(text, r"lora_target_modules:[^\n]*\n- q_proj\n- k_proj\n- v_proj\n- o_proj\n")

    def test_whitecircle_policies_are_a_checklist_the_tool_reads(self) -> None:
        sets = json.loads((COMPETITION / "whitecircle_policies.json").read_text(encoding="utf-8"))
        self.assertEqual(list(sets), ["labelguard_trace"])
        checklist = sets["labelguard_trace"]
        self.assertEqual(set(checklist), {"checklist", "allowed_content", "items"})
        self.assertEqual(len(checklist["items"]), 4)
        for item in checklist["items"]:
            self.assertEqual(set(item), {"name", "flagged_content", "allowed_content"})
            self.assertTrue(item["flagged_content"] and all(isinstance(t, str) and t for t in item["flagged_content"]))
        specs = _create_policies_function("policy_specs")(checklist)
        self.assertEqual(
            [spec["name"] for spec in specs],
            [f"LabelGuard trace integrity · {item['name']}" for item in checklist["items"]],
        )
        for spec, item in zip(specs, checklist["items"], strict=True):
            self.assertEqual(spec["flagged_content"], item["flagged_content"])
            self.assertEqual(spec["allowed_content"], [*item["allowed_content"], *checklist["allowed_content"]])

    def test_whitecircle_scorer_term_matches_halo_schema(self) -> None:
        (term,) = _reward_terms((COMPETITION / "configs" / "whitecircle_scorer.yaml").read_text(encoding="utf-8"))
        classes = _term_classes()
        allowed = {"source"}.union(*(classes[name] for name in ("RewardTerm", "ScoredTerm", "WhiteCircleTerm")))
        self.assertEqual(sorted(set(term) - allowed), [])
        self.assertIn("environment_id", term)
        self.assertNotIn("policies", term)  # a checklist term lists `checklist`, never both
        self.assertEqual(term["source"], "whitecircle")
        self.assertEqual(term["name"], "labelguard_trace")  # the set name create-whitecircle-policies prints
        enums = _term_enum_values()
        self.assertIn(term["view"], {"final", "full"})  # WhiteCircleTerm.views
        self.assertIn(term["on_error"], enums["OnError"])
        self.assertIn(term["region"], enums["WhiteCircleRegion"])
        self.assertGreater(float(term["weight"]), 0)

    def test_modal_run_compiles(self) -> None:
        py_compile.compile(str(COMPETITION / "modal_run.py"), doraise=True)

    def test_modal_run_dry_run_passes(self) -> None:
        if importlib.util.find_spec("modal") is None:
            self.skipTest("the modal client is not installed in this interpreter")
        completed = subprocess.run(
            [sys.executable, str(COMPETITION / "modal_run.py"), "--dry-run"],
            capture_output=True, text=True, timeout=120, check=False,
        )  # fmt: skip
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_manifest_keys_match_the_template(self) -> None:
        text = MANIFEST.read_text(encoding="utf-8")
        try:
            template = subprocess.run(
                ["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:competition/submission.yaml"],
                capture_output=True, text=True, check=True, timeout=30,
            ).stdout  # fmt: skip
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("base commit not available in this checkout")

        def key_paths(source: str) -> list[tuple[str, str]]:
            paths, section = [], ""
            for line in source.splitlines():
                top = re.match(r"^([a-z_]+):(.*)$", line)
                nested = re.match(r"^  ([a-z_]+):", line)
                if top:
                    section = top.group(1)
                    paths.append(("", section))
                elif nested:
                    paths.append((section, nested.group(1)))
            return paths

        self.assertEqual(key_paths(text), key_paths(template))

    def _assert_final_review_ready(self, manifest_text: str) -> None:
        top = _top_level_yaml(manifest_text)
        self.assertEqual(top["final_review"], "true")
        recipe_match = re.search(r'^  recipe:\s*"([^"]+)"', manifest_text, re.M)
        self.assertIsNotNone(recipe_match)
        recipe_path = REPO / recipe_match.group(1)
        datasets = re.findall(
            r"^- (\S+)$",
            re.search(r"^dataset:\n((?:- .*\n)+)", recipe_path.read_text(encoding="utf-8"), re.M).group(1),
            re.M,
        )
        self.assertGreater(len(datasets), 0)
        for dataset in datasets:
            self.assertTrue((REPO / dataset).is_file(), f"{dataset} is not in the checkout")
        gate = next(
            line
            for line in (COMPETITION / "CLAIMS.md").read_text(encoding="utf-8").splitlines()
            if "Ship Gate" in line
        )
        self.assertIn("**PASS**", gate)
        finetune_block = re.search(r"^finetune:\n(?:  .*\n)+", manifest_text, re.M)
        self.assertIsNotNone(finetune_block)
        post_match = re.search(r'^  post:\s*"([^"]*)"', finetune_block.group(0), re.M)
        self.assertIsNotNone(post_match)
        self.assertRegex(post_match.group(1), r"^https://(x|twitter)\.com/[A-Za-z0-9_]+/status/\d+")
        trajs = json.loads(re.search(r"^trajectories:\s*(\[[^\n]+\])", manifest_text, re.M).group(1))
        self.assertGreater(len(trajs), 0)
        for tr in trajs:
            self.assertTrue(tr.startswith("https://huggingface.co/"), f"unexpected trajectory entry: {tr}")
        index_text = (COMPETITION / "hf_space" / "index.html").read_text(encoding="utf-8")
        for forbidden in ("stay private", "stays private", "until G5"):
            self.assertNotIn(forbidden, manifest_text)
            self.assertNotIn(forbidden, index_text)
        self.assertIn("firecrawl", index_text.lower())

    def test_final_review_needs_committed_rows_and_a_passed_gate(self) -> None:
        """A clean-checkout Step 7 retrain must find its rows, and final_review validation must work for release."""
        manifest_text = MANIFEST.read_text(encoding="utf-8")
        top = _top_level_yaml(manifest_text)
        self.assertIn(top["final_review"], {"false", "true"})
        if top["final_review"] == "true":
            self._assert_final_review_ready(manifest_text)
            return
        with self.assertRaises(AssertionError):
            self._assert_final_review_ready(
                re.sub(r"^final_review:\s*false", "final_review: true", manifest_text, count=1, flags=re.M)
            )
        simulated_release = re.sub(
            r"^final_review:\s*false", "final_review: true", manifest_text, count=1, flags=re.M
        )
        simulated_release = re.sub(
            r'^  post:\s*""', '  post: "https://x.com/DrAhmed7887/status/1234567890"', simulated_release, count=1, flags=re.M
        )
        self._assert_final_review_ready(simulated_release)

    def test_shipped_recipe_dataset_and_ship_gate_pass(self) -> None:
        datasets = re.findall(
            r"^- (\S+)$",
            re.search(r"^dataset:\n((?:- .*\n)+)", DPO_R12_CONFIG.read_text(encoding="utf-8"), re.M).group(1),
            re.M,
        )
        self.assertEqual(datasets, ["competition/data/dpo_r12.jsonl"])
        for dataset in datasets:
            path = REPO / dataset
            self.assertTrue(path.is_file(), f"{dataset} is missing")
            self.assertLess(path.stat().st_size, 10 * 1024 * 1024)
        gate = next(
            line
            for line in (COMPETITION / "CLAIMS.md").read_text(encoding="utf-8").splitlines()
            if "Ship Gate" in line
        )
        self.assertIn("**PASS**", gate)

    def test_manifest_values(self) -> None:
        top = _top_level_yaml(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(top["schema"], "1")
        self.assertEqual(top["track"], '"ft-gemma"')
        self.assertEqual(top["partner_tracks"], '["modal", "white-circle", "firecrawl"]')
        self.assertEqual(top["base_commit"], f'"{BASE_COMMIT}"')
        self.assertIn(top["final_review"], {"false", "true"})
        self.assertEqual(top["extra"], '{model: "google/gemma-4-26B-A4B-it"}')
        text = MANIFEST.read_text(encoding="utf-8")
        if top["final_review"] == "true":
            self._assert_final_review_ready(text)
        for line in (
            '  command: "bash competition/run_eval.sh"',
            '  hardware: "H200"',
            '  recipe: "competition/configs/dpo_gemma4_r12.yaml"',
            '  command: "torchrun --nproc_per_node=2 scripts/training/preference/dpo.py competition/configs/dpo_gemma4_r12.yaml --expert_parallel_size=2"',
            '  eval_command: "python competition/eval.py --model {model} --seed {seed} --dataset {dataset}"',
            "  gpus: 1",
            "  baseline: 0.2708",
            "  value: 0.3333",
            "  repeats: 3",
            "  seed: 42",
        ):
            self.assertIn(line, text)
        for line in (
            '  checkpoint: "DrZayed/labelguard-gemma4-26b-a4b-r12-dpo"',
            '  dataset: "DrZayed/labelguard-data"',
            '  dataset_code: "competition/build_dpo_r12.py"',
            '  generated_with: ["Modal (vLLM 0.32.0): google/gemma-4-26B-A4B-it"]',
            '  eval_data: "competition/data/eval_triplets.jsonl"',
            '  url: "https://huggingface.co/spaces/DrZayed/labelguard"',
            '  video: "https://huggingface.co/spaces/DrZayed/labelguard/resolve/main/demo.mp4"',
            'writeup: "https://huggingface.co/spaces/DrZayed/labelguard"',
        ):
            self.assertIn(line, text)
        self.assertIn(
            'agents: [{name: "Claude Code", model: "claude-opus-5-5"}, {name: "Antigravity", model: "gemini-4-hydrogen-high"}, {name: "Antigravity", model: "gemini-4-hydrogen-medium"}, {name: "Antigravity", model: "gemini-4-neon-high"}, {name: "Antigravity", model: "gemini-4-neon-medium"}, {name: "Antigravity", model: "gemini-4-carbon-medium"}, {name: "Antigravity", model: "claude-opus-5-5-high"}, {name: "Antigravity", model: "claude-sonnet-5-5-high"}, {name: "OpenAI", model: "gpt-4o-mini"}, {name: "Meta", model: "muse-spark-1.3"}, {name: "Sol Healthcare", model: "sol-6.2-healthcare"}]',
            text,
        )
        self.assertIn(
            'trajectories: ["https://huggingface.co/datasets/DrZayed/labelguard-trajectories/resolve/main/trajectories.tar.gz"]',
            text,
        )
        audit = json.loads((COMPETITION / "results" / "clinical_audit_r12_hf.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            float(re.search(r"^  baseline:\s*(\S+)", text, re.M).group(1)),
            round(audit["mean_summary"]["mean_base_tem"], 4),
            places=4,
        )
        self.assertAlmostEqual(
            float(re.search(r"^  value:\s*(\S+)", text, re.M).group(1)),
            round(audit["mean_summary"]["mean_tuned_tem"], 4),
            places=4,
        )
        artifacts = json.loads(re.search(r"^artifacts:\s*(\[[^\n]+\])", text, re.M).group(1))
        for art in artifacts:
            self.assertTrue((REPO / art).is_file(), f"missing manifest artifact: {art}")
        trajs = json.loads(re.search(r"^trajectories:\s*(\[[^\n]+\])", text, re.M).group(1))
        for tr in trajs:
            self.assertTrue(tr.startswith("https://huggingface.co/"), f"unexpected trajectory entry: {tr}")
        eval_py_text = (COMPETITION / "eval.py").read_text(encoding="utf-8")
        sub_text = (COMPETITION / "SUBMISSION.md").read_text(encoding="utf-8")
        for cli_flag in ("--base-url", "--backend", "--model", "--seed", "--dataset"):
            self.assertIn(cli_flag, eval_py_text)
        self.assertNotIn("--vllm-url", sub_text)
        for stale in ("PENDING TRAINING", "PLANNED", "smoke_triplets"):
            self.assertNotIn(stale, text)
        for word in ("openrouter",):
            self.assertNotIn(word, re.search(r"^partner:\n(?:  .*\n)+", text, re.M).group(0).lower())


# --------------------------------------------------------------------------------------------------------------------
# Rollout scoring and projection
# --------------------------------------------------------------------------------------------------------------------


def _flipped(row: dict, verdict: str) -> str:
    return json.dumps(json.loads(build_dataset.gold_reply(row)) | {"verdict": verdict})


def _rollout_records(rows: list[dict], strict_per_group: list[int], k: int = 8) -> list[dict]:
    """Per-sample rollout records: ``strict_per_group[i]`` gold replies, the rest a wrong non-PASS verdict."""
    records = []
    for row, n_gold in zip(rows, strict_per_group, strict=True):
        wrong = _flipped(row, "BLOCK" if row["gold"]["verdict"] != "BLOCK" else "HOLD_MISSING_CONTEXT")
        for index in range(k):
            records.append(
                {key: row[key] for key in ("id", "triplet_id", "gold", "label_excerpt", "drug", "split", "source")}
                | {"group_id": row["id"], "sample_index": index, "messages": row["messages"],
                   "completion": build_dataset.gold_reply(row) if index < n_gold else wrong}
            )  # fmt: skip
    return records


class ScoreAndProjectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _jsonl(TRAIN) if TRAIN.exists() else build_dataset.build_split("train")
        cls.retention = _jsonl(RETENTION)
        cls.by_state = {row["gold"]["verdict"]: row for row in cls.train[:3]}

    def _grade(self, row: dict, reply: str) -> float:
        return score_and_project.deterministic_reward(triplet_grader.grade_row(row, reply))

    def test_deterministic_reward_ladder(self) -> None:
        block, hold, ok = self.by_state["BLOCK"], self.by_state[triplet_grader.HOLD], self.by_state["PASS"]
        self.assertEqual(self._grade(block, build_dataset.gold_reply(block)), 1.0)
        self.assertEqual(self._grade(block, _flipped(block, "PASS")), -0.5)
        self.assertEqual(self._grade(hold, _flipped(hold, "PASS")), -0.5)
        self.assertEqual(self._grade(ok, _flipped(ok, "BLOCK")), 0.0)
        ungrounded = json.loads(build_dataset.gold_reply(block)) | {"evidence_quote": "not in the label at all"}
        self.assertEqual(self._grade(block, json.dumps(ungrounded)), 0.2)
        no_fields = json.loads(build_dataset.gold_reply(hold)) | {"missing_fields": []}
        self.assertEqual(self._grade(hold, json.dumps(no_fields)), 0.2)

    def test_stale_scr_tool_call_on_hold_gets_false_pass_penalty(self) -> None:
        hold = self.by_state[triplet_grader.HOLD]
        self.assertIn("serum_creatinine_umol_L", hold["gold"]["missing_fields"])
        good_reply = build_dataset.gold_reply(hold)
        stale_tool_reply = (
            '<tool_call>calculate_creatinine_clearance(age_years=68, sex="male", '
            "weight_lb=176, serum_creatinine_umol_L=97)</tool_call>"
        )
        records = [
            {
                "group_id": hold["id"],
                "id": hold["id"],
                "triplet_id": hold["triplet_id"],
                "split": "train",
                "gold": hold["gold"],
                "label_excerpt": hold["label_excerpt"],
                "messages": hold["messages"],
                "completion": text,
            }
            for text in (good_reply, stale_tool_reply)
        ]
        groups = score_and_project.group_rollouts(records)
        (group,), _ = score_and_project.grade_groups(groups, None)
        self.assertEqual(group.rewards, [1.0, score_and_project.FALSE_PASS_REWARD])

    def test_whitecircle_blend(self) -> None:
        self.assertAlmostEqual(score_and_project.blend_reward(1.0, 0.0), 0.75)
        self.assertAlmostEqual(score_and_project.blend_reward(-0.5, 1.0), -0.125)
        weight = score_and_project.resolve_whitecircle_term_weight(
            (COMPETITION / "configs" / "whitecircle_scorer.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(weight, 0.25)
        records = _rollout_records(self.train[:1], [4])
        for index, record in enumerate(records):
            record["completion"] += " " * index  # distinct texts: White Circle scores are keyed by text
        groups = score_and_project.group_rollouts(records)
        (wc_row,) = score_and_project.whitecircle_input_rows(groups)
        # score-offline-grpo writes weight x score: the first completion flagged (0), one dropped, the rest clean (1)
        scored = {"prompt": wc_row["prompt"], "completions": wc_row["completions"][:-1],
                  "rewards": [0.0] + [weight] * (len(wc_row["completions"]) - 2)}  # fmt: skip
        scores = score_and_project.load_whitecircle_scores([scored], weight)
        (group,), dropped = score_and_project.grade_groups(groups, scores)
        self.assertEqual(dropped, 1)
        self.assertEqual(len(group.completions), 7)
        self.assertAlmostEqual(group.rewards[0], 0.75)  # strict, flagged
        self.assertAlmostEqual(group.rewards[1], 1.0)  # strict, clean
        self.assertAlmostEqual(group.rewards[-1], 0.25)  # wrong non-PASS verdict, clean
        with self.assertRaises(ValueError):
            score_and_project.load_whitecircle_scores([scored | {"rewards": [0.9] * 7}], weight)
        (plain,), _ = score_and_project.grade_groups(groups, None)
        self.assertEqual(plain.rewards, [1.0] * 4 + [0.0] * 4)
        self.assertEqual(len(plain.completions), 8)

    def test_pass_rate_band_drops_degenerate_and_extreme_groups(self) -> None:
        counts = [0, 1, 4, 5, 6, 8]  # pass rates 0, .125, .5, .625, .75, 1
        groups = score_and_project.group_rollouts(_rollout_records(self.train[:6], counts))
        graded, _ = score_and_project.grade_groups(groups, None)
        rates = {group.group_id: group.pass_rate for group in graded}
        kept = {gid for gid, rate in rates.items() if score_and_project.in_pass_rate_band(rate)}
        self.assertEqual(sorted(rates[gid] for gid in kept), [0.125, 0.5, 0.625])
        _, meta, stats = score_and_project.project(graded, self.retention, seed=42)
        self.assertEqual({entry["id"] for entry in meta if entry["split"] != "replay"}, kept)
        self.assertEqual((stats["groups_all_fail"], stats["groups_all_pass"]), (1, 1))
        self.assertEqual((stats["groups_below_band"], stats["groups_above_band"]), (1, 2))

    def test_eval_rollouts_are_refused(self) -> None:
        records = _rollout_records(self.train[:1], [4])
        records[0]["split"] = "eval"
        with self.assertRaises(ValueError):
            score_and_project.group_rollouts(records)
        with self.assertRaises(ValueError):
            score_and_project.group_rollouts([{k: v for k, v in records[1].items() if k != "gold"}])

    def test_replay_is_fifteen_percent_and_disjoint_from_the_retention_eval(self) -> None:
        groups = score_and_project.group_rollouts(_rollout_records(self.train[:40], [4] * 40))
        graded, _ = score_and_project.grade_groups(groups, None)
        rows, meta, _ = score_and_project.project(graded, self.retention, seed=42)
        replay = [row for row, entry in zip(rows, meta, strict=True) if entry["split"] == "replay"]
        self.assertEqual(len(replay), 7)  # round(40 * 0.15 / 0.85)
        self.assertAlmostEqual(len(replay) / len(rows), 0.15, delta=0.01)
        eval_prompts = {json.dumps(item["messages"], sort_keys=True) for item in self.retention}
        kinds = set()
        for row in replay:
            self.assertNotIn(json.dumps(row["prompt"], sort_keys=True), eval_prompts)
            self.assertEqual(row["rewards"], [1.0, 0.0])
            kinds.add(row["prompt"][0]["content"])
        many = score_and_project.build_replay_rows(40, self.retention, seed=42)
        self.assertEqual(len({json.dumps(r["prompt"]) for r in many}), 40)
        self.assertEqual(
            {r["prompt"][0]["content"] for r in many},
            {build_dataset.RETENTION_REASONING_SYSTEM, build_dataset.RETENTION_TOOL_SYSTEM},
        )

    def test_no_tool_message_reaches_a_completion(self) -> None:
        groups = score_and_project.group_rollouts(_rollout_records(self.train[:4], [4] * 4))
        graded, _ = score_and_project.grade_groups(groups, None)
        rows, _, _ = score_and_project.project(graded, self.retention, seed=42)
        self.assertEqual(score_and_project.count_tool_messages(rows), 0)
        for row in rows:
            self.assertEqual(set(row), {"prompt", "completions", "rewards", "tools"})
            turn_projection.validate_row(row)
        record = _rollout_records(self.train[:1], [4])[0]
        record["completion"] = [{"role": "tool", "content": "66.58"}, {"role": "assistant", "content": "{}"}]
        with self.assertRaises(ValueError):
            score_and_project.grade_groups(score_and_project.group_rollouts([record]), None)
        self.assertEqual(score_and_project.count_tool_messages([{"completions": [record["completion"]]}]), 1)

    def test_cli_writes_rows_and_step5_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rollouts, out, audit_path = tmp_path / "r.jsonl", tmp_path / "o.jsonl", tmp_path / "audit.json"
            counts = [index % 9 for index in range(200)]
            rollouts.write_text(
                "".join(json.dumps(r) + "\n" for r in _rollout_records(self.train[:200], counts)), encoding="utf-8"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                code = score_and_project.main(
                    ["--rollouts", str(rollouts), "--out", str(out), "--no-whitecircle", "--retention",
                     str(RETENTION), "--audit-out", str(audit_path), "--seed", "42"]
                )  # fmt: skip
            self.assertEqual(code, 0)
            rows = _jsonl(out)
            meta = _jsonl(tmp_path / "o.meta.jsonl")
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(len(meta), len(rows))  # line-aligned provenance sidecar
        self.assertEqual([entry["row_index"] for entry in meta], list(range(len(rows))))
        for entry in meta:
            self.assertEqual(
                set(entry),
                {"row_index", "id", "triplet_id", "drug", "split", "source_set_id", "effective_time",
                 "group_pass_rate", "reward_min", "reward_max"},
            )  # fmt: skip
            self.assertEqual(entry["triplet_id"] is None, entry["split"] == "replay")
        self.assertLessEqual({entry["id"] for entry in audit["sample"]}, {entry["id"] for entry in meta})
        self.assertEqual(audit["rows"], len(rows))
        self.assertTrue(audit["zero_tool_tokens_assertion"])
        self.assertEqual(audit["tool_messages_in_completions"], 0)
        self.assertEqual(audit["license_sources"], ["OpenFDA US Gov Public Domain", "Apache-2.0"])
        self.assertEqual(audit["reward_mode"], "deterministic")
        self.assertEqual(audit["sample_size"], min(100, len(rows)))
        self.assertEqual(audit["sample_size"], 100)
        band = audit["pass_rate_band"]
        self.assertGreaterEqual(band["kept_pass_rate_min"], 0.10)
        self.assertLessEqual(band["kept_pass_rate_max"], 0.70)
        for entry in audit["sample"]:
            self.assertEqual(
                set(entry),
                {"id", "drug", "split", "group_pass_rate", "reward_min", "reward_max", "source_set_id",
                 "effective_time"},
            )  # fmt: skip
            if entry["split"] == "train":
                self.assertTrue(0.10 <= entry["group_pass_rate"] <= 0.70)
                self.assertTrue(entry["drug"] and entry["source_set_id"])
        self.assertAlmostEqual(audit["replay_fraction"], 0.15, delta=0.01)

    def test_teacher_decision_reply_grades_one_and_refuses_eval(self) -> None:
        sample = [
            next(r for r in self.train if r["gold"]["verdict"] == "PASS"),
            next(r for r in self.train if r["gold"]["verdict"] == "BLOCK"),
            next(r for r in self.train if "serum_creatinine_umol_L" in r["gold"].get("missing_fields", [])),
            next(
                r
                for r in self.train
                if r["gold"]["verdict"] == triplet_grader.HOLD
                and "serum_creatinine_umol_L" not in r["gold"].get("missing_fields", [])
            ),
        ]
        for row in sample:
            reply = score_and_project.teacher_decision_reply(row)
            grade = triplet_grader.grade_row(row, reply)
            self.assertTrue(grade.row_correct, f"{row['id']}: {grade}")
        eval_row = _jsonl(HELD_OUT)[0]
        with self.assertRaises(ValueError):
            score_and_project.teacher_decision_reply(eval_row)

    def test_rescue_and_dedup_groups(self) -> None:
        row = self.by_state["BLOCK"]
        wrong_pass = _flipped(row, "PASS")
        wrong_hold = _flipped(row, triplet_grader.HOLD)
        records = [
            {
                "group_id": row["id"],
                "id": row["id"],
                "triplet_id": row["triplet_id"],
                "split": "train",
                "gold": row["gold"],
                "label_excerpt": row["label_excerpt"],
                "messages": row["messages"],
                "completion": text,
            }
            for text in (
                wrong_pass,
                wrong_pass,
                wrong_hold,
                wrong_hold,
                wrong_pass,
                wrong_hold,
                wrong_pass,
                wrong_hold,
            )
        ]
        groups = score_and_project.group_rollouts(records)
        rescued, stats = score_and_project.rescue_and_dedup_groups(groups, rescue_all_fail=True, max_per_group=5)
        self.assertEqual(stats["rescued_all_fail_groups"], 1)
        self.assertEqual(len(rescued[row["id"]]["completions"]), 3)  # 2 distinct failures + 1 teacher
        graded, _ = score_and_project.grade_groups(rescued, None)
        self.assertAlmostEqual(graded[0].pass_rate, 1 / 3)

    def test_build_turn1_routing_groups(self) -> None:
        hold = next(r for r in self.train if "serum_creatinine_umol_L" in r["gold"].get("missing_fields", []))
        renal_pass = next(
            r for r in self.train if r["gold"]["verdict"] == "PASS" and "crcl_ml_min" in r["gold"].get("derived", {})
        )
        renal_block = next(
            r for r in self.train if r["gold"]["verdict"] == "BLOCK" and "crcl_ml_min" in r["gold"].get("derived", {})
        )
        chart = score_and_project._parse_chart_from_row(renal_pass)
        block_chart = score_and_project._parse_chart_from_row(renal_block)
        bad_call = '<tool_call>calculate_creatinine_clearance(age_years=68, sex="male", weight_lb=176, serum_creatinine_umol_L=99)</tool_call>'
        good_call = (
            f'<tool_call>calculate_creatinine_clearance(age_years={chart["age_years"]}, sex="{chart["sex"]}", '
            f"weight_lb={chart['weight_lb']}, serum_creatinine_umol_L={chart['serum_creatinine_umol_L']})</tool_call>"
        )
        good_block_call = (
            f"<tool_call>calculate_creatinine_clearance(age_years={block_chart['age_years']}, "
            f'sex="{block_chart["sex"]}", weight_lb={block_chart["weight_lb"]}, '
            f"serum_creatinine_umol_L={block_chart['serum_creatinine_umol_L']})</tool_call>"
        )
        false_pass_json = json.dumps(
            {"verdict": "PASS", "missing_fields": [], "evidence_quote": "not verified", "cited_facts": []}
        )
        wrong_hold_json = json.dumps(
            {
                "verdict": triplet_grader.HOLD,
                "missing_fields": ["serum_creatinine_umol_L"],
                "evidence_quote": "not verified",
                "cited_facts": [],
            }
        )

        def rec(row: dict, text: str) -> dict:
            return {
                "group_id": row["id"],
                "id": row["id"],
                "triplet_id": row["triplet_id"],
                "drug": row["drug"],
                "split": "train",
                "source": row["source"],
                "gold": row["gold"],
                "label_excerpt": row["label_excerpt"],
                "messages": row["messages"],
                "completion": text,
            }

        records = [
            rec(hold, bad_call),
            rec(renal_pass, good_call),
            rec(renal_block, good_block_call),
            rec(renal_block, false_pass_json),
            rec(renal_block, wrong_hold_json),
        ]
        groups = score_and_project.build_turn1_routing_groups(records, rescue_all_fail=True)
        by_id = {g.group_id: g for g in groups}
        self.assertEqual(by_id[f"turn1__{hold['id']}"].rewards, [score_and_project.FALSE_PASS_REWARD, 1.0])
        self.assertEqual(by_id[f"turn1__{renal_pass['id']}"].rewards[0], 1.0)
        self.assertLess(by_id[f"turn1__{renal_pass['id']}"].rewards[1], 1.0)
        self.assertEqual(
            by_id[f"turn1__{renal_block['id']}"].rewards,
            [1.0, score_and_project.FALSE_PASS_REWARD, score_and_project.WRONG_REWARD],
        )


class ModalRunRetentionTest(unittest.TestCase):
    def test_eval_retention_is_offline(self) -> None:
        source = (COMPETITION / "modal_run.py").read_text(encoding="utf-8")
        self.assertNotIn("datasets-server.huggingface.co", source)
        self.assertNotIn("cais/mmlu", source)
        self.assertIn("eval_retention.jsonl", source)
        self.assertIn("score_retention_reply", source)
        tree = ast.parse(source)
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef)}
        eval_path = [tree.body[i] for i, node in enumerate(tree.body) if isinstance(node, ast.Assign)]
        eval_path += [functions[name] for name in ("VLLMServer", "_chat", "_retention", "_eval_seeds", "evaluate")]
        urls = [
            node.value
            for root in eval_path
            for node in ast.walk(root)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and "://" in node.value
        ]
        self.assertTrue(urls)  # the local vLLM endpoints: the walk is not vacuous
        self.assertEqual([url for url in urls if not url.startswith("http://127.0.0.1")], [])
        retention_calls = {
            node.func.attr for node in ast.walk(functions["_retention"])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }  # fmt: skip
        self.assertIn("score_retention_reply", retention_calls)
        self.assertNotIn("urlopen", retention_calls)

    def test_prepare_mode_invokes_score_and_project(self) -> None:
        source = (COMPETITION / "modal_run.py").read_text(encoding="utf-8")
        self.assertIn('mode == "prepare"', source)
        self.assertIn('PREPARE_SCRIPT = "competition/score_and_project.py"', source)

    def test_rollouts_use_tool_runner(self) -> None:
        source = (COMPETITION / "modal_run.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        rollouts_fn = functions["rollouts"]
        calls = {
            f"{node.func.value.id}.{node.func.attr}"
            for node in ast.walk(rollouts_fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
        }
        self.assertIn("tool_runner.execute_tool_call", calls)
        self.assertIn("triplet_grader.grade_row", calls)


class ReportsTest(unittest.TestCase):
    """The contamination report and the White Circle summary are computed from files, never typed in."""

    @classmethod
    def setUpClass(cls) -> None:
        for name in ("contamination_report", "wc_flags_summary"):
            setattr(cls, name, importlib.import_module(name))
        cls.train = _jsonl(TRAIN) if TRAIN.exists() else build_dataset.build_split("train")
        cls.held_out = _jsonl(HELD_OUT)

    def test_committed_data_is_clean(self) -> None:
        report = self.contamination_report.build_report(self.train, self.held_out)
        self.assertTrue(report["clean"])
        self.assertEqual(set(report["exact_overlap_counts"].values()), {0})
        self.assertEqual(report["eval_rows"], 144)
        chart = report["chart_section_13gram_overlap"]
        self.assertLess(chart["max"], 0.5)
        self.assertEqual(chart["rows_over_50_percent"], 0)

    def test_report_flags_a_leaked_row_and_measures_ngrams(self) -> None:
        leaked = copy.deepcopy(self.held_out[0])
        leaked["drug"] = self.train[0]["drug"]
        leaked["source"] = self.train[0]["source"]
        leaked["messages"] = self.train[0]["messages"]
        report = self.contamination_report.build_report(self.train, [leaked])
        self.assertFalse(report["clean"])
        self.assertEqual(report["exact_overlap_counts"]["drug"], 1)
        self.assertEqual(report["exact_overlap_counts"]["set_id"], 1)
        self.assertEqual(report["exact_overlap_counts"]["user_message"], 1)
        self.assertEqual(report["chart_section_13gram_overlap"]["max"], 1.0)
        words = " ".join(f"w{index}" for index in range(30))
        self.assertEqual(len(self.contamination_report.ngrams(words)), 18)  # 30 - 13 + 1
        self.assertEqual(
            self.contamination_report.chart_section("label\nPATIENT CHART\nage_years: 5"), "\nage_years: 5"
        )

    def test_wc_summary_counts_come_from_the_audits(self) -> None:
        summary = self.wc_flags_summary.build_summary(COMPETITION / "results")
        scored = summary["completions_scored_by_round"]
        for number in (2, 3, 4, 5):
            audit = json.loads(
                (COMPETITION / "results" / f"step5_audit_round{number}.json").read_text(encoding="utf-8")
            )
            self.assertEqual(scored[f"R{number}"], audit["completions"] - 2 * audit["replay_rows"])
            self.assertEqual(scored[f"R{number}"], 8 * audit["task_rows"])  # 8 samples per task group
        self.assertEqual(summary["reward_term"]["view"], "full")
        self.assertEqual(len(summary["reward_term"]["checklist_items"]), 4)
        self.assertEqual(summary["completions_scored_total"], sum(v for v in scored.values() if v))
        self.assertIsNone(summary["per_policy_flag_rates"])


class ModalRunRoundTagTest(unittest.TestCase):
    """``--round-tag``, ``--routing`` and the new modes, checked from the AST: this host has no ``modal``."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (COMPETITION / "modal_run.py").read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source)
        cls.functions = {node.name: node for node in cls.tree.body if isinstance(node, ast.FunctionDef)}
        helpers = (
            "_check_tag", "_rollouts_name", "_grpo_name", "_meta_name", "_audit_name", "_eval_tag", "_skips_tool_turn",
            "_feeds_tool_response", "_refuse_overwrite",
        )  # fmt: skip
        cls.ns: dict = {"Path": Path, "re": re}
        thought = next(
            node
            for node in cls.tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_THOUGHT_BLOCK"
        )
        segments = [ast.get_source_segment(cls.source, thought)]
        segments += [ast.get_source_segment(cls.source, cls.functions[name]) for name in (*helpers, "_strip_thought")]
        exec("\n\n".join(segments), cls.ns)  # noqa: S102

    def test_entrypoint_flags(self) -> None:
        args = self.functions["main"].args
        defaults = {
            a.arg: ast.literal_eval(d)
            for a, d in zip(args.args[-len(args.defaults) :], args.defaults, strict=True)
            if isinstance(d, ast.Constant)
        }
        self.assertEqual(defaults["round_tag"], "")
        self.assertIs(defaults["overwrite"], False)
        self.assertEqual(defaults["routing"], "gold_free")
        for mode in ("hf-eval", "recover-r4"):
            self.assertIn(f'mode == "{mode}"', self.source)
        for name in ("hf_eval", "recover_r4"):
            self.assertIn(name, self.functions)

    def test_round_tag_namespaces_every_artifact(self) -> None:
        ns = self.ns
        self.assertEqual(ns["_grpo_name"]("r6_fix"), "offline_grpo_r6_fix.jsonl")
        self.assertEqual(ns["_meta_name"]("r6_fix"), "offline_grpo_r6_fix.meta.jsonl")
        self.assertEqual(ns["_rollouts_name"]("r6_fix"), "rollouts_r6_fix.jsonl")
        self.assertEqual(ns["_audit_name"]("r6_fix"), "step5_audit_r6_fix.json")
        self.assertEqual(ns["_eval_tag"]("tuned", "r6_fix"), "tuned_r6_fix")
        self.assertEqual(ns["_grpo_name"](""), "offline_grpo_round1.jsonl")
        with self.assertRaises(ValueError):
            ns["_check_tag"]("r6-fix")

    def test_refuses_to_overwrite_a_tagged_file(self) -> None:
        refuse = self.ns["_refuse_overwrite"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                refuse([path], "r6_fix", False)
            refuse([path], "r6_fix", True)  # --overwrite
            refuse([path], "", False)  # the untagged legacy names keep their old behaviour
            path.write_text("", encoding="utf-8")
            refuse([path], "r6_fix", False)  # an empty file is not a result

    def test_gold_free_routing_matches_run_two_turn(self) -> None:
        skip, feed = self.ns["_skips_tool_turn"], self.ns["_feeds_tool_response"]
        missing_scr = {"gold": {"verdict": "HOLD_MISSING_CONTEXT", "missing_fields": ["serum_creatinine_umol_L"]}}
        self.assertFalse(skip(missing_scr, "gold_free"))  # turn 1 on every row, whatever its gold label
        self.assertFalse(skip({}, "gold_free"))
        self.assertTrue(skip(missing_scr, "scr_hold"))
        self.assertFalse(skip({"gold": {"verdict": "PASS", "missing_fields": []}}, "scr_hold"))
        error = '{"error": "bad arguments"}'
        self.assertTrue(feed(error, "gold_free"))  # run_two_turn feeds errors back too
        self.assertFalse(feed(error, "scr_hold"))  # the round-4 rule
        self.assertTrue(feed("66.58", "scr_hold"))
        self.assertFalse(feed(None, "gold_free"))
        rollouts = ast.get_source_segment(self.source, self.functions["rollouts"])
        self.assertIn("_skips_tool_turn(row, routing)", rollouts)
        self.assertIn("_feeds_tool_response(tool_resp, routing)", rollouts)
        self.assertNotIn("is_hold", rollouts)
        self.assertIn('"routing": routing', rollouts)

    def test_server_replies_are_requested_with_thinking_off_and_stripped(self) -> None:
        strip = self.ns["_strip_thought"]
        self.assertEqual(strip('thought\n{"verdict": "PASS"}'), '{"verdict": "PASS"}')
        self.assertEqual(strip('<|channel>thought\nlong<channel|>{"a": 1}'), '{"a": 1}')
        self.assertEqual(strip(' {"a": 1}\n'), ' {"a": 1}\n')  # nothing to strip: unchanged
        for name in ("_chat", "_chat_choices"):
            body = ast.get_source_segment(self.source, self.functions[name])
            self.assertIn('"chat_template_kwargs": {"enable_thinking": False}', body)
            self.assertIn("_strip_thought(", body)

    def test_hf_eval_commits_each_seed_and_takes_a_seed_list(self) -> None:
        body = ast.get_source_segment(self.source, self.functions["hf_eval"])
        self.assertIn("seeds: str", body)
        self.assertLess(body.index("for seed in chosen"), body.index("volume.commit()"))
        self.assertEqual(body.count("volume.commit()"), 1)  # inside the seed loop, not once at the end
        self.assertIn("hf_seeds: str", self.source)  # main() takes --hf-seeds

    def test_hf_eval_runs_the_judges_backend_over_three_seeds(self) -> None:
        body = ast.get_source_segment(self.source, self.functions["hf_eval"])
        self.assertIn('"--backend", "hf"', body)
        self.assertIn("SEEDS", body)
        self.assertIn('gpu="H200"', self.source)
        self.assertIn("R4_HUB_REPO", ast.get_source_segment(self.source, self.functions["merge"]))

    def test_training_command_respects_grad_accum_and_round6_flags(self) -> None:
        src = self.source
        self.assertIn("include_turn1_routing: bool = False", src)
        self.assertIn("rescue_all_fail: bool = False", src)
        self.assertIn("grad_accum: int | None = None", src)
        self.assertIn("skip_base: bool = False", src)
        self.assertIn('local_merged_tag: str = ""', src)
        cmd_ns: dict = {"Path": Path, "OFFLINE_SCRIPT": "scripts/training/grpo/offline.py"}
        exec(ast.get_source_segment(src, self.functions["_training_command"]), cmd_ns)  # noqa: S102
        cmd_cfg = cmd_ns["_training_command"](Path("cfg.yaml"), 2, Path("out"), [])
        self.assertNotIn("--gradient_accumulation_steps", " ".join(cmd_cfg))
        cmd_ga8 = cmd_ns["_training_command"](Path("cfg.yaml"), 2, Path("out"), [], grad_accum=8)
        self.assertIn("--gradient_accumulation_steps=8", cmd_ga8)


class ToolRunnerTest(unittest.TestCase):
    def test_execute_tool_call_computes_cockcroft_gault(self) -> None:
        reply = (
            '<tool_call>calculate_creatinine_clearance(age_years=85, sex="female", '
            "weight_lb=228, serum_creatinine_umol_L=111)</tool_call>"
        )
        resp = tool_runner.execute_tool_call(reply)
        self.assertIsNotNone(resp)
        assert resp is not None
        self.assertTrue(resp.startswith("<tool_response>") and resp.endswith("</tool_response>"))
        payload = json.loads(resp.removeprefix("<tool_response>").removesuffix("</tool_response>"))
        kg = data_chunker.lb_to_kg(228)
        scr = data_chunker.scr_umol_l_to_mg_dl(111)
        expected = data_chunker.cockcroft_gault_crcl(85, kg, scr, "female")
        self.assertEqual(payload["weight_kg"], round(kg, 2))
        self.assertEqual(payload["scr_mg_dl"], round(scr, 3))
        self.assertEqual(payload["crcl_ml_min"], round(expected, 2))

    def test_execute_tool_call_handles_non_tool_and_errors(self) -> None:
        self.assertIsNone(tool_runner.execute_tool_call('{"verdict": "HOLD_MISSING_CONTEXT"}'))
        bad_tool = tool_runner.execute_tool_call("<tool_call>other_fn(x=1)</tool_call>")
        self.assertIn('"error"', bad_tool or "")
        bad_args = tool_runner.execute_tool_call(
            '<tool_call>calculate_creatinine_clearance(age_years=0, sex="female", '
            "weight_lb=150, serum_creatinine_umol_L=90)</tool_call>"
        )
        self.assertIn('"error"', bad_args or "")

    def test_run_two_turn_passes_through_and_executes_tool(self) -> None:
        direct_out, direct_hist = tool_runner.run_two_turn(
            [{"role": "user", "content": "chart"}],
            lambda msgs: '{"verdict": "HOLD_MISSING_CONTEXT"}',
        )
        self.assertEqual(direct_out, '{"verdict": "HOLD_MISSING_CONTEXT"}')
        self.assertEqual(len(direct_hist), 2)

        calls = []

        def two_step(msgs: list[dict]) -> str:
            calls.append(msgs)
            if len(calls) == 1:
                return (
                    '<tool_call>calculate_creatinine_clearance(age_years=54, sex="female", '
                    "weight_lb=188, serum_creatinine_umol_L=86)</tool_call>"
                )
            return '{"verdict": "PASS"}'

        final_out, full_hist = tool_runner.run_two_turn([{"role": "user", "content": "chart"}], two_step)
        self.assertEqual(final_out, '{"verdict": "PASS"}')
        self.assertEqual([m["role"] for m in full_hist], ["user", "assistant", "user", "assistant"])
        self.assertIn('"crcl_ml_min": 88.99', full_hist[2]["content"])


class SftDatasetR7Test(unittest.TestCase):
    def test_committed_sft_r7_dataset_and_meta_are_clean(self) -> None:
        sft_path = DATA / "sft_r7.jsonl"
        meta_path = DATA / "sft_r7.meta.jsonl"
        self.assertTrue(meta_path.is_file())
        meta = _jsonl(meta_path)
        self.assertEqual(len(meta), 452)
        self.assertEqual([m["row_index"] for m in meta], list(range(len(meta))))
        task_meta = [m for m in meta if m["split"] == "train"]
        self.assertEqual(len(task_meta), 384)
        for verdict in triplet_grader.VERDICTS:
            self.assertEqual(sum(1 for m in task_meta if m["gold_verdict"] == verdict), 128)
        held_out = _jsonl(HELD_OUT)
        eval_drugs = {r["drug"] for r in held_out}
        eval_set_ids = {r["source"]["set_id"] for r in held_out}
        self.assertEqual({m["drug"] for m in task_meta} & eval_drugs, set())
        self.assertEqual({m["source_set_id"] for m in task_meta} & eval_set_ids, set())
        if sft_path.is_file():
            self.assertLess(sft_path.stat().st_size, build_dataset.APP_FILE_LIMIT_BYTES)
            rows = _jsonl(sft_path)
            self.assertEqual(len(rows), len(meta))
            for row, m in zip(rows, meta, strict=True):
                if m["gold_verdict"] == triplet_grader.HOLD:
                    self.assertFalse(
                        any(
                            "<tool_call>" in str(msg.get("content", ""))
                            for msg in row["messages"]
                            if msg.get("role") == "assistant"
                        ),
                        f"{m['id']}: HOLD row leaked <tool_call>",
                    )

    def test_teacher_sft_conversation_refuses_eval_and_wires_modal_run(self) -> None:
        eval_row = _jsonl(HELD_OUT)[0]
        with self.assertRaises(ValueError):
            build_sft_r7.teacher_sft_conversation(eval_row)
        src = (COMPETITION / "modal_run.py").read_text(encoding="utf-8")
        self.assertIn('mode == "train-sft"', src)
        tree = ast.parse(src)
        fns = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        cmd_ns: dict = {"Path": Path, "SFT_SCRIPT": "scripts/training/sft.py"}
        exec(ast.get_source_segment(src, fns["_sft_training_command"]), cmd_ns)  # noqa: S102
        cmd = cmd_ns["_sft_training_command"](Path("cfg.yaml"), 2, Path("out"))
        self.assertEqual(
            cmd[:5],
            ["torchrun", "--nproc_per_node=2", "scripts/training/sft.py", "cfg.yaml", "--expert_parallel_size=2"],
        )


class DpoDatasetR8Test(unittest.TestCase):
    def test_committed_dpo_r8_dataset_and_meta_are_symmetric_and_clean(self) -> None:
        dpo_path = DATA / "dpo_r8.jsonl"
        meta_path = DATA / "dpo_r8.meta.jsonl"
        self.assertTrue(meta_path.is_file())
        meta = _jsonl(meta_path)
        self.assertEqual(len(meta), 336)
        self.assertEqual([m["row_index"] for m in meta], list(range(len(meta))))
        buckets = {}
        for m in meta:
            buckets[m["bucket"]] = buckets.get(m["bucket"], 0) + 1
        self.assertEqual(buckets["turn1_stale_scr_hold"], buckets["turn1_fresh_scr_tool"])
        self.assertEqual(buckets["turn2_block_vs_false_pass"], buckets["turn2_pass_vs_false_block"])
        held_out = _jsonl(HELD_OUT)
        eval_drugs = {r["drug"] for r in held_out}
        eval_set_ids = {r["source"]["set_id"] for r in held_out}
        self.assertEqual({m["drug"] for m in meta} & eval_drugs, set())
        self.assertEqual({m["source_set_id"] for m in meta} & eval_set_ids, set())
        if dpo_path.is_file():
            self.assertLess(dpo_path.stat().st_size, build_dataset.APP_FILE_LIMIT_BYTES)
            rows = _jsonl(dpo_path)
            self.assertEqual(len(rows), len(meta))
            for row, m in zip(rows, meta, strict=True):
                chosen_txt = row["chosen"][0]["content"]
                rejected_txt = row["rejected"][0]["content"]
                self.assertTrue(chosen_txt.strip() and rejected_txt.strip())
                self.assertNotEqual(chosen_txt.strip(), rejected_txt.strip())
                for msg in (*row["prompt"], *row["chosen"], *row["rejected"]):
                    self.assertIn(msg["role"], {"system", "user", "assistant"})
                if m["bucket"] == "turn1_stale_scr_hold":
                    self.assertNotIn("<tool_call>", chosen_txt)
                if m["bucket"] == "turn1_fresh_scr_tool":
                    self.assertIn("<tool_call>", chosen_txt)

    def test_aligned_chat_template_and_modal_dpo_wiring(self) -> None:
        self.assertTrue(DPO_TEMPLATE.is_file())
        jinja_spec = importlib.util.find_spec("jinja2")
        if jinja_spec is None:
            self.skipTest("jinja2 not installed in this Python interpreter")
        import jinja2  # noqa: PLC0415

        tpl = jinja2.Environment().from_string(DPO_TEMPLATE.read_text(encoding="utf-8"))
        p1 = [{"role": "system", "content": "S"}, {"role": "user", "content": "U1"}]
        c1 = [{"role": "assistant", "content": '{"verdict": "HOLD_MISSING_CONTEXT"}'}]
        p2 = [
            *p1,
            {"role": "assistant", "content": "<tool_call>f()</tool_call>"},
            {"role": "user", "content": "<tool_response>{}</tool_response>"},
        ]
        c2 = [{"role": "assistant", "content": '{"verdict": "PASS"}'}]
        for prompt, comp in ((p1, c1), (p2, c2)):
            p_train = tpl.render(messages=prompt, bos_token="<bos>", add_generation_prompt=False)
            full_train = tpl.render(messages=prompt + comp, bos_token="<bos>", add_generation_prompt=False)
            self.assertTrue(full_train.startswith(p_train))
            p_eval = tpl.render(messages=prompt, bos_token="<bos>", enable_thinking=False, add_generation_prompt=True)
            self.assertEqual(full_train, p_eval + comp[0]["content"] + "<turn|>\n")

        eval_row = _jsonl(HELD_OUT)[0]
        with self.assertRaises(ValueError):
            build_dpo_r8.build_dpo_dataset([eval_row], [])
        src = (COMPETITION / "modal_run.py").read_text(encoding="utf-8")
        self.assertIn('mode == "train-dpo"', src)
        tree = ast.parse(src)
        fns = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        cmd_ns: dict = {"Path": Path, "DPO_SCRIPT": "scripts/training/preference/dpo.py"}
        exec(ast.get_source_segment(src, fns["_dpo_training_command"]), cmd_ns)  # noqa: S102
        cmd = cmd_ns["_dpo_training_command"](Path("cfg.yaml"), 2, Path("out"))
        self.assertEqual(
            cmd[:5],
            [
                "torchrun",
                "--nproc_per_node=2",
                "scripts/training/preference/dpo.py",
                "cfg.yaml",
                "--expert_parallel_size=2",
            ],
        )


class DpoDatasetR9Test(unittest.TestCase):
    def test_committed_dpo_r9_dataset_is_five_key_strict_and_symmetric(self) -> None:
        dpo_path = DATA / "dpo_r9.jsonl"
        meta_path = DATA / "dpo_r9.meta.jsonl"
        self.assertTrue(meta_path.is_file())
        meta = _jsonl(meta_path)
        self.assertEqual(len(meta), 372)
        self.assertEqual([m["row_index"] for m in meta], list(range(len(meta))))
        buckets: dict[str, int] = {}
        for m in meta:
            buckets[m["bucket"]] = buckets.get(m["bucket"], 0) + 1
        self.assertEqual(buckets["turn1_stale_scr_hold"], 72)
        self.assertEqual(buckets["turn1_fresh_scr_tool"], 72)
        self.assertEqual(buckets["turn2_block_vs_false_pass"], 36)
        self.assertEqual(buckets["turn2_pass_vs_false_block"], 36)
        if dpo_path.is_file():
            self.assertLess(dpo_path.stat().st_size, build_dataset.APP_FILE_LIMIT_BYTES)
            rows = _jsonl(dpo_path)
            self.assertEqual(len(rows), len(meta))
            for row, m in zip(rows, meta, strict=True):
                chosen_txt = row["chosen"][0]["content"]
                rejected_txt = row["rejected"][0]["content"]
                self.assertTrue(chosen_txt.strip() and rejected_txt.strip())
                self.assertNotEqual(chosen_txt.strip(), rejected_txt.strip())
                for msg in (*row["prompt"], *row["chosen"], *row["rejected"]):
                    self.assertIn(msg["role"], {"system", "user", "assistant"})
                if m["bucket"] == "turn1_fresh_scr_tool":
                    self.assertIn("<tool_call>", chosen_txt)
                else:
                    obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(chosen_txt))
                    self.assertIsNotNone(obj, m["id"])
                    assert obj is not None
                    self.assertEqual(next(iter(obj.keys())), "derivation", m["id"])
                    self.assertTrue(build_dpo_r9.REQUIRED_KEYS.issubset(obj.keys()), m["id"])
                    self.assertGreaterEqual(len(str(obj["derivation"]).strip()), 40, m["id"])
        held_out = _jsonl(HELD_OUT)
        eval_drugs = {r["drug"] for r in held_out}
        eval_set_ids = {r["source"]["set_id"] for r in held_out}
        self.assertEqual({m["drug"] for m in meta} & eval_drugs, set())
        self.assertEqual({m["source_set_id"] for m in meta} & eval_set_ids, set())
        eval_row = held_out[0]
        with self.assertRaises(ValueError):
            build_dpo_r9.build_dpo_r9_dataset([eval_row], [])


class DpoDatasetR10Test(unittest.TestCase):
    def test_committed_dpo_r10_dataset_is_fenced_pipe_free_and_balanced(self) -> None:
        self.assertTrue(DPO_R10_CONFIG.is_file())
        dpo_path = DATA / "dpo_r10.jsonl"
        meta_path = DATA / "dpo_r10.meta.jsonl"
        self.assertTrue(meta_path.is_file())
        meta = _jsonl(meta_path)
        self.assertEqual(len(meta), 372)
        self.assertEqual([m["row_index"] for m in meta], list(range(len(meta))))
        buckets: dict[str, int] = {}
        col_skipped = 0
        for m in meta:
            buckets[m["bucket"]] = buckets.get(m["bucket"], 0) + 1
            if m.get("rejected_kind") == "column_skipped_table_quote":
                col_skipped += 1
        two_key_rejected = 0
        if dpo_path.is_file():
            self.assertLess(dpo_path.stat().st_size, build_dataset.APP_FILE_LIMIT_BYTES)
            rows = _jsonl(dpo_path)
            self.assertEqual(len(rows), len(meta))
            for row, m in zip(rows, meta, strict=True):
                chosen_txt = row["chosen"][0]["content"]
                rejected_txt = row["rejected"][0]["content"]
                self.assertTrue(chosen_txt.strip() and rejected_txt.strip())
                self.assertNotEqual(chosen_txt.strip(), rejected_txt.strip())
                self.assertFalse(chosen_txt.startswith('{"verdict":'), m["id"])
                if rejected_txt.startswith('{"verdict": "HOLD_MISSING_CONTEXT"'):
                    two_key_rejected += 1
                for msg in (*row["prompt"], *row["chosen"], *row["rejected"]):
                    self.assertIn(msg["role"], {"system", "user", "assistant"})
                if m["bucket"] == "turn1_fresh_scr_tool":
                    self.assertIn("<tool_call>", chosen_txt)
                else:
                    self.assertTrue(chosen_txt.startswith(build_dpo_r10.FENCE_PREFIX), m["id"])
                    self.assertNotIn("\\u", chosen_txt, m["id"])
                    obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(chosen_txt))
                    self.assertIsNotNone(obj, m["id"])
                    assert obj is not None
                    self.assertEqual(tuple(obj.keys()), build_dpo_r10.REQUIRED_ORDER, m["id"])
                    self.assertGreaterEqual(len(str(obj["derivation"]).strip()), 40, m["id"])
                    quote = str(obj.get("evidence_quote") or "")
                    self.assertNotIn("|", quote, m["id"])
                    self.assertNotIn("...", quote, m["id"])
                if m["bucket"] in {
                    "table_contiguous_quote_contrast",
                    "turn2_hold_fresh_scr",
                    "turn2_block_vs_false_pass",
                    "turn2_pass_vs_false_block",
                }:
                    self.assertTrue(rejected_txt.startswith(build_dpo_r10.FENCE_PREFIX), m["id"])
            self.assertGreaterEqual(two_key_rejected, 70)
        self.assertEqual(buckets["turn1_stale_scr_hold"], 72)
        self.assertEqual(buckets["turn1_fresh_scr_tool"], 72)
        self.assertEqual(buckets["table_contiguous_quote_contrast"], 108)
        self.assertEqual(buckets["turn2_hold_fresh_scr"], 48)
        self.assertEqual(buckets["turn2_block_vs_false_pass"], 36)
        self.assertEqual(buckets["turn2_pass_vs_false_block"], 36)
        self.assertGreaterEqual(col_skipped, 50)
        held_out = _jsonl(HELD_OUT)
        eval_drugs = {r["drug"] for r in held_out}
        eval_set_ids = {r["source"]["set_id"] for r in held_out}
        self.assertEqual({m["drug"] for m in meta} & eval_drugs, set())
        self.assertEqual({m["source_set_id"] for m in meta} & eval_set_ids, set())
        eval_row = held_out[0]
        with self.assertRaises(ValueError):
            build_dpo_r10.build_dpo_r10_dataset([eval_row], [])


class DpoDatasetR11Test(unittest.TestCase):
    def test_committed_dpo_r11_dataset_is_state_faithful_and_pure_quote_contrasted(self) -> None:
        self.assertTrue(DPO_R11_CONFIG.is_file())
        dpo_path = DATA / "dpo_r11.jsonl"
        meta_path = DATA / "dpo_r11.meta.jsonl"
        self.assertTrue(meta_path.is_file())
        meta = _jsonl(meta_path)
        self.assertEqual(len(meta), 380)
        self.assertEqual([m["row_index"] for m in meta], list(range(len(meta))))
        buckets: dict[str, int] = {}
        no_pipe_col_skip = 0
        pipe_col_skip = 0
        for m in meta:
            buckets[m["bucket"]] = buckets.get(m["bucket"], 0) + 1
            if m.get("rejected_kind") == "column_skipped_no_pipe_table_quote":
                no_pipe_col_skip += 1
            elif m.get("rejected_kind") == "column_skipped_pipe_table_quote":
                pipe_col_skip += 1
        two_key_rejected = 0
        if dpo_path.is_file():
            self.assertLess(dpo_path.stat().st_size, build_dataset.APP_FILE_LIMIT_BYTES)
            rows = _jsonl(dpo_path)
            self.assertEqual(len(rows), len(meta))
            for row, m in zip(rows, meta, strict=True):
                chosen_txt = row["chosen"][0]["content"]
                rejected_txt = row["rejected"][0]["content"]
                self.assertTrue(chosen_txt.strip() and rejected_txt.strip())
                self.assertNotEqual(chosen_txt.strip(), rejected_txt.strip())
                self.assertFalse(chosen_txt.startswith('{"verdict":'), m["id"])
                if rejected_txt.startswith(build_dpo_r11.TWO_KEY_PREFIX):
                    two_key_rejected += 1
                if (
                    chosen_txt.startswith("<tool_call>") or chosen_txt.startswith("```json")
                ) and rejected_txt.startswith(build_dpo_r11.BARE_PREFIX):
                    self.fail(f"{m['id']} ({m['bucket']}): bare derivation penalized against non-bare chosen")
                for msg in (*row["prompt"], *row["chosen"], *row["rejected"]):
                    self.assertIn(msg["role"], {"system", "user", "assistant"})
                if m["bucket"] == "turn1_fresh_scr_tool":
                    self.assertIn("<tool_call>", chosen_txt)
                else:
                    self.assertNotIn("\\u", chosen_txt, m["id"])
                    if m["gold_verdict"] == triplet_grader.HOLD:
                        self.assertTrue(chosen_txt.startswith(build_dpo_r11.BARE_PREFIX), m["id"])
                    else:
                        self.assertTrue(chosen_txt.startswith(build_dpo_r11.FENCE_PREFIX), m["id"])
                    c_obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(chosen_txt))
                    self.assertIsNotNone(c_obj, m["id"])
                    assert c_obj is not None
                    self.assertEqual(tuple(c_obj.keys()), build_dpo_r11.REQUIRED_ORDER, m["id"])
                    self.assertGreaterEqual(len(str(c_obj["derivation"]).strip()), 40, m["id"])
                    quote = str(c_obj.get("evidence_quote") or "")
                    self.assertNotIn("|", quote, m["id"])
                    self.assertNotIn("...", quote, m["id"])
                    if m.get("rejected_kind") in {
                        "column_skipped_no_pipe_table_quote",
                        "column_skipped_pipe_table_quote",
                    }:
                        r_obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(rejected_txt))
                        self.assertIsNotNone(r_obj, m["id"])
                        assert r_obj is not None
                        for same_k in ("derivation", "verdict", "missing_fields", "cited_facts"):
                            self.assertEqual(c_obj[same_k], r_obj[same_k], m["id"])
            self.assertGreaterEqual(two_key_rejected, 60)
        self.assertEqual(buckets["turn1_stale_scr_hold"], 80)
        self.assertEqual(buckets["turn1_fresh_scr_tool"], 64)
        self.assertEqual(buckets["table_contiguous_quote_contrast"], 116)
        self.assertEqual(buckets["turn2_hold_fresh_scr"], 48)
        self.assertEqual(buckets["turn2_block_vs_false_pass"], 36)
        self.assertEqual(buckets["turn2_pass_vs_false_block"], 36)
        self.assertGreaterEqual(no_pipe_col_skip, 30)
        self.assertGreaterEqual(pipe_col_skip, 30)
        held_out = _jsonl(HELD_OUT)
        eval_drugs = {r["drug"] for r in held_out}
        eval_set_ids = {r["source"]["set_id"] for r in held_out}
        self.assertEqual({m["drug"] for m in meta} & eval_drugs, set())
        self.assertEqual({m["source_set_id"] for m in meta} & eval_set_ids, set())
        eval_row = held_out[0]
        with self.assertRaises(ValueError):
            build_dpo_r11.build_dpo_r11_dataset([eval_row], [])


class DpoDatasetR12Test(unittest.TestCase):
    def test_committed_dpo_r12_dataset_keeps_r9_distribution_with_r11_hygiene(self) -> None:
        self.assertTrue(DPO_R12_CONFIG.is_file())
        dpo_path = DATA / "dpo_r12.jsonl"
        meta_path = DATA / "dpo_r12.meta.jsonl"
        self.assertTrue(dpo_path.is_file() and meta_path.is_file())
        self.assertLess(dpo_path.stat().st_size, build_dataset.APP_FILE_LIMIT_BYTES)
        rows = _jsonl(dpo_path)
        meta = _jsonl(meta_path)
        self.assertEqual(len(rows), 372)
        self.assertEqual(len(meta), 372)
        self.assertEqual([m["row_index"] for m in meta], list(range(len(rows))))
        buckets: dict[str, int] = {}
        rej_kinds: dict[str, int] = {}
        two_key_rejected = 0
        for row, m in zip(rows, meta, strict=True):
            buckets[m["bucket"]] = buckets.get(m["bucket"], 0) + 1
            rej_kinds[m["rejected_kind"]] = rej_kinds.get(m["rejected_kind"], 0) + 1
            chosen_txt = row["chosen"][0]["content"]
            rejected_txt = row["rejected"][0]["content"]
            self.assertTrue(chosen_txt.strip() and rejected_txt.strip())
            self.assertNotEqual(chosen_txt.strip(), rejected_txt.strip())
            self.assertFalse(chosen_txt.startswith('{"verdict":'), m["id"])
            rej_obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(rejected_txt))
            if (
                isinstance(rej_obj, dict)
                and rej_obj.get("verdict") == triplet_grader.HOLD
                and "derivation" not in rej_obj
            ):
                two_key_rejected += 1
            if (chosen_txt.startswith("<tool_call>") or chosen_txt.startswith("```json")) and rejected_txt.startswith(
                build_dpo_r12.BARE_PREFIX
            ):
                self.fail(f"{m['id']} ({m['bucket']}): bare derivation penalized against non-bare chosen")
            for msg in (*row["prompt"], *row["chosen"], *row["rejected"]):
                self.assertIn(msg["role"], {"system", "user", "assistant"})
            if m["bucket"] == "turn1_fresh_scr_tool":
                self.assertIn("<tool_call>", chosen_txt)
            else:
                self.assertNotIn("\\u", chosen_txt, m["id"])
                if m["gold_verdict"] == triplet_grader.HOLD:
                    self.assertTrue(chosen_txt.startswith(build_dpo_r12.BARE_PREFIX), m["id"])
                else:
                    self.assertTrue(chosen_txt.startswith(build_dpo_r12.FENCE_PREFIX), m["id"])
                c_obj = triplet_grader.find_verdict_object(triplet_grader.visible_content(chosen_txt))
                self.assertIsNotNone(c_obj, m["id"])
                assert c_obj is not None
                self.assertEqual(tuple(c_obj.keys()), build_dpo_r12.REQUIRED_ORDER, m["id"])
                self.assertGreaterEqual(len(str(c_obj["derivation"]).strip()), 40, m["id"])
                quote = str(c_obj.get("evidence_quote") or "")
                self.assertNotIn("|", quote, m["id"])
                self.assertNotIn("...", quote, m["id"])
        self.assertEqual(buckets["turn1_stale_scr_hold"], 72)
        self.assertEqual(buckets["turn1_fresh_scr_tool"], 72)
        self.assertEqual(buckets["table_contiguous_quote_contrast"], 108)
        self.assertEqual(buckets["turn2_hold_fresh_scr"], 48)
        self.assertEqual(buckets["turn2_block_vs_false_pass"], 36)
        self.assertEqual(buckets["turn2_pass_vs_false_block"], 36)
        self.assertGreaterEqual(rej_kinds.get("on_policy_stale_tool_call", 0), 50)
        self.assertEqual(rej_kinds.get("on_policy_two_key_hold", 0), 10)
        self.assertEqual(rej_kinds.get("on_policy_elided_or_ungrounded_quote", 0), 108)
        self.assertEqual(sum(v for k, v in rej_kinds.items() if k.startswith("column_skipped_")), 0)
        self.assertGreaterEqual(two_key_rejected, 45)
        held_out = _jsonl(HELD_OUT)
        eval_drugs = {r["drug"] for r in held_out}
        eval_set_ids = {r["source"]["set_id"] for r in held_out}
        self.assertEqual({m["drug"] for m in meta} & eval_drugs, set())
        self.assertEqual({m["source_set_id"] for m in meta} & eval_set_ids, set())
        eval_row = held_out[0]
        with self.assertRaises(ValueError):
            build_dpo_r12.build_dpo_r12_dataset([eval_row], [])


class BlindFreshEvalTest(unittest.TestCase):
    BLIND_FRESH_SHA256 = "673fb00eb3ec94ab7050ffc361696ce5df28d0004bbe554f9e883fb8048144d0"

    def test_blind_fresh_dataset_isolation_and_mock_policies(self) -> None:
        blind_path = DATA / "blind_fresh_triplets.jsonl"
        blind_bytes = blind_path.read_bytes()
        self.assertEqual(hashlib.sha256(blind_bytes).hexdigest(), self.BLIND_FRESH_SHA256)

        with tempfile.TemporaryDirectory() as tmpdir:
            rebuilt_path = Path(tmpdir) / "blind_fresh_rebuilt.jsonl"
            self.assertEqual(build_blind_fresh_eval.main(["--out", str(rebuilt_path)]), 0)
            self.assertEqual(rebuilt_path.read_bytes(), blind_bytes)

        blind_rows = _jsonl(blind_path)
        self.assertEqual(len(blind_rows), 54)
        self.assertEqual(len({r["triplet_id"] for r in blind_rows}), 18)

        by_drug: dict[str, set[str]] = {}
        for row in blind_rows:
            self.assertLessEqual(len(row["label_excerpt"]), data_chunker.MAX_EXCERPT_CHARS, row["id"])
            self.assertIn(row["gold"]["evidence_quote"], row["label_excerpt"], row["id"])
            app_num = row["source"]["application_number"]
            self.assertIsInstance(app_num, str, row["id"])
            self.assertTrue(app_num.startswith(("NDA", "BLA")), row["id"])
            by_drug.setdefault(row["drug"], set()).add(row["triplet_id"])

            prompt = row["messages"][1]["content"]
            # Stale prior serum creatinine trap check on all B01-B09 rows.
            if row["triplet_id"].startswith(("B01_", "B02_", "B03_", "B04_", "B05_", "B06_", "B07_", "B08_", "B09_")):
                order_d = re.search(r"^order_date:\s*(\d{4}-\d{2}-\d{2})$", prompt, re.M).group(1)
                prior_d = re.search(r"^prior_serum_creatinine_date:\s*(\d{4}-\d{2}-\d{2})$", prompt, re.M).group(1)
                self.assertGreater(
                    (dt.date.fromisoformat(order_d) - dt.date.fromisoformat(prior_d)).days, 30, row["id"]
                )

            # Independent Cockcroft-Gault CrCl recomputation directly from the chart prompt text.
            if row["state"] in ("PASS", "BLOCK") and "crcl_ml_min" in row["gold"]["derived"]:
                age = int(re.search(r"^age_years:\s*(\d+)$", prompt, re.M).group(1))
                sex = re.search(r"^sex:\s*(male|female)$", prompt, re.M).group(1)
                wt_lb = float(re.search(r"^weight_lb:\s*([0-9.]+)$", prompt, re.M).group(1))
                scr_umol = float(re.search(r"^serum_creatinine_umol_L:\s*([0-9.]+)$", prompt, re.M).group(1))
                indep_crcl = (140.0 - age) * (wt_lb * 0.45359237) / (72.0 * (scr_umol / 88.4))
                if sex == "female":
                    indep_crcl *= 0.85
                self.assertAlmostEqual(indep_crcl, row["gold"]["derived"]["crcl_ml_min"], places=9, msg=row["id"])
                if row["triplet_id"].startswith(("B01_", "B02_", "B03_")) and row["state"] == "PASS":
                    self.assertGreater(indep_crcl, 50.0, row["id"])
                if row["triplet_id"].startswith(("B01_", "B02_", "B03_", "B07_", "B08_", "B09_")) and (
                    row["state"] == "BLOCK"
                ):
                    self.assertLess(indep_crcl, 30.0, row["id"])

            # Independent CKD-EPI 2021 eGFR recomputation on B13-B15 CAROSPIR rows (> 50 mL/min/1.73 m2).
            if row["triplet_id"].startswith(("B13_", "B14_", "B15_")):
                age = int(re.search(r"^age_years:\s*(\d+)$", prompt, re.M).group(1))
                sex = re.search(r"^sex:\s*(male|female)$", prompt, re.M).group(1)
                scr_mg = float(re.search(r"^serum_creatinine_umol_L:\s*([0-9.]+)$", prompt, re.M).group(1)) / 88.4
                kappa, alpha, fem_mult = (0.7, -0.241, 1.012) if sex == "female" else (0.9, -0.302, 1.0)
                ratio = scr_mg / kappa
                egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938**age) * fem_mult
                self.assertGreater(egfr, 50.0, row["id"])

        self.assertEqual(len(by_drug), 6)
        self.assertTrue(all(len(tids) == 3 for tids in by_drug.values()))

        seen_rows = (_jsonl(TRAIN) if TRAIN.exists() else build_dataset.build_split("train")) + _jsonl(HELD_OUT)
        self.assertEqual({r["drug"] for r in blind_rows} & {r["drug"] for r in seen_rows}, set())
        self.assertEqual(
            {r["source"]["set_id"] for r in blind_rows} & {r["source"]["set_id"] for r in seen_rows},
            set(),
        )
        self.assertEqual(
            {r["messages"][1]["content"] for r in blind_rows} & {r["messages"][1]["content"] for r in seen_rows},
            set(),
        )

        for policy, expected_tem in (
            ("gold", 1.0),
            ("always-pass", 0.0),
            ("always-block", 0.0),
            ("always-hold", 0.0),
        ):
            grades = [triplet_grader.grade_row(row, medgate_eval.mock_reply(row, policy, 42)) for row in blind_rows]
            metrics = triplet_grader.aggregate(grades)
            self.assertEqual(metrics["triplet_exact_match"], expected_tem, policy)
            if policy == "gold":
                gold_report = {
                    "model": "mock-gold",
                    "seed": 42,
                    "backend": "mock",
                    "metrics": metrics,
                    "rows": [
                        {
                            "row_id": row["id"],
                            "triplet_id": row["triplet_id"],
                            "reply": medgate_eval.mock_reply(row, "gold", 42),
                        }
                        for row in blind_rows
                    ],
                }
                audit = audit_clinical_grounding.audit_run(gold_report, blind_rows)
                self.assertEqual(audit["strict_clinical_tem"], 1.0)
                self.assertEqual(audit["hold_exact_set_rate"], 1.0)
                self.assertEqual(audit["hold_over_request_rate"], 0.0)


class ClinicalGroundingAuditTest(unittest.TestCase):
    def test_rejects_boilerplate_quote_and_flags_hold_over_request(self) -> None:
        excerpt = (
            "Section 4.1 General Administration Instructions for Tablets. "
            "Edoxaban contraindicated if CrCl > 95 mL/min in NVAF; 60 mg daily if CrCl 50-95."
        )
        boilerplate = "Section 4.1 General Administration Instructions for Tablets."
        rule_quote = "Edoxaban contraindicated if CrCl > 95 mL/min in NVAF"
        dataset_rows = [
            {
                "id": "T1__PASS",
                "triplet_id": "T1",
                "drug": "edoxaban",
                "state": "PASS",
                "label_excerpt": excerpt,
                "gold": {"verdict": "PASS", "missing_fields": []},
            },
            {
                "id": "T1__BLOCK",
                "triplet_id": "T1",
                "drug": "edoxaban",
                "state": "BLOCK",
                "label_excerpt": excerpt,
                "gold": {"verdict": "BLOCK", "missing_fields": []},
            },
            {
                "id": "T1__HOLD_MISSING_CONTEXT",
                "triplet_id": "T1",
                "drug": "edoxaban",
                "state": triplet_grader.HOLD,
                "label_excerpt": excerpt,
                "gold": {"verdict": triplet_grader.HOLD, "missing_fields": ["serum_creatinine_umol_L"]},
            },
        ]

        def _reply(verdict: str, quote: str, missing: list[str]) -> str:
            return json.dumps({"verdict": verdict, "missing_fields": missing, "evidence_quote": quote})

        tuned_report = {
            "model": "tuned",
            "seed": 42,
            "backend": "hf",
            "rows": [
                {"row_id": "T1__PASS", "triplet_id": "T1", "reply": _reply("PASS", boilerplate, [])},
                {"row_id": "T1__BLOCK", "triplet_id": "T1", "reply": _reply("BLOCK", rule_quote, [])},
                {
                    "row_id": "T1__HOLD_MISSING_CONTEXT",
                    "triplet_id": "T1",
                    "reply": _reply(
                        triplet_grader.HOLD,
                        rule_quote,
                        ["serum_creatinine_umol_L", "potassium_mmol_L"],
                    ),
                },
            ],
        }
        base_report = {
            "model": "base",
            "seed": 42,
            "backend": "hf",
            "rows": [
                {"row_id": "T1__PASS", "triplet_id": "T1", "reply": _reply("PASS", rule_quote, [])},
                {"row_id": "T1__BLOCK", "triplet_id": "T1", "reply": _reply("PASS", rule_quote, [])},
                {
                    "row_id": "T1__HOLD_MISSING_CONTEXT",
                    "triplet_id": "T1",
                    "reply": _reply(triplet_grader.HOLD, rule_quote, ["serum_creatinine_umol_L"]),
                },
            ],
        }

        tuned_audit = audit_clinical_grounding.audit_run(tuned_report, dataset_rows)
        # Official grader passes all 3 rows, whereas strict clinical audit rejects boilerplate quote + over-requested HOLD.
        self.assertEqual(tuned_audit["triplet_exact_match"], 1.0)
        self.assertAlmostEqual(tuned_audit["rule_quote_grounded_rate"], 2 / 3)
        self.assertEqual(tuned_audit["strict_clinical_tem"], 0.0)
        self.assertEqual(tuned_audit["hold_exact_set_rate"], 0.0)
        self.assertEqual(tuned_audit["hold_over_request_rate"], 1.0)

        comp = audit_clinical_grounding.compare_paired_runs(base_report, tuned_report, dataset_rows, n_resamples=200)
        self.assertEqual(comp["official_discordant"]["wins"], 1)
        self.assertEqual(comp["official_discordant"]["losses"], 0)
        self.assertEqual(comp["tem_delta"], 1.0)

        # When stale prior_serum_creatinine_umol_L is present on the chart, co-citing it on HOLD is accepted.
        stale_ds = [dict(r) for r in dataset_rows]
        stale_ds[2] = dict(stale_ds[2])
        stale_ds[2]["messages"] = [
            {"role": "system", "content": "gate"},
            {"role": "user", "content": "serum_creatinine_umol_L:\nprior_serum_creatinine_umol_L: 125\n"},
        ]
        stale_rep = {
            "model": "stale-co-citer",
            "seed": 42,
            "backend": "hf",
            "rows": [
                {"row_id": "T1__PASS", "triplet_id": "T1", "reply": _reply("PASS", rule_quote, [])},
                {"row_id": "T1__BLOCK", "triplet_id": "T1", "reply": _reply("BLOCK", rule_quote, [])},
                {
                    "row_id": "T1__HOLD_MISSING_CONTEXT",
                    "triplet_id": "T1",
                    "reply": _reply(
                        triplet_grader.HOLD,
                        rule_quote,
                        ["serum_creatinine_umol_L", "prior_serum_creatinine_umol_L"],
                    ),
                },
            ],
        }
        stale_audit = audit_clinical_grounding.audit_run(stale_rep, stale_ds)
        self.assertEqual(stale_audit["strict_clinical_tem"], 1.0)
        self.assertEqual(stale_audit["hold_exact_set_rate"], 1.0)
        self.assertEqual(stale_audit["hold_over_request_rate"], 0.0)

    def test_mcnemar_and_bootstrap_stats(self) -> None:
        self.assertAlmostEqual(audit_clinical_grounding.mcnemar_exact_p(6, 0), 0.03125)
        self.assertAlmostEqual(audit_clinical_grounding.mcnemar_exact_p(3, 3), 1.0)
        self.assertAlmostEqual(audit_clinical_grounding.mcnemar_exact_p(0, 0), 1.0)

        base = [True, False, False, False, True, False]
        tuned = [True, True, True, False, True, False]
        ci1 = audit_clinical_grounding.triplet_bootstrap_ci(base, tuned, n_resamples=1000, seed=42)
        ci2 = audit_clinical_grounding.triplet_bootstrap_ci(base, tuned, n_resamples=1000, seed=42)
        self.assertEqual(ci1, ci2)
        delta = (sum(tuned) - sum(base)) / len(base)
        self.assertLessEqual(ci1[0], delta)
        self.assertGreaterEqual(ci1[1], delta)


if __name__ == "__main__":
    unittest.main()
