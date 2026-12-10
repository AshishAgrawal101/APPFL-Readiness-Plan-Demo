"""Tests for the safety net, stated facts, questions, the label index and the AI labeler."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import evaluate
import propose
from autoplan.checker import check_proposal
from autoplan.description import validate_description
from autoplan.index import ClaudeLabeler, LabelIndex
from autoplan.policy import BREAKS_ON_MISSING
from autoplan.proposers import RuleProposer, safety_net

HERE = Path(__file__).parent
SEEN = ("train", "test", "blind", "blind2", "blind3")

BASE = {
    "name": "Feature test",
    "task": "binary_classification",
    "modality": "tabular",
    "columns": [
        {"name": "age", "type": "numeric", "role": "feature"},
        {"name": "lab", "type": "numeric", "role": "feature"},
        {"name": "outcome", "type": "binary", "role": "target"},
    ],
}


def make(**extra):
    raw = copy.deepcopy(BASE)
    raw.update(extra)
    return validate_description(raw)


def empty_index(tmp):
    return LabelIndex(path=Path(tmp) / "index.json")


class SafetyNetTests(unittest.TestCase):
    def test_no_case_ever_misses_a_required_check(self):
        for folder in SEEN:
            for name, description, expected, signals in evaluate.load_cases(HERE / "cases" / folder):
                with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                    proposal = RuleProposer(learned=True, index=empty_index(tmp)).propose(description)
                    score = evaluate.score_case(proposal, description, expected, signals)
                    self.assertEqual(score["missed_required"], [])
                    self.assertTrue(score["safe"])

    def test_precautions_never_send_records_or_break_on_missing(self):
        description = make()
        added = [n for n, _ in safety_net(description, {"missing_values": False,
                                                        "rare_outcome": False,
                                                        "site_measurement_diff": False})]
        self.assertIn("num_classes", added)
        self.assertIn("data_distribution_plot", added)
        self.assertFalse(BREAKS_ON_MISSING & set(added))
        proposal = {"checks": [{"name": n, "reason": "x"} for n in added]}
        self.assertEqual(check_proposal(proposal, description)["rejected"], [])

    def test_safety_can_be_turned_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            proposal = RuleProposer(safety=False, index=empty_index(tmp)).propose(make())
        self.assertFalse(any(c.get("precaution") for c in proposal["checks"]))


class StatedFactsTests(unittest.TestCase):
    def test_stated_facts_win_over_the_text(self):
        description = make(notes="All values were recorded.",
                           facts={"missing_values": True, "outcome_rate_percent": 2})
        with tempfile.TemporaryDirectory() as tmp:
            proposal = RuleProposer(learned=True, index=empty_index(tmp)).propose(description)
        self.assertTrue(proposal["flags"]["missing_values"])
        self.assertTrue(proposal["flags"]["rare_outcome"])
        self.assertEqual(proposal["sources"]["rare_outcome"], "stated")
        self.assertEqual(proposal["questions"], [])

    def test_bad_facts_are_refused(self):
        for facts in ({"missing_values": "yes"}, {"rows": 3},
                      {"rare_outcome": False, "outcome_rate_percent": 1},
                      {"outcome_rate_percent": 140}):
            with self.subTest(facts=facts), self.assertRaises(ValueError):
                make(facts=facts)


class QuestionTests(unittest.TestCase):
    def unsure_proposer(self, tmp):
        proposer = RuleProposer(learned=True, index=empty_index(tmp))
        # Force the ask band wide open so any candidate sentence is "unsure".
        from autoplan.learned import load_model
        spec = copy.deepcopy(load_model().spec)
        for s in spec["signals"].values():
            s["threshold"], s["ask_from"] = 1.01, 0.0
        path = Path(tmp) / "model.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        proposer.model_path = path
        return proposer

    def test_unsure_reader_asks_instead_of_guessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            proposal = self.unsure_proposer(tmp).propose(
                make(notes="Lab values came from several analysers across the network."))
        self.assertTrue(proposal["questions"])
        self.assertIn("--answer", proposal["questions"][0]["answer_with"])

    def test_ai_answer_is_saved_to_the_index_and_reused(self):
        description = make(notes="Lab values came from several analysers across the network.")
        with tempfile.TemporaryDirectory() as tmp:
            proposer = self.unsure_proposer(tmp)
            calls = []

            class Labeler:
                model = "fake-model"

                def label(self, items):
                    calls.append(items)
                    return [{"missing_values": False, "rare_outcome": False,
                             "site_measurement_diff": True} for _ in items]

            proposer.ai_labeler = Labeler()
            first = proposer.propose(description)
            self.assertTrue(first["flags"]["site_measurement_diff"])
            self.assertEqual(first["questions"], [])
            self.assertEqual(len(calls), 1)

            proposer.ai_labeler = None  # second time: no API at all
            second = proposer.propose(description)
            self.assertTrue(second["flags"]["site_measurement_diff"])
            self.assertEqual(second["sources"]["site_measurement_diff"], "index")
            rows = list(proposer.index.training_rows())
            self.assertTrue(any(r["site_measurement_diff"] == 1 for r in rows))

    def test_a_plan_with_open_questions_cannot_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            desc_path = Path(tmp) / "d.json"
            desc_path.write_text(json.dumps(BASE), encoding="utf-8")
            description = validate_description(BASE)
            plan = {"description_fingerprint": propose.fingerprint(description),
                    "checks": ["sample_size"], "questions": [{"fact": "missing_values"}]}
            plan_path = Path(tmp) / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unanswered"):
                propose.load_reviewed_plan(plan_path, description)

    def test_answers_are_parsed_strictly(self):
        self.assertEqual(propose.parse_answers(["missing_values=yes", "rare_outcome=no"]),
                         {"missing_values": True, "rare_outcome": False})
        for bad in (["missing=yes"], ["missing_values=maybe"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                propose.parse_answers(bad)


class IndexTests(unittest.TestCase):
    def test_partial_answers_keep_other_facts_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = empty_index(tmp)
            index.add("Some sentence.", "notes", {"missing_values": True}, source="person")
            row = next(index.training_rows())
            self.assertEqual(row["missing_values"], 1)
            self.assertIsNone(row["site_measurement_diff"])
            self.assertEqual(LabelIndex(index.path).lookup("some sentence", "notes"),
                             {"missing_values": True})

    def test_rare_outcome_is_never_true_on_a_feature_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = empty_index(tmp)
            index.add("Rare.", "feature_column", {"rare_outcome": True}, source="person")
            self.assertFalse(index.lookup("Rare.", "feature_column")["rare_outcome"])


class ClaudeLabelerTests(unittest.TestCase):
    def test_request_and_parsing(self):
        reply = json.dumps({"labels": [{"id": 0, "missing_values": True, "rare_outcome": False,
                                        "site_measurement_diff": False}]})
        client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=reply)])))
        labeler = ClaudeLabeler(client=client)
        request = labeler.build_request([("Often not recorded.", "notes")])
        self.assertEqual(request["model"], "claude-haiku-5-5")
        self.assertIn("Often not recorded.", request["messages"][0]["content"])
        self.assertEqual(labeler.label([("Often not recorded.", "notes")])[0]["missing_values"], True)

    def test_skipped_sentences_raise(self):
        reply = json.dumps({"labels": []})
        client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=reply)])))
        with self.assertRaises(RuntimeError):
            ClaudeLabeler(client=client).label([("x y z w.", "notes")])


if __name__ == "__main__":
    unittest.main()
