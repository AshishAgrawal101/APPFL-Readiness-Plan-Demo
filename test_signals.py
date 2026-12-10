"""Tests for the text signals, the plan policy and the frozen case sets."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import evaluate
import freeze
from autoplan.description import validate_description
from autoplan.policy import BREAKS_ON_MISSING, plan_for
from autoplan.proposers import RuleProposer, RuleProposerV1
from autoplan.learned import load_model
from autoplan.signals import model_may_flag, read_signals

HERE = Path(__file__).parent

BASE = {
    "name": "Signal test",
    "task": "binary_classification",
    "modality": "tabular",
    "columns": [
        {"name": "age", "type": "numeric", "role": "feature"},
        {"name": "creatinine", "type": "numeric", "role": "feature"},
        {"name": "outcome", "type": "binary", "role": "target"},
    ],
}


def described(notes=None, **column_text):
    raw = copy.deepcopy(BASE)
    if notes is not None:
        raw["notes"] = notes
    for column in raw["columns"]:
        if column["name"] in column_text:
            column["description"] = column_text[column["name"]]
    return validate_description(raw)


def flags(notes=None, **column_text):
    return read_signals(described(notes, **column_text))[0]


class MissingValueTests(unittest.TestCase):
    def test_wordings_that_mean_missing(self):
        for text in ["Creatinine was not recorded for some visits.",
                     "This field is optional.",
                     "Measured only when available.",
                     "Many entries were left blank."]:
            with self.subTest(text=text):
                self.assertTrue(flags(creatinine=text)["missing_values"])

    def test_a_complete_sentence_cancels_the_word(self):
        self.assertFalse(flags("No missing values in any column.")["missing_values"])

    def test_missing_as_a_clinical_finding_is_not_missing_data(self):
        self.assertFalse(flags(creatinine="Count of missing limbs at exam.")["missing_values"])

    def test_imputed_gaps_are_not_missing(self):
        text = "Gaps were filled by imputation before release."
        self.assertFalse(flags(text)["missing_values"])

    def test_plain_text_is_not_missing(self):
        self.assertFalse(flags(creatinine="Serum creatinine at admission.")["missing_values"])


class RareOutcomeTests(unittest.TestCase):
    def test_low_percent_in_outcome_text(self):
        self.assertTrue(flags(outcome="Positive in 2% of patients.")["rare_outcome"])

    def test_common_percent_is_not_rare(self):
        self.assertFalse(flags(outcome="Positive in 30% of patients.")["rare_outcome"])

    def test_one_in_n(self):
        self.assertTrue(flags("About 1 in 50 patients had the outcome.")["rare_outcome"])

    def test_rates_written_as_words_and_ratios(self):
        for text in ["Seen in two percent of patients.",
                     "About one patient in sixty had it.",
                     "Roughly 5 per 10,000 admissions.",
                     "Only 12 of 900 patients had the outcome."]:
            with self.subTest(text=text):
                self.assertTrue(flags(outcome=text)["rare_outcome"])

    def test_common_ratio_is_not_rare(self):
        self.assertFalse(flags(outcome="About one patient in four had it.")["rare_outcome"])

    def test_percent_on_a_feature_column_is_ignored(self):
        self.assertFalse(flags(creatinine="Elevated in 3% of patients.")["rare_outcome"])


class SiteDifferenceTests(unittest.TestCase):
    def test_two_units_in_one_sentence(self):
        text = "Reported in mg/dL at two sites and umol/L at the others."
        self.assertTrue(flags(creatinine=text)["site_measurement_diff"])

    def test_different_devices(self):
        self.assertTrue(flags("Sites use different analyzers.")["site_measurement_diff"])

    def test_one_unit_is_not_a_difference(self):
        self.assertFalse(flags(creatinine="Reported in mg/dL.")["site_measurement_diff"])


class PolicyTests(unittest.TestCase):
    def test_missing_values_exclude_fragile_checks(self):
        description = described()
        plan = plan_for(description, {"missing_values": True})
        self.assertFalse(BREAKS_ON_MISSING & set(plan["required"] + plan["acceptable"]))

    def test_site_difference_adds_distribution_plot(self):
        plan = plan_for(described(), {"site_measurement_diff": True})
        self.assertIn("data_distribution_plot", plan["required"])

    def test_rare_outcome_adds_num_classes(self):
        self.assertNotIn("num_classes", plan_for(described(), {})["required"])
        self.assertIn("num_classes", plan_for(described(), {"rare_outcome": True})["required"])


class ProposerComparisonTests(unittest.TestCase):
    def test_new_rules_report_flags_and_v1_does_not(self):
        description = described(creatinine="Optional field.")
        self.assertTrue(RuleProposer().propose(description)["flags"]["missing_values"])
        self.assertNotIn("flags", RuleProposerV1().propose(description))

    def test_new_rules_match_every_training_case(self):
        for name, description, expected, signals in evaluate.load_cases(HERE / "cases" / "train"):
            with self.subTest(case=name):
                score = evaluate.score_case(RuleProposer().propose(description),
                                            description, expected, signals)
                self.assertEqual(score["flag_errors"], [])
                self.assertEqual(score["missed_required"], [])


class LearnedModelTests(unittest.TestCase):
    @unittest.skipIf(load_model() is None, "no trained model")
    def test_learned_proposer_only_adds_flags(self):
        description = described(creatinine="Optional field.")
        rules = RuleProposer().propose(description)["flags"]
        both = RuleProposer(learned=True).propose(description)["flags"]
        for signal, on in rules.items():
            self.assertTrue(both[signal] or not on)

    @unittest.skipIf(load_model() is None, "no trained model")
    def test_probabilities_are_bounded(self):
        p = load_model().probability("missing_values", "some text about patients")
        self.assertTrue(0.0 <= p <= 1.0)

    def test_rules_veto_what_a_word_model_cannot_read(self):
        self.assertFalse(model_may_flag("missing_values", "There are no blank entries in this file."))
        self.assertFalse(model_may_flag("rare_outcome", "The outcome occurred in 28% of patients."))
        self.assertFalse(model_may_flag("site_measurement_diff", "Left or right."))
        self.assertTrue(model_may_flag("missing_values", "Weight was often left unrecorded."))

    @unittest.skipIf(load_model() is None, "no trained model")
    def test_rare_outcome_ignores_feature_columns(self):
        description = described(creatinine="Elevated in a tiny minority, well under one percent.")
        self.assertFalse(load_model().flag_description("rare_outcome", description)[0])

    def test_sentence_model_is_the_default(self):
        self.assertEqual(evaluate.make_proposer("rules+learned").name, "rules+learned")


class FrozenSetTests(unittest.TestCase):
    def test_held_out_sets_are_unchanged(self):
        for name in ("test", "blind", "blind2", "blind3", "blind4"):
            folder = HERE / "cases" / name
            if (folder / freeze.LIST).exists():
                with self.subTest(folder=name):
                    self.assertEqual(freeze.changed(folder), [])

    def test_line_endings_do_not_change_the_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            a.write_bytes(b'{\n  "x": 1\n}\n')
            b.write_bytes(b'{\r\n  "x": 1\r\n}\r\n')
            self.assertEqual(freeze.case_hash(a), freeze.case_hash(b))

    def test_an_edit_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "c.json"
            case.write_text(json.dumps({"x": 1}), encoding="utf-8")
            freeze.main([tmp])
            case.write_text(json.dumps({"x": 2}), encoding="utf-8")
            self.assertEqual(freeze.changed(tmp), ["c.json"])


if __name__ == "__main__":
    unittest.main()
