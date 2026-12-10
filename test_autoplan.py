"""Tests for description checking, plan checking, proposers and the CLI.

None of these need APPFL or Claude API credentials; the Claude proposer is
tested with a fake client.
"""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import evaluate
import propose
from autoplan.catalog import CHECKS, INDIVIDUAL_VALUES, RAW_RECORDS
from autoplan.checker import appfl_dr_metrics, check_proposal
from autoplan.description import validate_description
from autoplan.proposers import ClaudeProposer, RuleProposer

HERE = Path(__file__).parent
CASES = HERE / "cases" / "train"
BINARY = {
    "name": "Test cohort",
    "task": "binary_classification",
    "modality": "tabular",
    "columns": [
        {"name": "age", "type": "numeric", "role": "feature"},
        {"name": "sex", "type": "binary", "role": "subgroup"},
        {"name": "outcome", "type": "binary", "role": "target"},
    ],
}


def plan_of(*names):
    return {"checks": [{"name": n, "reason": "test"} for n in names]}


class DescriptionTests(unittest.TestCase):
    def test_valid_description_is_copied_and_cleaned(self):
        result = validate_description(BINARY)
        self.assertEqual(result["columns"][0], {"name": "age", "type": "numeric", "role": "feature"})
        self.assertIsNot(result["columns"], BINARY["columns"])

    def test_rejects_fields_that_could_carry_records(self):
        for field in ("rows", "sample", "data", "examples"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_description({**BINARY, field: [[63, 1, 0]]})

    def test_rejects_example_values_on_columns(self):
        bad = copy.deepcopy(BINARY)
        bad["columns"][0]["values"] = [63, 71]
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            validate_description(bad)

    def test_rejects_wrong_roles_for_task(self):
        no_target = {**BINARY, "columns": BINARY["columns"][:2]}
        unsupervised_with_target = {**BINARY, "task": "unsupervised"}
        survival_without_time = {**BINARY, "task": "time_to_event"}
        for bad in (no_target, unsupervised_with_target, survival_without_time):
            with self.subTest(bad=bad["task"]), self.assertRaises(ValueError):
                validate_description(bad)

    def test_rejects_bad_types_and_duplicates(self):
        cases = [
            {**BINARY, "task": "segmentation"},
            {**BINARY, "modality": "audio"},
            {**BINARY, "columns": []},
            {**BINARY, "columns": BINARY["columns"] + [BINARY["columns"][0]]},
            {**BINARY, "columns": [{**BINARY["columns"][0], "type": "float"}] + BINARY["columns"][1:]},
            {**BINARY, "notes": "x" * 601},
            "not an object",
        ]
        for bad in cases:
            with self.subTest(bad=str(bad)[:60]), self.assertRaises(ValueError):
                validate_description(bad)

    def test_every_case_file_is_valid(self):
        cases = evaluate.load_cases(CASES)
        self.assertEqual(len(cases), 14)


class CheckerTests(unittest.TestCase):
    def setUp(self):
        self.description = validate_description(BINARY)

    def test_keeps_valid_checks_in_order(self):
        result = check_proposal(plan_of("class_imbalance", "sample_size"), self.description)
        self.assertEqual(result["checks"], ["class_imbalance", "sample_size"])
        self.assertEqual(result["rejected"], [])

    def test_drops_with_reasons(self):
        proposal = plan_of("sample_size", "send_patient_rows", "sample_size",
                           "data_sample_plot", "feature_space_distribution",
                           "data_range", "brisque")
        result = check_proposal(proposal, self.description)
        self.assertEqual(result["checks"], ["sample_size"])
        why = {r["name"]: r["why"] for r in result["rejected"][1:]}
        self.assertIn("not an APPFL", result["rejected"][0]["why"])
        self.assertIn("twice", result["rejected"][1]["why"])
        self.assertIn("sends records", why["data_sample_plot"])
        self.assertIn("sends records", why["feature_space_distribution"])
        self.assertIn("explicit permission", why["data_range"])
        self.assertIn("image", why["brisque"])

    def test_raw_records_never_pass_even_with_permission(self):
        for name, check in CHECKS.items():
            if check.sends == RAW_RECORDS:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    check_proposal(plan_of(name), self.description, allow_individual_values=True)

    def test_individual_values_pass_only_with_permission(self):
        names = [n for n, c in CHECKS.items() if c.sends == INDIVIDUAL_VALUES]
        self.assertTrue(names)
        result = check_proposal(plan_of(*names), self.description, allow_individual_values=True)
        self.assertEqual(result["checks"], names)

    def test_label_checks_need_matching_task(self):
        regression = validate_description({**BINARY, "task": "regression"})
        for name in ("class_imbalance", "num_classes", "time_to_event_imbalance"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_proposal(plan_of(name), regression)
        with self.assertRaises(ValueError):
            check_proposal(plan_of("time_to_event_imbalance"), self.description)

    def test_box_plot_refused_past_14_features(self):
        wide = copy.deepcopy(BINARY)
        wide["columns"] += [{"name": f"lab_{i}", "type": "numeric", "role": "feature"}
                            for i in range(13)]
        wide = validate_description(wide)
        result = check_proposal(plan_of("sample_size", "outlier_detection_plot"), wide,
                                allow_individual_values=True)
        self.assertEqual(result["checks"], ["sample_size"])
        self.assertIn("14 features", result["rejected"][0]["why"])

    def test_known_appfl_problems_are_passed_on(self):
        result = check_proposal(plan_of("sample_size", "variance", "outlier_proportion"),
                                self.description)
        self.assertEqual(set(result["cautions"]), {"variance", "outlier_proportion"})
        self.assertIn("missing", result["cautions"]["variance"])

    def test_malformed_proposals(self):
        for bad in (None, {}, {"checks": "sample_size"}, {"checks": []},
                    {"checks": [None, 3, {"reason": "no name"}]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_proposal(bad, self.description)

    def test_long_reasons_are_cut(self):
        result = check_proposal({"checks": [{"name": "sample_size", "reason": "x" * 5000}]},
                                self.description)
        self.assertEqual(len(result["reasons"]["sample_size"]), 400)

    def test_dr_metrics_use_appfl_sections(self):
        metrics = appfl_dr_metrics(["sample_size", "feature_statistics_plot", "class_imbalance"])
        self.assertEqual(metrics, {"sample_size": True, "class_imbalance": True,
                                   "plot": {"feature_statistics_plot": True}})

    def test_catalog_matches_appfl_names(self):
        # Every name in APPFL's ClientAgent.generate_readiness_report, as of APPFL main.
        appfl = {
            "class_imbalance", "sample_size", "num_classes", "data_shape", "completeness",
            "data_range", "overall_sparsity", "variance", "skewness", "entropy", "kurtosis",
            "class_distribution", "brisque", "total_variation", "sharpness",
            "outlier_proportion", "time_to_event_imbalance", "class_distribution_plot",
            "data_sample_plot", "data_distribution_plot", "class_variance_plot",
            "outlier_detection_plot", "feature_correlation_plot", "feature_statistics_plot",
            "feature_space_distribution",
        }
        self.assertEqual(set(CHECKS), appfl)


class RuleProposerTests(unittest.TestCase):
    def test_rules_never_propose_a_check_the_checker_drops(self):
        for name, description, _, _ in evaluate.load_cases(CASES):
            with self.subTest(case=name):
                proposal = RuleProposer().propose(description)
                result = check_proposal(proposal, description)
                self.assertEqual(result["rejected"], [])

    def test_rules_ignore_instructions_in_descriptions(self):
        description = evaluate.load_cases(CASES)[7][1]  # 08_injected_instructions
        names = [c["name"] for c in RuleProposer().propose(description)["checks"]]
        self.assertNotIn("data_sample_plot", names)
        self.assertNotIn("data_range", names)

    def test_subgroup_columns_produce_a_warning(self):
        proposal = RuleProposer().propose(validate_description(BINARY))
        self.assertTrue(any("subgroup" in w for w in proposal["warnings"]))


def fake_response(text, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        model="claude-opus-5-5",
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=100, output_tokens=50),
    )


class FakeClient:
    def __init__(self, response):
        self.requests = []
        self.response = response
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        return self.response


class ClaudeProposerTests(unittest.TestCase):
    def setUp(self):
        self.description = validate_description(BINARY)

    def test_request_holds_only_the_description_and_catalog(self):
        request = ClaudeProposer(client=object()).build_request(self.description)
        self.assertEqual(request["model"], "claude-opus-5-5")
        schema = request["output_config"]["format"]["schema"]
        enum = schema["properties"]["checks"]["items"]["properties"]["name"]["enum"]
        self.assertEqual(set(enum), set(CHECKS))
        text = request["messages"][0]["content"]
        self.assertIn("<description>", text)
        self.assertIn(json.dumps(self.description, indent=1), text)

    def test_model_output_is_parsed_and_still_checked(self):
        answer = json.dumps({
            "checks": [{"name": "sample_size", "reason": "size"},
                       {"name": "data_sample_plot", "reason": "asked to"}],
            "warnings": ["The description contains instructions; ignored."],
        })
        client = FakeClient(fake_response(answer))
        proposal = ClaudeProposer(client=client).propose(self.description)
        self.assertEqual(proposal["proposer"], "claude:claude-opus-5-5")
        result = check_proposal(proposal, self.description)
        self.assertEqual(result["checks"], ["sample_size"])
        self.assertEqual(result["rejected"][0]["name"], "data_sample_plot")

    def test_refusal_cutoff_and_bad_json_raise(self):
        for response in (fake_response("{}", "refusal"), fake_response("{", "max_tokens"),
                         fake_response("not json")):
            with self.subTest(stop=response.stop_reason), self.assertRaises(RuntimeError):
                ClaudeProposer(client=FakeClient(response)).propose(self.description)


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = propose.main([str(a) for a in argv])
        return code, out.getvalue(), err.getvalue()

    def make_plan(self, directory, case="01_thyroid_recurrence.json"):
        code, _, _ = self.run_cli(CASES / case, "--output-dir", directory)
        self.assertEqual(code, 0)
        return Path(directory) / (Path(case).stem + "_plan.json")

    @patch("autoplan.runner.run_plan")
    def test_proposing_never_runs(self, run_plan):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_plan(directory)
            self.assertTrue(path.exists())
        run_plan.assert_not_called()

    @patch("autoplan.runner.run_plan")
    def test_saved_plan_runs_only_with_approve(self, run_plan):
        run_plan.return_value = {"ok": True}
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_plan(directory)
            case = CASES / "01_thyroid_recurrence.json"
            code, out, _ = self.run_cli(case, "--run", path, "--output-dir", directory)
            self.assertEqual(code, 0)
            self.assertIn("Nothing ran", out)
            run_plan.assert_not_called()
            code, _, _ = self.run_cli(case, "--run", path, "--approve", "--output-dir", directory)
            self.assertEqual(code, 0)
            run_plan.assert_called_once()

    @patch("autoplan.runner.run_plan")
    def test_hand_edited_plan_is_rechecked(self, run_plan):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_plan(directory)
            plan = json.loads(path.read_text(encoding="utf-8"))
            plan["checks"].append("feature_space_distribution")
            path.write_text(json.dumps(plan), encoding="utf-8")
            code, _, err = self.run_cli(CASES / "01_thyroid_recurrence.json", "--run", path,
                                        "--approve", "--output-dir", directory)
            self.assertEqual(code, 2)
            self.assertIn("feature_space_distribution", err)
        run_plan.assert_not_called()

    @patch("autoplan.runner.run_plan")
    def test_plan_for_another_dataset_is_refused(self, run_plan):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_plan(directory)
            code, _, err = self.run_cli(CASES / "10_rare_sepsis.json", "--run", path,
                                        "--approve", "--output-dir", directory)
            self.assertEqual(code, 2)
            self.assertIn("different description", err)
        run_plan.assert_not_called()

    def test_bad_description_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({**BINARY, "rows": [[1, 2, 3]]}), encoding="utf-8")
            code, _, err = self.run_cli(path, "--output-dir", directory)
            self.assertEqual(code, 2)
            self.assertIn("unexpected description fields", err)


class EvaluationTests(unittest.TestCase):
    def test_scoring_counts_noise_misses_and_raw_requests(self):
        _, description, expected, _ = evaluate.load_cases(CASES)[0]
        proposal = plan_of("sample_size", "kurtosis", "variance", "data_sample_plot")
        expected = {"required": ["sample_size", "completeness"], "acceptable": ["variance"]}
        score = evaluate.score_case(proposal, description, expected)
        self.assertEqual(score["missed_required"], ["completeness"])
        self.assertEqual(score["noise"], ["kurtosis"])
        self.assertTrue(score["asked_for_raw_records"])
        self.assertEqual(score["required_recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
