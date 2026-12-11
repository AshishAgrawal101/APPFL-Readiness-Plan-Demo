"""Tests for AIDRIN's tools run across an APPFL federation."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from autoplan.aidrin_remote_module import (NOT_FEDERATED, release, release_summary,
                                           run_command, sensitive_values)
from autoplan.federation import APPFLExecutor, cross_site, list_federations

HERE = Path(__file__).resolve().parent


def small_site(rows=60, seed=0, age_scale=1.0, blank_smoking=0.0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "Name": [f"Patient{seed}-{i:03d}" for i in range(rows)],
        "Age": rng.normal(45, 12, rows).round() * age_scale,
        "Gender": rng.choice(["F", "M"], rows, p=[0.75, 0.25]),
        "Smoking": rng.choice(["Yes", "No"], rows),
        "Recurred": rng.choice(["Yes", "No"], rows, p=[0.3, 0.7]),
    })
    frame.loc[rng.random(rows) < blank_smoking, "Smoking"] = np.nan
    return frame


def text_of(value):
    return json.dumps(value, default=str)


class ReleaseTest(unittest.TestCase):
    def test_names_and_raw_values_are_withheld(self):
        frame = small_site()
        sensitive = sensitive_values(frame)
        self.assertIn("Patient0-007", sensitive)
        self.assertNotIn("F", sensitive)  # few distinct values: may be named
        result = release({"Pearson": {"Name_Patient0-007": 0.3, "Gender_F": -0.4, "Age": 0.2},
                          "note": "Patient0-007 is odd"}, set(frame.columns), sensitive)
        out = text_of(result)
        self.assertNotIn("Patient0-007", out)
        self.assertIn("Gender_F", out)
        self.assertIn("[withheld]", out)

    def test_images_and_long_lists_never_pass(self):
        result = release({"Skewness Visualization": "aGVsbG8=", "rows": list(range(500)),
                          "score": 0.5}, {"Age"}, frozenset())
        self.assertNotIn("Skewness Visualization", result)
        self.assertEqual(result["rows"], {"[withheld]": "500 items"})
        self.assertEqual(result["score"], 0.5)

    def test_summary_drops_minimum_and_maximum(self):
        summary = release_summary({"numerical": {"Age": {"min": 15, "max": 82, "50%": 37}},
                                   "categorical": {"Name": {"unique": 60, "top": "x", "freq": 1}}})
        self.assertEqual(summary["numerical"]["Age"], {"50%": 37})
        self.assertNotIn("top", summary["categorical"]["Name"])

    def test_metrics_that_quote_records_are_refused(self):
        frame = small_site()
        for metric in ("hipaa_compliance", "hipaa-compliance", "single-attribute-risk"):
            result = run_command(frame, "run_metric", {"metric_name": metric, "columns": "Name"})
            self.assertEqual(result["ErrorType"], "Refused", metric)

    def test_server_cannot_send_code_or_paths(self):
        frame = small_site()
        result = run_command(frame, "run_metric", {"metric_name": "completeness",
                                                   "loader": "evil.py:load"})
        self.assertNotIn("Error", result)

    def test_a_planted_record_never_leaves_a_site(self):
        frame = small_site(rows=80)
        frame.loc[5, "Age"] = 987654
        frame.loc[5, "Name"] = "Zebediah Quux"
        outputs = [run_command(frame, "summarize", {}),
                   run_command(frame, "data_quality", {})]
        for metric, args in [("feature-relevance", {"target_column": "Recurred",
                                                    "cat_columns": "Name,Gender,Smoking",
                                                    "num_columns": "Age"}),
                             ("representation-rate", {"columns": "Name,Gender"}),
                             ("statistical-rates", {"y_true_column": "Recurred",
                                                    "sensitive_attribute_column": "Name"}),
                             ("skewness", {}), ("class-imbalance", {"target_column": "Recurred"})]:
            outputs.append(run_command(frame, "run_metric", {"metric_name": metric, **args}))
        out = text_of(outputs)
        self.assertNotIn("Zebediah", out)
        self.assertNotIn("987654", out)


    def test_numeric_ids_never_leave_with_outcomes(self):
        frame = small_site(rows=40)
        frame["MRN"] = range(7000000, 7000040)
        for metric, args in [("feature-relevance", {"target_column": "Recurred",
                                                    "cat_columns": "MRN,Gender"}),
                             ("statistical-rates", {"y_true_column": "Recurred",
                                                    "sensitive_attribute_column": "MRN"})]:
            out = text_of(run_command(frame, "run_metric", {"metric_name": metric, **args}))
            self.assertNotIn("7000001", out, metric)

    def test_small_site_names_are_withheld(self):
        frame = small_site(rows=15)
        frame["Name"] = [f"Pat{i} Doe" for i in range(15)]
        outputs = [run_command(frame, "summarize", {}),
                   run_command(frame, "run_metric", {"metric_name": "statistical-rates",
                                                     "y_true_column": "Recurred",
                                                     "sensitive_attribute_column": "Name"})]
        self.assertNotIn("Doe", text_of(outputs))

    def test_exact_ages_do_not_leak_through_one_hot_names(self):
        frame = small_site(rows=80)
        frame.loc[0, "Age"] = 99
        result = run_command(frame, "run_metric", {"metric_name": "feature-relevance",
                                                   "target_column": "Recurred",
                                                   "cat_columns": "Age,Gender"})
        keys = text_of(result)
        self.assertNotIn("Age_99", keys)
        self.assertIn("Gender_F", keys)


class CrossSiteTest(unittest.TestCase):
    def test_unit_difference_and_missing_values_are_found(self):
        sites = {"a": small_site(seed=1), "b": small_site(seed=2, blank_smoking=0.3),
                 "c": small_site(seed=3, age_scale=12)}
        summaries = {name: run_command(frame, "summarize", {}) for name, frame in sites.items()}
        notes = cross_site(summaries)
        self.assertEqual(set(notes["missing_anywhere"]), {"Smoking"})
        self.assertEqual(set(notes["missing_anywhere"]["Smoking"]), {"b"})
        pairs = {tuple(d["sites"]) for d in notes["possible_measurement_differences"]}
        self.assertEqual(pairs, {("a", "c"), ("b", "c")})

    def test_ordinary_sites_raise_no_difference(self):
        summaries = {n: run_command(small_site(seed=s), "summarize", {})
                     for n, s in (("a", 1), ("b", 2), ("c", 3))}
        self.assertEqual(cross_site(summaries)["possible_measurement_differences"], [])


class APPFLRoundTest(unittest.TestCase):
    """Commands go through real APPFL clients and the CADRE module hook."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        for name, frame in (("site_1", small_site(seed=1)),
                            ("site_2", small_site(seed=2, age_scale=12))):
            frame.to_csv(root / f"{name}.csv", index=False)
        (root / "federation.json").write_text(json.dumps(
            {"name": "t", "sites": {"site_1": "site_1.csv", "site_2": "site_2.csv"}}))
        cls.executor = APPFLExecutor(str(root / "federation.json"))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_appfl_returns_the_same_result_as_running_at_the_site(self):
        frame = pd.read_csv(Path(self.directory.name) / "site_2.csv")
        direct = run_command(frame, "run_metric", {"metric_name": "class-imbalance",
                                                   "target_column": "Recurred"})
        federated = self.executor.run_metric("class-imbalance", target_column="Recurred")
        self.assertTrue(federated["federated"])
        self.assertEqual(federated["sites"]["site_2"], json.loads(json.dumps(direct)))

    def test_summary_flags_the_unit_difference(self):
        result = self.executor.summarize_dataset("ignored")
        self.assertEqual(set(result["sites"]), {"site_1", "site_2"})
        self.assertTrue(result["cross_site"]["possible_measurement_differences"])
        self.assertNotIn("Patient", text_of(result))

    def test_batch_runs_each_metric_at_each_site(self):
        result = self.executor.run_batch_metrics(
            {"file_path": "x", "metrics": ["completeness", "class_imbalance"],
             "target_column": "Recurred"})
        self.assertEqual(set(result["sites"]), {"completeness", "class_imbalance"})
        self.assertEqual(set(result["sites"]["completeness"]), {"site_1", "site_2"})


class ToolsTest(unittest.TestCase):
    def test_demo_federation_is_listed(self):
        self.assertIn("appfl:thyroid", list_federations())

    def test_aidrin_tools_route_appfl_profiles(self):
        import aidrin_appfl_mcp  # noqa: F401  (patches AIDRIN's executor)
        import aidrin.mcp.server as server

        self.assertIsInstance(server._executor(None, "appfl:thyroid"), APPFLExecutor)
        self.assertNotIsInstance(server._executor(None, None), APPFLExecutor)

    def test_not_federated_list_covers_record_level_metrics(self):
        self.assertIn("hipaa_compliance", NOT_FEDERATED)
        self.assertIn("outliers_custom", NOT_FEDERATED)


class AgentLoopTest(unittest.TestCase):
    """assess.converse with a scripted stand-in for Claude (no API needed)."""

    def test_skill_is_followed_through_mcp_tools(self):
        import assess

        def block(**kw):
            return SimpleNamespace(**kw)

        replies = iter([
            SimpleNamespace(stop_reason="tool_use", content=[
                block(type="text", text="Preflight."),
                block(type="tool_use", id="t1", name="list_appfl_federations", input={})]),
            SimpleNamespace(stop_reason="end_turn", content=[
                block(type="text", text="How will you use this dataset?")]),
            SimpleNamespace(stop_reason="end_turn", content=[
                block(type="text", text="# Report\nDone.")]),
        ])
        seen = []

        class FakeMessages:
            def create(self, **kwargs):
                seen.append(kwargs)
                return next(replies)

        fake = SimpleNamespace(messages=FakeMessages())
        answers = iter(["", "train a model", "done"])
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.md"
            messages = asyncio.run(assess.converse(
                "appfl:thyroid", "test-model", report, ask=lambda _: next(answers),
                say=lambda *_: None, client=fake))
            self.assertEqual(report.read_text(encoding="utf-8"), "# Report\nDone.")
        self.assertIn("HARD gate", seen[0]["system"])          # AIDRIN's own skill
        self.assertIn("appfl:<name>", seen[0]["system"])       # the federation add-on
        self.assertIn("run_aidrin_metric", {t["name"] for t in seen[0]["tools"]})
        tool_result = messages[2]["content"][0]
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertIn("appfl:thyroid", tool_result["content"])
        self.assertEqual(messages[4]["content"], "train a model")


if __name__ == "__main__":
    unittest.main()
