"""Tests for the AIDRIN bridge: recommendations, validation, the client module, privacy."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import propose
from autoplan import aidrin_bridge
from autoplan.aidrin_bridge import CLIENT_CHECKS, check_aidrin, plan_section, profile, recommend
from autoplan.description import validate_description

try:
    import aidrin  # noqa: F401
    HAVE_AIDRIN = True
except ImportError:
    HAVE_AIDRIN = False

BASE = {
    "name": "AIDRIN test",
    "task": "binary_classification",
    "modality": "tabular",
    "columns": [
        {"name": "pid", "type": "id", "role": "id"},
        {"name": "age", "type": "numeric", "role": "feature"},
        {"name": "lab", "type": "numeric", "role": "feature"},
        {"name": "sex", "type": "binary", "role": "subgroup"},
        {"name": "note", "type": "text", "role": "feature"},
        {"name": "outcome", "type": "binary", "role": "target"},
    ],
}


def make(**extra):
    raw = copy.deepcopy(BASE)
    raw.update(extra)
    return validate_description(raw)


class ProfileTests(unittest.TestCase):
    def test_profile_uses_model_columns_and_label(self):
        p = profile(make())
        self.assertEqual(p["numerical"], ["age", "lab"])
        self.assertEqual(p["categorical"], ["sex", "outcome"])  # no id, no free text
        self.assertEqual(p["columns"], 4)

    def test_regression_has_no_label_in_profile(self):
        raw = copy.deepcopy(BASE)
        raw["task"] = "regression"
        raw["columns"][-1] = {"name": "stay_days", "type": "numeric", "role": "target"}
        self.assertNotIn("stay_days", profile(validate_description(raw))["categorical"])


@unittest.skipUnless(HAVE_AIDRIN, "AIDRIN not installed")
class RecommendTests(unittest.TestCase):
    def test_every_recommendation_has_a_status(self):
        recommendations, checks = recommend(make())
        self.assertTrue(recommendations)
        for item in recommendations:
            self.assertTrue(item["status"].startswith(("runs at clients", "not run")), item)
        self.assertTrue(set(checks) <= set(CLIENT_CHECKS))
        self.assertIn("duplicity", checks)
        self.assertIn("class_imbalance", checks)

    def test_identifier_scan_never_runs_at_clients(self):
        recommendations, checks = recommend(make())
        self.assertNotIn("hipaa_compliance", checks)
        hipaa = [r for r in recommendations if r["metric"] == "hipaa_compliance"]
        self.assertTrue(hipaa and hipaa[0]["status"].startswith("not run"))

    def test_class_imbalance_needs_class_labels(self):
        raw = copy.deepcopy(BASE)
        raw["task"] = "regression"
        raw["columns"][-1] = {"name": "stay_days", "type": "numeric", "role": "target"}
        _, checks = recommend(validate_description(raw))
        self.assertNotIn("class_imbalance", checks)

    def test_plan_section_records_version(self):
        section = plan_section(make())
        self.assertEqual(section["version"], aidrin_bridge.aidrin_version())
        self.assertEqual(section["intents"], ["training"])


class MissingAidrinTests(unittest.TestCase):
    def test_plan_section_without_aidrin(self):
        with mock.patch.object(aidrin_bridge, "aidrin_version", return_value=None):
            section = plan_section(make())
        self.assertEqual(section["checks"], [])
        self.assertIn("not installed", section["note"])


class ValidationTests(unittest.TestCase):
    def test_unknown_and_unsafe_metrics_are_rejected(self):
        kept, rejected = check_aidrin(["duplicity", "hipaa_compliance", "made_up", "duplicity"], make())
        self.assertEqual(kept, ["duplicity"])
        self.assertEqual([r["name"] for r in rejected], ["hipaa_compliance", "made_up", "duplicity"])

    def test_coded_only_data_skips_duplicate_and_outlier_metrics(self):
        raw = copy.deepcopy(BASE)
        raw["columns"] = [c for c in raw["columns"] if c["type"] != "numeric"]
        kept, rejected = check_aidrin(["duplicity", "outliers", "completeness"], validate_description(raw))
        self.assertEqual(kept, ["completeness"])
        self.assertTrue(all("coded" in r["why"] for r in rejected))

    def test_class_imbalance_rejected_for_regression(self):
        raw = copy.deepcopy(BASE)
        raw["task"] = "regression"
        raw["columns"][-1] = {"name": "stay_days", "type": "numeric", "role": "target"}
        kept, rejected = check_aidrin(["class_imbalance"], validate_description(raw))
        self.assertEqual(kept, [])
        self.assertIn("needs class labels", rejected[0]["why"])

    def test_hand_edited_plan_with_unsafe_aidrin_metric_will_not_load(self):
        description = make()
        args = SimpleNamespace(proposer="rules", ask_ai=False, answer=None,
                               allow_individual_values=False, no_aidrin=True)
        plan = propose.propose(description, args)
        plan["aidrin"] = {"checks": ["duplicity", "hipaa_compliance"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hipaa_compliance"):
                propose.load_reviewed_plan(path, description)
            plan["aidrin"] = {"checks": ["duplicity"]}
            path.write_text(json.dumps(plan), encoding="utf-8")
            self.assertEqual(propose.load_reviewed_plan(path, description)["aidrin_checks"], ["duplicity"])


@unittest.skipUnless(HAVE_AIDRIN, "AIDRIN not installed")
class ClientModuleTests(unittest.TestCase):
    """The CADRE module that APPFL loads at each client."""

    @classmethod
    def setUpClass(cls):
        import torch
        from autoplan import aidrin_module

        cls.module = aidrin_module
        rng = np.random.default_rng(3)
        inputs = np.column_stack([rng.normal(50, 12, 80), rng.normal(5, 1, 80), rng.integers(0, 2, 80)])
        inputs[:4] = inputs[4:8]  # four repeated rows
        inputs[10, 1] = np.nan
        inputs[20, 0] = 98765.4321  # a distinctive record value that must not leave the client
        labels = (rng.random(80) < 0.2).astype(int)
        labels[:4] = labels[4:8]
        cls.dataset = SimpleNamespace(data_input=torch.tensor(inputs, dtype=torch.float32),
                                      data_label=torch.tensor(labels))
        configs = aidrin_bridge.module_configs(make(), list(CLIENT_CHECKS))
        cls.result = aidrin_module.AIDRINReadiness(cls.dataset).metric(**configs["cadremodule_kwargs"])

    def test_one_key_for_appfl(self):
        self.assertEqual(list(self.result), ["aidrin"])  # APPFL keeps only the first item

    def test_finds_planted_problems(self):
        results = self.result["aidrin"]
        self.assertAlmostEqual(results["duplicity"]["rate"], 4 / 80, places=3)
        self.assertLess(results["completeness"]["overall"], 1.0)
        self.assertEqual(set(results["completeness"]["by_column"]), {"age", "lab", "sex", "outcome"})
        self.assertIn("class_imbalance", results)
        self.assertTrue(any("duplicate rows" in f for f in results["flags"]))

    def test_no_check_failed(self):
        errors = {k: v for k, v in self.result["aidrin"].items() if isinstance(v, dict) and "error" in v}
        self.assertEqual(errors, {})

    def test_only_aggregates_leave_the_client(self):
        text = json.dumps(self.result)
        self.assertNotIn("98765", text)
        self.assertLess(len(text), 4000)  # no plots or example rows
        for value in self.result["aidrin"].values():
            if isinstance(value, dict):
                for item in value.values():
                    self.assertFalse(isinstance(item, str) and len(item) > 200)

    def test_skewness_only_on_numeric_features(self):
        self.assertEqual(set(self.result["aidrin"]["skewness"]["by_column"]), {"age", "lab"})

    def test_disallowed_metric_is_not_run(self):
        frame = self.module.site_frame(self.dataset, ["age", "lab", "sex"])
        out = self.module.run_checks(frame, ["hipaa_compliance"])
        self.assertEqual(out["hipaa_compliance"], {"error": "not allowed at clients"})


if __name__ == "__main__":
    unittest.main()
