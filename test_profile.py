"""Tests for the two-round planner: hospital profiles and facts measured from them."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import evaluate_profile
import propose
from autoplan.description import validate_description
from autoplan.index import LabelIndex
from autoplan.profile_module import summarize
from autoplan.profile_round import facts_from_profiles, module_configs
from autoplan.proposers import RuleProposer

BASE = {
    "name": "Profile test",
    "task": "binary_classification",
    "modality": "tabular",
    "columns": [
        {"name": "age", "type": "numeric", "role": "feature"},
        {"name": "creatinine", "type": "numeric", "role": "feature"},
        {"name": "diabetic", "type": "binary", "role": "feature"},
        {"name": "outcome", "type": "binary", "role": "target"},
    ],
}


def make(**extra):
    raw = copy.deepcopy(BASE)
    raw.update(extra)
    return validate_description(raw)


def site(rng, n=300, rate=0.2, creat_scale=1.0, missing=0.0, age_shift=0.0):
    inputs = np.column_stack([rng.normal(60 + age_shift, 12, n),
                              rng.normal(1.0, 0.25, n) * creat_scale,
                              (rng.random(n) < 0.3).astype(float)])
    if missing:
        inputs[rng.random(n) < missing, 1] = np.nan
    return inputs, (rng.random(n) < rate).astype(int)


def profiles(description, sites):
    kwargs = module_configs(description)["cadremodule_kwargs"]
    return {f"h{i}": summarize(x, y, **kwargs) for i, (x, y) in enumerate(sites)}


class SummaryTests(unittest.TestCase):
    def test_summary_holds_counts_missing_and_quartiles_only(self):
        rng = np.random.default_rng(0)
        x, y = site(rng, missing=0.1)
        x[5, 0] = 987654.0  # one extreme record value
        kwargs = module_configs(make())["cadremodule_kwargs"]
        out = summarize(x, y, **kwargs)
        self.assertEqual(out["records"], 300)
        self.assertEqual(sum(out["class_counts"].values()), 300)
        self.assertGreater(out["columns"]["creatinine"]["missing"], 0)
        self.assertEqual(set(out["columns"]["age"]), {"missing", "q1", "median", "q3"})
        self.assertEqual(set(out["columns"]["diabetic"]), {"missing"})  # no quartiles for coded columns
        self.assertNotIn("987654", json.dumps(out))


class FactTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_missing_values_measured(self):
        facts = facts_from_profiles(make(), profiles(make(), [site(self.rng), site(self.rng, missing=0.05)]))
        self.assertTrue(facts["missing_values"][0])
        clean = facts_from_profiles(make(), profiles(make(), [site(self.rng), site(self.rng)]))
        self.assertFalse(clean["missing_values"][0])

    def test_rare_outcome_is_pooled_share(self):
        rare = facts_from_profiles(make(), profiles(make(), [site(self.rng, rate=0.02)] * 2))
        common = facts_from_profiles(make(), profiles(make(), [site(self.rng, rate=0.2), site(self.rng, rate=0.01)]))
        self.assertTrue(rare["rare_outcome"][0])
        self.assertFalse(common["rare_outcome"][0])  # one low site is not a rare outcome overall

    def test_unit_mix_up_is_seen(self):
        sites = [site(self.rng), site(self.rng), site(self.rng, creat_scale=88.4)]  # mg/dL vs umol/L
        value, why = facts_from_profiles(make(), profiles(make(), sites))["site_measurement_diff"]
        self.assertTrue(value)
        self.assertIn("creatinine", why)

    def test_ordinary_patient_differences_are_not_flagged(self):
        sites = [site(self.rng, age_shift=s) for s in (-5, 0, 4, 8)]  # older and younger hospitals
        self.assertFalse(facts_from_profiles(make(), profiles(make(), sites))["site_measurement_diff"][0])

    def test_images_cannot_tell(self):
        raw = {"name": "img", "task": "binary_classification", "modality": "image",
               "columns": [{"name": "scan", "type": "image", "role": "feature"},
                           {"name": "y", "type": "binary", "role": "target"}]}
        description = validate_description(raw)
        labels = (np.random.default_rng(2).random(200) < 0.03).astype(int)
        facts = facts_from_profiles(description, {"h": summarize(np.zeros((200, 1)), labels,
                                                                 label_kind="class_labels")})
        self.assertIsNone(facts["missing_values"][0])
        self.assertIsNone(facts["site_measurement_diff"][0])
        self.assertTrue(facts["rare_outcome"][0])


class ProposerTests(unittest.TestCase):
    def proposer(self, tmp):
        return RuleProposer(learned=True, index=LabelIndex(path=Path(tmp) / "i.json"))

    def test_measured_facts_override_the_text(self):
        description = make(notes="Creatinine is often missing at smaller clinics.")
        measured = {"missing_values": (False, "none missing"), "rare_outcome": (True, "2%"),
                    "site_measurement_diff": (None, "n/a")}
        with tempfile.TemporaryDirectory() as tmp:
            out = self.proposer(tmp).propose(description, measured)
        self.assertFalse(out["flags"]["missing_values"])
        self.assertTrue(out["flags"]["rare_outcome"])
        self.assertEqual(out["sources"]["rare_outcome"], "measured")

    def test_measured_no_site_difference_keeps_a_yes_from_the_text(self):
        description = make(notes="Two hospitals report creatinine in mg/dL and the others in umol/L.")
        measured = {"site_measurement_diff": (False, "quartiles overlap")}
        with tempfile.TemporaryDirectory() as tmp:
            out = self.proposer(tmp).propose(description, measured)
        self.assertTrue(out["flags"]["site_measurement_diff"])

    def test_stated_facts_still_win(self):
        description = make(facts={"missing_values": True})
        with tempfile.TemporaryDirectory() as tmp:
            out = self.proposer(tmp).propose(description, {"missing_values": (False, "none")})
        self.assertTrue(out["flags"]["missing_values"])


class SimulationTests(unittest.TestCase):
    def test_truth_sites_follow_the_answer_key(self):
        description = make()
        sites, done = evaluate_profile.truth_sites(
            description, {"missing_values": True, "rare_outcome": True}, seed=3)
        facts = facts_from_profiles(description, evaluate_profile.profiles_for(description, sites))
        self.assertTrue(facts["missing_values"][0])
        self.assertLessEqual(done["outcome_rate"], 0.05)


class AppflPathTests(unittest.TestCase):
    def test_appfl_client_returns_the_same_profile(self):
        try:
            from autoplan.runner import default_sites, run_profile_round
        except ImportError:
            self.skipTest("APPFL not installed")
        description = make()
        sites = default_sites(description)
        with tempfile.TemporaryDirectory() as tmp:
            via_appfl = run_profile_round(description, tmp, sites, module_configs(description))
        direct = evaluate_profile.profiles_for(description, sites)
        for name in direct:
            self.assertEqual(via_appfl[name]["class_counts"], direct[name]["class_counts"])
            self.assertAlmostEqual(via_appfl[name]["columns"]["age"]["median"],
                                   direct[name]["columns"]["age"]["median"], places=3)


class AnswerFingerprintTests(unittest.TestCase):
    def test_plan_made_with_answers_can_be_run(self):
        description = make()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(propose, "LabelIndex", lambda: LabelIndex(path=Path(tmp) / "i.json")):
            args = SimpleNamespace(proposer="rules", ask_ai=False, answer=["missing_values=yes"],
                                   allow_individual_values=False, no_aidrin=True, profile=False)
            plan = propose.propose(description, args)
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            propose.load_reviewed_plan(path, description)  # must not say "different description"


if __name__ == "__main__":
    unittest.main()
