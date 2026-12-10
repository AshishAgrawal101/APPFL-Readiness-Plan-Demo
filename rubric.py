"""Build expected plans for cases/ from hand-labeled signals.

Each case carries ``signals``: facts a careful reader takes from the
description's wording. The expected plan is the policy in autoplan/policy.py
applied to those labels. Proposers never see the labels.
"""

from autoplan.policy import SIGNALS, plan_for


def expected_plan(description, signals):
    return plan_for(description, signals)


__all__ = ["SIGNALS", "expected_plan"]
