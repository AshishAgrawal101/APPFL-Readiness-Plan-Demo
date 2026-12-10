"""The text model for the signals, stored as plain JSON (see training/).

signal_model.json is trained on labeled sentences written in the style of
dataset documentation (training/sentences/). It scores each sentence of a
description, with a marker for where the sentence sits (notes, outcome column
or feature column). An earlier model trained on whole OpenML descriptions
scored worse and is not included (see WRITEUP.md).

A model is words, weights and a threshold, not a pickle, so loading it runs no
code and needs no scikit-learn. Scoring matches scikit-learn's
TfidfVectorizer(sublinear_tf=True) followed by LogisticRegression.
"""

import json
import math
import re
from functools import lru_cache
from pathlib import Path

from .signals import model_may_flag

MODEL_PATH = Path(__file__).with_name("signal_model.json")
TOKEN = re.compile(r"(?u)\b\w\w+\b")
WHERE_TOKENS = {"notes": "zwherenotes", "outcome_column": "zwhereoutcome",
                "feature_column": "zwherefeature"}
OUTCOME_ROLES = {"target", "event"}


def description_text(description):
    parts = [c["description"] for c in description["columns"] if c.get("description")]
    if description.get("notes"):
        parts.append(description["notes"])
    return "\n".join(parts)


def marked(text, where):
    """The text the sentence model sees: a place marker, then the sentence."""
    return f"{WHERE_TOKENS[where]} {text}"


def located_texts(description):
    """(where, label, text) for every free-text field of a description."""
    for column in description["columns"]:
        if column.get("description"):
            where = "outcome_column" if column["role"] in OUTCOME_ROLES else "feature_column"
            yield where, f"column {column['name']}", column["description"]
    if description.get("notes"):
        yield "notes", "notes", description["notes"]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.;!?])\s+", text) if s.strip()]


def _terms(text, ngram_max):
    tokens = TOKEN.findall(text.lower())
    for n in range(1, ngram_max + 1):
        for i in range(len(tokens) - n + 1):
            yield " ".join(tokens[i:i + n])


class SignalModel:
    def __init__(self, spec):
        self.spec = spec

    def probability(self, signal, text):
        m = self.spec["signals"][signal]
        counts = {}
        for term in _terms(text, self.spec["ngram_max"]):
            if term in m["vocab"]:
                counts[term] = counts.get(term, 0) + 1
        weights = {t: (1 + math.log(c)) * m["vocab"][t][0] for t, c in counts.items()}
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        z = m["intercept"] + sum(w / norm * m["vocab"][t][1] for t, w in weights.items())
        return 1 / (1 + math.exp(-z))

    def flag(self, signal, text):
        """Score one block of text (used by the OpenML document model)."""
        if signal not in self.spec["signals"] or not text.strip():
            return False, 0.0
        p = self.probability(signal, text)
        return p >= self.spec["signals"][signal]["threshold"], p

    def candidates(self, signal, description, skip=None):
        """Every sentence the model may judge: [(probability, where, label, sentence)].

        ``skip(sentence, where)`` returns True for sentences already decided
        elsewhere (for example, found in the label index).
        """
        found = []
        for where, label, text in located_texts(description):
            if signal == "rare_outcome" and where == "feature_column":
                continue
            for sentence in sentences(text):
                if skip and skip(sentence, where):
                    continue
                if not model_may_flag(signal, sentence):
                    continue
                found.append((self.probability(signal, marked(sentence, where)), where, label, sentence))
        return sorted(found, reverse=True)

    def flag_description(self, signal, description):
        """Return (flag, evidence) for a whole description."""
        if signal not in self.spec["signals"]:
            return False, None
        if self.spec.get("unit") != "sentence":
            on, p = self.flag(signal, description_text(description))
            return on, f"text model, probability {p:.2f}" if on else None
        threshold = self.spec["signals"][signal]["threshold"]
        found = self.candidates(signal, description)
        if found and found[0][0] >= threshold:
            p, _, label, sentence = found[0]
            return True, f"{label}: {sentence} (text model, probability {p:.2f})"
        return False, None


@lru_cache(maxsize=2)
def load_model(path=MODEL_PATH):
    path = Path(path)
    if not path.exists():
        return None
    return SignalModel(json.loads(path.read_text(encoding="utf-8")))
