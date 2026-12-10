"""Train the sentence model on training/sentences/*.jsonl and save it as JSON.

    python -X utf8 training/train_sentences.py   # writes autoplan/signal_model.json

Each line of a sentence file is one sentence of dataset documentation, where
it sits (notes, outcome column, feature column) and three 0/1 labels. The
sentences were written by AI agents that never saw the rules or any case file.

For each signal the script gets out-of-fold model scores (5-fold
cross-validation), then builds 3,000 simulated descriptions of 4-10 sentences
each from those scores and picks the combination (rules only, or rules OR
model) and threshold that reads the most simulated descriptions right. The
simulation matters: a description is flagged if any sentence passes, so a
per-sentence threshold would give too many false alarms. None of the cases/
folders are used, so every case set stays usable for scoring.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from autoplan.index import LabelIndex  # noqa: E402
from autoplan.learned import MODEL_PATH, SignalModel, marked  # noqa: E402
from autoplan.signals import DETECTORS, model_may_flag  # noqa: E402

SIGNALS = ("missing_values", "rare_outcome", "site_measurement_diff")
NGRAM_MAX = 3
FOLDS = 5
MAX_ASK = 0.05  # most descriptions the reader may ask about
THRESHOLDS = np.round(np.arange(0.30, 0.96, 0.02), 2)


def load_sentences():
    rows, seen = [], set()
    for path in sorted((HERE / "sentences").glob("*.jsonl")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            text = row["text"].strip()
            if row.get("where") not in ("notes", "outcome_column", "feature_column"):
                raise ValueError(f"{path.name}:{n}: bad where")
            if (text.lower(), row["where"]) in seen:
                continue
            seen.add((text.lower(), row["where"]))
            labels = {k: int(bool(row.get(k))) for k in SIGNALS}
            if row["where"] == "feature_column":
                labels["rare_outcome"] = 0  # by definition
            rows.append({"text": text, "where": row["where"], **labels})
    for row in LabelIndex().training_rows():
        if (row["text"].lower(), row["where"]) not in seen:
            seen.add((row["text"].lower(), row["where"]))
            rows.append(row)
    return rows


def as_description(text, where):
    columns = [{"name": "x", "type": "numeric", "role": "feature"},
               {"name": "y", "type": "binary", "role": "target"}]
    description = {"name": "s", "task": "binary_classification", "modality": "tabular",
                   "columns": columns}
    if where == "notes":
        description["notes"] = text
    else:
        columns[1 if where == "outcome_column" else 0]["description"] = text
    return description


def simulate(rows, signal, n=3000, seed=0):
    """Simulated descriptions: (sentence indexes, label) built from the sentence pool.

    About 40% of descriptions carry the signal (one positive sentence); the
    rest of each description is drawn from sentences negative for it.
    """
    rng = np.random.default_rng(seed)
    allowed_where = {"notes", "outcome_column"} if signal == "rare_outcome" else None
    pos = [i for i, r in enumerate(rows) if r[signal]
           and (allowed_where is None or r["where"] in allowed_where)]
    neg = [i for i, r in enumerate(rows) if not r[signal]]
    docs = []
    for _ in range(n):
        size = int(rng.integers(4, 11))
        label = bool(rng.random() < 0.4)
        picked = list(rng.choice(neg, size=size - label, replace=False))
        if label:
            picked.append(int(rng.choice(pos)))
        if allowed_where is not None:
            picked = [i for i in picked if rows[i]["where"] in allowed_where or not rows[i][signal]]
        docs.append((np.array(picked), label))
    return docs


def fold_of(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % FOLDS


def fit(texts, y):
    vectorizer = TfidfVectorizer(ngram_range=(1, NGRAM_MAX), min_df=1, sublinear_tf=True,
                                 token_pattern=r"(?u)\b\w\w+\b")
    x = vectorizer.fit_transform(texts)
    model = LogisticRegression(C=8.0, class_weight="balanced", max_iter=5000)
    model.fit(x, y)
    return vectorizer, model


def spec_of(vectorizer, model):
    vocab = {t: [float(vectorizer.idf_[i]), float(model.coef_[0][i])]
             for t, i in vectorizer.vocabulary_.items()}
    return {"vocab": vocab, "intercept": float(model.intercept_[0])}


def scores(y, pred):
    return {"precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred, zero_division=0), 3),
            "f1": round(f1_score(y, pred, zero_division=0), 3)}


def main():
    all_rows = load_sentences()
    out = {"sentences": len(all_rows), "signals": {}}
    signals = {}
    for signal in SIGNALS:
        # Index rows answered by a person may know only some facts.
        rows = [r for r in all_rows if r[signal] is not None]
        texts = [marked(r["text"], r["where"]) for r in rows]
        folds = np.array([fold_of(r["text"]) for r in rows])
        y = np.array([r[signal] for r in rows])
        rules = np.array([DETECTORS[signal](as_description(r["text"], r["where"]))[0]
                          for r in rows])
        p = np.zeros(len(rows))
        for k in range(FOLDS):
            train, test = folds != k, folds == k
            vectorizer, model = fit([t for t, m in zip(texts, train) if m], y[train])
            p[test] = model.predict_proba(vectorizer.transform(
                [t for t, m in zip(texts, test) if m]))[:, 1]

        allowed = np.array([model_may_flag(signal, r["text"]) for r in rows])
        p = np.where(allowed, p, 0.0)
        docs = simulate(rows, signal)

        def doc_correct(t):
            return int(sum((rules[idx].any() or (p[idx] >= t).any()) == label for idx, label in docs))

        candidates = [float(t) for t in np.round(np.arange(0.50, 1.00, 0.01), 2)] + [1.01]
        threshold = max(candidates, key=lambda t: (doc_correct(t), t))
        combine = "rules" if threshold > 1 else "or"
        best = (combine, threshold, rules | (p >= threshold))

        vectorizer, model = fit(texts, y)
        spec = spec_of(vectorizer, model)
        # Ask instead of guessing when the model is close below its threshold
        # and the rules say nothing. Pick the band that leaves the fewest
        # wrong answers, asking about at most MAX_ASK of descriptions.
        def ask_stats(a):
            asked = wrong = 0
            for idx, label in docs:
                r, top = rules[idx].any(), (p[idx].max() if len(idx) else 0.0)
                if not r and a <= top < threshold:
                    asked += 1
                elif (r or top >= threshold) != label:
                    wrong += 1
            return asked, wrong

        ask_from, (asked_n, wrong_n) = 2.0, ask_stats(2.0)
        if threshold <= 1:
            for a in np.round(np.arange(threshold - 0.01, 0.04, -0.01), 2):
                asked, wrong = ask_stats(float(a))
                if asked > MAX_ASK * len(docs):
                    break
                if wrong < wrong_n:
                    ask_from, asked_n, wrong_n = float(a), asked, wrong
        spec.update({"threshold": threshold, "combine": combine, "ask_from": ask_from})
        check = SignalModel({"ngram_max": NGRAM_MAX, "signals": {signal: spec}})
        sk = model.predict_proba(vectorizer.transform(texts[:50]))[:, 1]
        mine = np.array([check.probability(signal, t) for t in texts[:50]])
        assert np.allclose(sk, mine, atol=1e-6), "JSON scorer does not match scikit-learn"
        signals[signal] = spec

        out["signals"][signal] = {
            "positives": int(y.sum()),
            "rules_only": scores(y, rules),
            "model_only_at_0.5": scores(y, p >= 0.5),
            "rules_or_model_at_0.5": scores(y, rules | (p >= 0.5)),
            "chosen": {"combine": combine, "threshold": threshold, **scores(y, best[2])},
            "simulated_descriptions": {"n": len(docs),
                                       "rules_alone_correct": doc_correct(1.01),
                                       "chosen_correct": doc_correct(threshold),
                                       "ask_from": ask_from,
                                       "asked": asked_n,
                                       "wrong_when_not_asking": wrong_n},
        }
        print(signal, json.dumps(out["signals"][signal]), flush=True)

    MODEL_PATH.write_text(json.dumps({"unit": "sentence", "ngram_max": NGRAM_MAX,
                                      "source": "training/sentences", "signals": signals}),
                          encoding="utf-8")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "training_sentences.json").write_text(json.dumps(out, indent=2) + "\n",
                                                              encoding="utf-8")
    print(f"saved {MODEL_PATH} from {len(all_rows)} sentences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
