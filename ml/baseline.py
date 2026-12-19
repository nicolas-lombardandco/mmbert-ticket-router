"""Scientific TF-IDF (word + char n-grams) + LogisticRegression baseline for all 6 heads."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import FeatureUnion

from ml.questions import LANGUAGE_OPTIONS, PRIORITY_OPTIONS, TEAM_OPTIONS

TEAM_TO_IDX = {t: i for i, t in enumerate(TEAM_OPTIONS)}
PRIO_TO_IDX = {p: i for i, p in enumerate(PRIORITY_OPTIONS)}
LANG_TO_IDX = {lang: i for i, lang in enumerate(LANGUAGE_OPTIONS)}


class TfidfBaseline:
    """Fast multilingual linear baseline using combined word + char_wb TF-IDF features."""

    def __init__(self) -> None:
        self.vectorizer = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=12_000, sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20_000, sublinear_tf=True)),
            ]
        )
        self.team_clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.prio_clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.lang_clf = LogisticRegression(max_iter=1000)
        self.flag_clfs = {
            "churn_risk": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "legal_escalation": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "hostility_abuse": LogisticRegression(max_iter=1000, class_weight="balanced"),
        }

    def fit(self, train_rows: list[dict[str, Any]]) -> None:
        texts = [r["text"] for r in train_rows]
        x_tr = self.vectorizer.fit_transform(texts)
        self.team_clf.fit(x_tr, [TEAM_TO_IDX[r["decisions"]["team"]] for r in train_rows])
        self.prio_clf.fit(x_tr, [PRIO_TO_IDX[r["decisions"]["priority"]] for r in train_rows])
        self.lang_clf.fit(x_tr, [LANG_TO_IDX[r["decisions"]["language"]] for r in train_rows])
        for flag, clf in self.flag_clfs.items():
            clf.fit(x_tr, [1 if r["decisions"][flag] else 0 for r in train_rows])

    def predict_one(self, text: str) -> dict[str, Any]:
        x = self.vectorizer.transform([text])
        team_idx = int(self.team_clf.predict(x)[0])
        prio_idx = int(self.prio_clf.predict(x)[0])
        lang_idx = int(self.lang_clf.predict(x)[0])
        return {
            "team": TEAM_OPTIONS[team_idx],
            "priority": PRIORITY_OPTIONS[prio_idx],
            "language": LANGUAGE_OPTIONS[lang_idx],
            "churn_risk": bool(self.flag_clfs["churn_risk"].predict(x)[0]),
            "legal_escalation": bool(self.flag_clfs["legal_escalation"].predict(x)[0]),
            "hostility_abuse": bool(self.flag_clfs["hostility_abuse"].predict(x)[0]),
        }

    def evaluate(self, test_rows: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [r["text"] for r in test_rows]
        x_te = self.vectorizer.transform(texts)

        t_true = [TEAM_TO_IDX[r["decisions"]["team"]] for r in test_rows]
        p_true = [PRIO_TO_IDX[r["decisions"]["priority"]] for r in test_rows]
        l_true = [LANG_TO_IDX[r["decisions"]["language"]] for r in test_rows]

        t_pred = self.team_clf.predict(x_te).tolist()
        p_pred = self.prio_clf.predict(x_te).tolist()
        l_pred = self.lang_clf.predict(x_te).tolist()

        team_acc = float(accuracy_score(t_true, t_pred))
        team_f1 = float(f1_score(t_true, t_pred, average="macro", zero_division=0))
        prio_acc = float(accuracy_score(p_true, p_pred))
        p1_rec = float(
            recall_score(
                [1 if y == 0 else 0 for y in p_true],
                [1 if y == 0 else 0 for y in p_pred],
                zero_division=0,
            )
        )
        lang_acc = float(accuracy_score(l_true, l_pred))

        flag_metrics: dict[str, dict[str, float]] = {}
        flag_accs: list[float] = []
        for flag, clf in self.flag_clfs.items():
            f_true = [1 if r["decisions"][flag] else 0 for r in test_rows]
            f_pred = clf.predict(x_te).tolist()
            acc = float(accuracy_score(f_true, f_pred))
            prec = float(precision_score(f_true, f_pred, zero_division=0))
            rec = float(recall_score(f_true, f_pred, zero_division=0))
            f1 = float(f1_score(f_true, f_pred, zero_division=0))
            flag_accs.append(acc)
            flag_metrics[flag] = {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }

        overall_acc = float(np.mean([team_acc, prio_acc, *flag_accs, lang_acc]))
        return {
            "overall_accuracy": round(overall_acc, 4),
            "team_accuracy": round(team_acc, 4),
            "team_f1_macro": round(team_f1, 4),
            "priority_accuracy": round(prio_acc, 4),
            "p1_recall": round(p1_rec, 4),
            "churn_risk_accuracy": flag_metrics["churn_risk"]["accuracy"],
            "churn_risk_f1": flag_metrics["churn_risk"]["f1"],
            "churn_risk_recall": flag_metrics["churn_risk"]["recall"],
            "legal_escalation_accuracy": flag_metrics["legal_escalation"]["accuracy"],
            "legal_escalation_f1": flag_metrics["legal_escalation"]["f1"],
            "legal_escalation_recall": flag_metrics["legal_escalation"]["recall"],
            "hostility_abuse_accuracy": flag_metrics["hostility_abuse"]["accuracy"],
            "hostility_abuse_f1": flag_metrics["hostility_abuse"]["f1"],
            "hostility_abuse_recall": flag_metrics["hostility_abuse"]["recall"],
            "language_accuracy": round(lang_acc, 4),
            "flags": flag_metrics,
        }
