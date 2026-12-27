"""How much conversation context helps the linear model.

Leave-one-session-out, word+char SVM on the current post plus:
  - the last k human posts (k = 0..5), each as its own down-weighted bag of words
  - only the last post written by *another* user (the most likely thing being answered)
Writes results/context.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import MAX_CONTEXT, load_posts
from src.models import char_vec, word_vec

RESPONSIVE = ["Accept", "Reject", "yAnswer", "nAnswer", "Clarify", "Continuer"]


def add_context_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for j in range(1, MAX_CONTEXT + 1):  # ctx1 = previous post, ctx2 = the one before ...
        df[f"ctx{j}"] = [c[-j] if len(c) >= j else "" for c in df.context]
    return df


def pipeline(k: int = 0, other_user: bool = False, weight: float = 0.5) -> Pipeline:
    parts = [("w", word_vec(), "text"), ("c", char_vec(), "text")]
    weights = {"w": 1.0, "c": 1.0}
    if other_user:
        parts.append(("o", word_vec(), "prev_other_text")); weights["o"] = weight
    for j in range(1, k + 1):
        parts.append((f"p{j}", word_vec(), f"ctx{j}")); weights[f"p{j}"] = weight / j
    return Pipeline([("f", ColumnTransformer(parts, transformer_weights=weights)),
                     ("clf", LinearSVC(C=0.5, class_weight="balanced"))])


def loso(df: pd.DataFrame, make) -> np.ndarray:
    pred = np.empty(len(df), dtype=object)
    for tr, te in LeaveOneGroupOut().split(df, df.label, df.session):
        m = make().fit(df.iloc[tr], df.label.iloc[tr])
        pred[te] = m.predict(df.iloc[te])
    return pred


def summarise(df: pd.DataFrame, pred: np.ndarray) -> dict:
    per = f1_score(df.label, pred, average=None, labels=RESPONSIVE, zero_division=0)
    return {"macro_f1": round(f1_score(df.label, pred, average="macro", zero_division=0), 4),
            "responsive_acts_f1": round(float(per.mean()), 4),
            "per_responsive_act": {a: round(float(v), 4) for a, v in zip(RESPONSIVE, per)}}


def main() -> None:
    df = add_context_columns(load_posts())
    out = {}
    for k in range(MAX_CONTEXT + 1):
        out[f"last {k} posts"] = summarise(df, loso(df, lambda: pipeline(k)))
        print(k, out[f"last {k} posts"]["macro_f1"], out[f"last {k} posts"]["responsive_acts_f1"])
    out["last post by another user"] = summarise(df, loso(df, lambda: pipeline(0, other_user=True)))
    print("other", out["last post by another user"])
    Path("results/context.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
