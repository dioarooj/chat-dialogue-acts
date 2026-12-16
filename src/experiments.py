"""Run all experiments and write results/*.json and figures.

Evaluation 1, leave-one-session-out: train on 14 chat sessions, test on the
held-out one, repeat for all 15. Predictions are pooled before scoring.

Evaluation 2, cross-room transfer: train on all sessions of one age room,
test on every other room, to see whether chat style differs by age group.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score)
from sklearn.model_selection import LeaveOneGroupOut

from src.data import load_posts
from src.models import MODELS

warnings.filterwarnings("ignore", category=FutureWarning)

RESULTS = Path("results")
FIGS = RESULTS / "figures"


def loso_predictions(df: pd.DataFrame, name: str) -> np.ndarray:
    preds = np.empty(len(df), dtype=object)
    for tr, te in LeaveOneGroupOut().split(df, df.label, df.session):
        model = MODELS[name]()
        model.fit(df.iloc[tr], df.label.iloc[tr])
        preds[te] = model.predict(df.iloc[te])
    return preds


def scores(y, p) -> dict:
    return {
        "accuracy": round(accuracy_score(y, p), 4),
        "macro_f1": round(f1_score(y, p, average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y, p, average="weighted", zero_division=0), 4),
    }


def run_loso(df: pd.DataFrame) -> dict:
    out = {}
    for name in MODELS:
        p = loso_predictions(df, name)
        out[name] = scores(df.label, p)
        out[name]["per_class_f1"] = {
            k: round(v["f1-score"], 4)
            for k, v in classification_report(df.label, p, output_dict=True, zero_division=0).items()
            if k not in ("accuracy", "macro avg", "weighted avg")
        }
        print(f"{name:24s} {out[name]['accuracy']:.3f} acc  {out[name]['macro_f1']:.3f} macro-F1")
        if name == "svm_word+char+context":
            df = df.assign(pred=p)
            df[df.label != df.pred][["session", "prev_text", "text", "label", "pred"]].to_csv(
                RESULTS / "errors_best_model.csv", index=False)
            labels = df.label.value_counts().index.tolist()
            fig, ax = plt.subplots(figsize=(9, 8))
            ConfusionMatrixDisplay.from_predictions(df.label, df.pred, labels=labels, normalize="true",
                                                    values_format=".2f", ax=ax, cmap="Blues",
                                                    xticks_rotation=60, colorbar=False)
            ax.set_title("Word+char SVM with previous-post context\nleave-one-session-out, row-normalised")
            fig.tight_layout()
            fig.savefig(FIGS / "confusion_matrix_best.png", dpi=130)
            plt.close(fig)
    return out


def run_cross_room(df: pd.DataFrame, name: str = "svm_word+char") -> dict:
    rooms = ["teens", "20s", "30s", "40s", "adults"]
    mat = pd.DataFrame(index=rooms, columns=rooms, dtype=float)
    for a in rooms:
        model = MODELS[name]()
        tr = df[df.room == a]
        model.fit(tr, tr.label)
        for b in rooms:
            if a == b:
                continue
            te = df[df.room == b]
            mat.loc[a, b] = f1_score(te.label, model.predict(te), average="macro", zero_division=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat.values.astype(float), cmap="viridis", vmin=0.2, vmax=0.6)
    ax.set_xticks(range(5), rooms); ax.set_yticks(range(5), rooms)
    ax.set_xlabel("tested on room"); ax.set_ylabel("trained on room")
    for i in range(5):
        for j in range(5):
            v = mat.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white")
    ax.set_title("Cross-room transfer (macro-F1)")
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(FIGS / "cross_room_transfer.png", dpi=130)
    plt.close(fig)
    return {a: {b: (None if np.isnan(mat.loc[a, b]) else round(float(mat.loc[a, b]), 4)) for b in rooms} for a in rooms}


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    df = load_posts()
    print(f"{len(df)} human posts, {df.session.nunique()} sessions, {df.label.nunique()} dialogue acts")
    loso = run_loso(df)
    (RESULTS / "loso.json").write_text(json.dumps(loso, indent=2))
    cross = run_cross_room(df)
    (RESULTS / "cross_room.json").write_text(json.dumps(cross, indent=2))
    sizes = df.groupby("room").size().to_dict()
    (RESULTS / "data_stats.json").write_text(json.dumps(
        {"posts": len(df), "labels": df.label.value_counts().to_dict(), "posts_per_room": sizes}, indent=2))


if __name__ == "__main__":
    main()
