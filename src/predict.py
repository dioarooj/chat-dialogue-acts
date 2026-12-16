"""Train the best model on the whole corpus and tag new chat messages.

    python -m src.predict "hey everyone" "where r u from?" "lol" "gotta go, bye"

The model is cached in models/dialogue_act_svm.joblib after the first run.
Each message is tagged with the previous message as context.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

from src.data import load_posts, normalise
from src.models import MODELS

MODEL_PATH = Path("models/dialogue_act_svm.joblib")


def get_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    df = load_posts()
    model = MODELS["svm_word+char+context"]()
    model.fit(df, df.label)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


def tag(messages: list[str]) -> list[str]:
    texts = [normalise(m) for m in messages]
    frame = pd.DataFrame({"text": texts, "prev_text": [""] + texts[:-1]})
    return list(get_model().predict(frame))


if __name__ == "__main__":
    msgs = sys.argv[1:] or ["hey everyone", "where r u from?", "lol", "yes", "ok cool", "gotta go, bye all"]
    for m, act in zip(msgs, tag(msgs)):
        print(f"{act:12s} {m}")
