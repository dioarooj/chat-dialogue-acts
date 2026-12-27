"""DailyDialog (Li et al., 2017): every turn has a gold dialogue act and a gold emotion.

The files come from a pinned commit of a public mirror; set DAILYDIALOG_DIR to use
a local copy instead. Each line is one dialogue, turns separated by "__eou__".
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import pandas as pd

MIRROR = ("https://raw.githubusercontent.com/gguibon/ProtoSeq/"
          "ba224e89fe62378263192ebf5e15ff5a46e98efb/data/{split}/dialogues{kind}_{split}.txt")
ACTS = {1: "inform", 2: "question", 3: "directive", 4: "commissive"}
EMOTIONS = {0: "no emotion", 1: "anger", 2: "disgust", 3: "fear", 4: "happiness", 5: "sadness", 6: "surprise"}
CACHE = Path("data/dailydialog")


def _path(split: str, kind: str) -> Path:
    name = f"dialogues{kind}_{split}.txt"
    if os.environ.get("DAILYDIALOG_DIR"):
        return Path(os.environ["DAILYDIALOG_DIR"]) / name
    p = CACHE / name
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MIRROR.format(split=split, kind=kind), p)
    return p


def parse(text_line: str, act_line: str, emo_line: str) -> list[tuple[str, int, int]]:
    turns = [t.strip() for t in text_line.strip().split("__eou__")]
    turns = [t for t in turns if t]
    acts = [int(x) for x in act_line.split()]
    emos = [int(x) for x in emo_line.split()]
    if not (len(turns) == len(acts) == len(emos)):
        return []
    return list(zip(turns, acts, emos))


def load_turns(splits=("train", "validation", "test"), dedupe: bool = True) -> pd.DataFrame:
    """One row per turn. Dialogues that appear verbatim more than once are kept once."""
    rows, seen = [], set()
    for split in splits:
        lines = [_path(split, k).read_text(encoding="utf-8").splitlines() for k in ("", "_act", "_emotion")]
        for d, (t, a, e) in enumerate(zip(*lines)):
            turns = parse(t, a, e)
            key = tuple(x[0] for x in turns)
            if not turns or (dedupe and key in seen):
                continue
            seen.add(key)
            for i, (text, act, emo) in enumerate(turns):
                rows.append({"split": split, "dialogue": f"{split}-{d}", "turn": i, "text": text,
                             "act": ACTS[act], "emotion": EMOTIONS[emo]})
    df = pd.DataFrame(rows)
    df["emotional"] = df.emotion != "no emotion"
    g = df.groupby("dialogue")
    df["prev_act"] = g.act.shift(1)
    df["prev_emotion"] = g.emotion.shift(1)
    df["prev_emotional"] = g.emotional.shift(1)
    return df
