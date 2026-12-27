"""Which dialogue acts carry emotion, and does a chat-room tagger transfer to everyday dialogue?

Part 1 (gold labels, DailyDialog): association between the act and the emotion of a
turn, and between the act of a turn and the emotion of the reply.
Part 2 (transfer): the word+char SVM trained on all NPS Chat posts tags DailyDialog
test turns; its two question acts are compared with DailyDialog's gold "question",
and its "Emotion" act with DailyDialog's gold emotions.

Writes results/emotion_acts.json and results/figures/emotion_by_act.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import precision_recall_fscore_support

from src.dailydialog import load_turns
from src.data import load_posts
from src.models import MODELS

ACT_ORDER = ["inform", "question", "directive", "commissive"]
EMO_ORDER = ["happiness", "surprise", "sadness", "anger", "disgust", "fear"]


def cramers_v(table: pd.DataFrame) -> tuple[float, float]:
    chi2, p, _, _ = chi2_contingency(table.values)
    n = table.values.sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))), float(p)


def residuals(table: pd.DataFrame) -> pd.DataFrame:
    """Adjusted standardised residuals: |r| > 3 is a clear over- or under-representation."""
    obs = table.values.astype(float)
    n = obs.sum(); r = obs.sum(1, keepdims=True); c = obs.sum(0, keepdims=True)
    exp = r @ c / n
    res = (obs - exp) / np.sqrt(exp * (1 - r / n) * (1 - c / n))
    return pd.DataFrame(res, index=table.index, columns=table.columns)


def dialogue_bootstrap(df: pd.DataFrame, stat, n: int = 1000, seed: int = 0) -> list[float]:
    """95% interval resampling whole dialogues, since turns of a dialogue are not independent."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("dialogue")]
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(groups), len(groups))
        vals.append(stat(pd.concat([groups[i] for i in idx])))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def gold_analysis(dd: pd.DataFrame) -> dict:
    out = {"turns": len(dd), "dialogues": int(dd.dialogue.nunique()),
           "share_emotional": round(float(dd.emotional.mean()), 4)}
    rate = dd.groupby("act").emotional.mean().reindex(ACT_ORDER)
    sub = dd[dd.dialogue.isin(dd.dialogue.drop_duplicates().sample(frac=1, random_state=0)[:3000])]
    out["share_emotional_by_act"] = {
        a: {"rate": round(float(rate[a]), 4),
            "ci95_by_dialogue": dialogue_bootstrap(sub, lambda d, a=a: d[d.act == a].emotional.mean(), n=300)}
        for a in ACT_ORDER}
    emo = dd[dd.emotional]
    table = pd.crosstab(emo.act, emo.emotion).reindex(index=ACT_ORDER, columns=EMO_ORDER).fillna(0)
    v, p = cramers_v(pd.crosstab(dd.act, dd.emotional))
    v2, p2 = cramers_v(table)
    out["act_vs_emotional"] = {"cramers_v": round(v, 4), "p": p}
    out["act_vs_which_emotion"] = {"cramers_v": round(v2, 4), "p": p2,
                                   "share_of_each_emotion_by_act": (table / table.sum(0)).round(4).to_dict(),
                                   "adjusted_residuals": residuals(table).round(1).to_dict()}
    rep = dd.dropna(subset=["prev_act"])
    out["reply_emotional_by_previous_act"] = {
        a: round(float(rep[rep.prev_act == a].emotional.mean()), 4) for a in ACT_ORDER}
    out["reply_emotional_by_previous_emotional"] = {
        "previous turn emotional": round(float(rep[rep.prev_emotional == True].emotional.mean()), 4),  # noqa: E712
        "previous turn neutral": round(float(rep[rep.prev_emotional == False].emotional.mean()), 4)}  # noqa: E712
    # the same reply table split by whether the previous turn was emotional, to separate act from emotion
    out["reply_emotional_by_previous_act_and_emotion"] = {
        a: {str(e): round(float(rep[(rep.prev_act == a) & (rep.prev_emotional == e)].emotional.mean()), 4)
            for e in (False, True)} for a in ACT_ORDER}
    return out, table, rate


def transfer(dd: pd.DataFrame) -> dict:
    nps = load_posts()
    model = MODELS["svm_word+char"]().fit(nps, nps.label)
    test = dd[dd.split == "test"].copy()
    test["nps_act"] = model.predict(test[["text"]])
    is_q = test.nps_act.isin(["whQuestion", "ynQuestion"])
    p, r, f, _ = precision_recall_fscore_support(test.act == "question", is_q, average="binary")
    has_qmark = test.text.str.contains(r"\?")
    p0, r0, f0, _ = precision_recall_fscore_support(test.act == "question", has_qmark, average="binary")
    emo_tag = test.nps_act == "Emotion"
    out = {"test_turns": len(test),
           "question": {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f), 4)},
           "question_mark_rule": {"precision": round(float(p0), 4), "recall": round(float(r0), 4), "f1": round(float(f0), 4)},
           "share_of_gold_questions_with_question_mark": round(float(test[test.act == "question"].text.str.contains(r"\?").mean()), 4),
           "nps_emotion_tag": {
               "share_of_emotional_turns_tagged_Emotion": round(float(emo_tag[test.emotional].mean()), 4),
               "share_of_neutral_turns_tagged_Emotion": round(float(emo_tag[~test.emotional].mean()), 4),
               "precision_for_any_emotion": round(float(test[emo_tag].emotional.mean()), 4) if emo_tag.any() else None},
           "nps_acts_on_dailydialog": test.nps_act.value_counts(normalize=True).round(4).to_dict(),
           "nps_act_by_gold_act": pd.crosstab(test.act, test.nps_act, normalize="index").round(3).to_dict(orient="index")}
    return out


def figure(table: pd.DataFrame, rate: pd.Series, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 2]})
    ax = axes[0]
    ax.barh(ACT_ORDER[::-1], rate[ACT_ORDER[::-1]] * 100, color="#4a7fb5")
    for i, a in enumerate(ACT_ORDER[::-1]):
        ax.text(rate[a] * 100 + 0.5, i, f"{rate[a] * 100:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("turns with an emotion label (%)"); ax.set_xlim(0, max(rate) * 130)
    ax.set_title("How often each act carries emotion")
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    res = residuals(table)
    lim = float(np.abs(res.values).max())
    im = ax.imshow(res.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(EMO_ORDER)), EMO_ORDER); ax.set_yticks(range(len(ACT_ORDER)), ACT_ORDER)
    for i in range(len(ACT_ORDER)):
        for j in range(len(EMO_ORDER)):
            ax.text(j, i, f"{int(table.values[i, j])}", ha="center", va="center", fontsize=8,
                    color="white" if abs(res.values[i, j]) > lim * 0.6 else "black")
    ax.set_title("Which emotion, given the act (counts; colour = adjusted residual)")
    fig.colorbar(im, ax=ax, label="more (red) or fewer (blue) than expected")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main() -> None:
    dd = load_turns()
    gold, table, rate = gold_analysis(dd)
    out = {"gold_dailydialog": gold, "transfer_nps_to_dailydialog": transfer(dd)}
    Path("results/emotion_acts.json").write_text(json.dumps(out, indent=2) + "\n")
    figure(table, rate, Path("results/figures/emotion_by_act.png"))
    print(json.dumps(out, indent=2)[:4000])


if __name__ == "__main__":
    main()
