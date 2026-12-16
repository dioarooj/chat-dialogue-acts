"""Feature pipelines and classifiers compared in the experiments."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

# Keep punctuation and emoticons as tokens: "?" and ":)" carry most of the signal.
WORD_TOKENS = r"(?u)[:;=8][-o']?[()dpDP\[\]/\\|]+|\w+|[?!.]+|[^\s\w]"


def word_vec(**kw):
    return TfidfVectorizer(token_pattern=WORD_TOKENS, ngram_range=(1, 2),
                           sublinear_tf=True, min_df=1, lowercase=True, **kw)


def char_vec(**kw):
    # lowercase=False so shouting ("LOL", "WHAT") stays visible for Emphasis.
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5),
                           sublinear_tf=True, min_df=2, lowercase=False, **kw)


def text_only(features: str):
    if features == "word":
        return ColumnTransformer([("w", word_vec(), "text")])
    if features == "char":
        return ColumnTransformer([("c", char_vec(), "text")])
    if features == "word+char":
        return ColumnTransformer([("w", word_vec(), "text"), ("c", char_vec(), "text")])
    raise ValueError(features)


def with_context():
    """Current post (word+char) plus the previous human post (word, down-weighted)."""
    return ColumnTransformer(
        [("w", word_vec(), "text"), ("c", char_vec(), "text"), ("prev", word_vec(), "prev_text")],
        transformer_weights={"w": 1.0, "c": 1.0, "prev": 0.5},
    )


MODELS = {
    "majority": lambda: Pipeline([("f", text_only("word")), ("clf", DummyClassifier(strategy="most_frequent"))]),
    "nb_word": lambda: Pipeline([("f", text_only("word")), ("clf", ComplementNB(alpha=0.3))]),
    "logreg_word": lambda: Pipeline([("f", text_only("word")), ("clf", LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))]),
    "logreg_char": lambda: Pipeline([("f", text_only("char")), ("clf", LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))]),
    "svm_word+char": lambda: Pipeline([("f", text_only("word+char")), ("clf", LinearSVC(C=0.5, class_weight="balanced"))]),
    "svm_word+char+context": lambda: Pipeline([("f", with_context()), ("clf", LinearSVC(C=0.5, class_weight="balanced"))]),
}
