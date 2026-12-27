import numpy as np
import pandas as pd
import pytest
import torch

from src.context import add_context_columns, pipeline
from src.dailydialog import parse
from src.data import MAX_CONTEXT, load_posts, normalise
from src.emotion_acts import cramers_v, residuals
from src.neural import ActTagger, Vocab, tensors, train_predict


@pytest.fixture(scope="module")
def posts():
    return load_posts()


def test_corpus_size_and_labels(posts):
    assert len(posts) == 7935
    assert posts.label.nunique() == 14
    assert "System" not in set(posts.label)


def test_user_names_are_masked():
    assert normalise("hi 10-19-20sUser7 !") == "hi <user> !"


def test_context_columns(posts):
    assert posts.context.map(len).max() == MAX_CONTEXT
    assert (posts.context.map(len) == posts.context_same_user.map(len)).all()
    first = posts.groupby("session").head(1)
    assert (first.context.map(len) == 0).all() and (first.prev_text == "").all()
    with_ctx = posts[posts.context.map(len) > 0]
    assert (with_ctx.context.map(lambda c: c[-1]) == with_ctx.prev_text).all()
    # within a session, the previous human post is the text of the row before
    s = posts[posts.session == posts.session.iloc[0]]
    assert (s.prev_text.iloc[1:].values == s.text.iloc[:-1].values).all()


def test_prev_other_is_by_another_user(posts):
    s = posts[posts.session == posts.session.iloc[0]].reset_index(drop=True)
    for i in range(1, 200):
        if s.prev_other_text[i]:
            earlier = s.iloc[:i]
            others = earlier[earlier.user != s.user[i]]
            assert others.text.iloc[-1] == s.prev_other_text[i]


def test_context_pipeline_fits(posts):
    df = add_context_columns(posts.head(600))
    m = pipeline(k=2, other_user=True).fit(df, df.label)
    assert len(m.predict(df.head(5))) == 5


def test_dailydialog_parse():
    turns = parse("Hi ! __eou__ How are you ? __eou__", "1 2", "4 0")
    assert turns == [("Hi !", 1, 4), ("How are you ?", 2, 0)]
    assert parse("a __eou__ b __eou__", "1", "0 0") == []  # misaligned lines are skipped


def test_association_measures():
    perfect = pd.DataFrame([[50, 0], [0, 50]])
    assert cramers_v(perfect)[0] == pytest.approx(1.0, abs=0.03)
    independent = pd.DataFrame([[20, 40], [30, 60]])
    assert np.abs(residuals(independent).values).max() < 1e-9


def test_tensors_pad_missing_context(posts):
    df = posts.head(3)  # the first post of a session has no context
    v = Vocab(posts.text.head(500))
    W, C, present, same = tensors(df, v, k=3)
    assert W.shape[:2] == (3, 4) and present.shape == (3, 4)
    assert present[0].tolist() == [False, False, False, True]
    assert (W[0, :3] == 0).all() and same[0, -1] == 1.0


def test_tagger_shapes_and_context_masking():
    torch.manual_seed(0)
    m = ActTagger(50, 30, 5, k=2).eval()
    W = torch.randint(2, 50, (4, 3, 10)); C = torch.randint(2, 30, (4, 3, 20))
    present = torch.tensor([[True] * 3] * 4); same = torch.zeros(4, 3)
    assert m(W, C, present, same).shape == (4, 5)
    # missing context must give the same output whatever its tokens are
    present[:, 0] = False
    W2 = W.clone(); W2[:, 0] = torch.randint(2, 50, (4, 10))
    assert torch.allclose(m(W, C, present, same), m(W2, C, present, same), atol=1e-6)


def test_neural_tagger_learns_easy_acts(posts):
    df = posts[posts.label.isin(["Greet", "whQuestion", "Emotion"])]
    tr, te = df.iloc[:900], df.iloc[900:1200]
    pred = train_predict(tr, te, sorted(df.label.unique()), k=1, seed=0, epochs=4)
    assert (pred == te.label.values).mean() > 0.8
