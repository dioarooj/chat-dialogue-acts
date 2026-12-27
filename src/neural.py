"""A neural dialogue-act tagger written from scratch in PyTorch, with conversation context.

Post encoder: word embeddings and character embeddings, each passed through
1-D convolutions (widths 2-4 for words, 2-5 for characters) and max-pooled.
Characters keep case and punctuation, so ":)", "?!" and "LOL" are visible.

Context model: the current post and up to k earlier human posts are encoded by
the same encoder; a flag says whether each earlier post was written by the same
user. A GRU reads the posts oldest to newest and the act is predicted from its
last state together with the current post's own encoding. k = 0 is the
post-only model.

Evaluation: the same leave-one-session-out protocol as the linear models
(train on 14 sessions, test on the 15th, pool predictions), 3 seeds.

    python -m src.neural            # about 50 minutes on a 4-core CPU
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut

from src.context import RESPONSIVE
from src.data import load_posts
from src.models import WORD_TOKENS

WORD_RE = re.compile(WORD_TOKENS)
MAX_WORDS, MAX_CHARS = 30, 80
PAD, UNK = 0, 1


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)][:MAX_WORDS] or ["<empty>"]


class Vocab:
    def __init__(self, texts, min_count: int = 2):
        wc = Counter(w for t in texts for w in words(t))
        cc = Counter(c for t in texts for c in t[:MAX_CHARS])
        self.w = {w: i + 2 for i, w in enumerate(sorted(x for x, n in wc.items() if n >= min_count))}
        self.c = {c: i + 2 for i, c in enumerate(sorted(x for x, n in cc.items() if n >= min_count))}

    def encode(self, texts) -> tuple[torch.Tensor, torch.Tensor]:
        W = torch.zeros(len(texts), MAX_WORDS, dtype=torch.long)
        C = torch.zeros(len(texts), MAX_CHARS, dtype=torch.long)
        for i, t in enumerate(texts):
            if t is None:  # missing context: all padding
                continue
            ws = [self.w.get(x, UNK) for x in words(t)]
            cs = [self.c.get(x, UNK) for x in (t[:MAX_CHARS] or " ")]
            W[i, :len(ws)] = torch.tensor(ws)
            C[i, :len(cs)] = torch.tensor(cs)
        return W, C


class PostEncoder(nn.Module):
    def __init__(self, n_words: int, n_chars: int, dim: int = 64, filters: int = 48):
        super().__init__()
        self.wemb = nn.Embedding(n_words, dim, padding_idx=PAD)
        self.cemb = nn.Embedding(n_chars, 24, padding_idx=PAD)
        self.wconv = nn.ModuleList(nn.Conv1d(dim, filters, k, padding=k - 1) for k in (2, 3, 4))
        self.cconv = nn.ModuleList(nn.Conv1d(24, filters, k, padding=k - 1) for k in (2, 3, 4, 5))
        self.out_dim = 7 * filters

    @staticmethod
    def pool(x, mask, convs):
        x = x.transpose(1, 2)
        outs = []
        for conv in convs:
            h = F.relu(conv(x))[:, :, : mask.shape[1]]
            h = h.masked_fill(~mask[:, None, :], -1e4)
            outs.append(h.max(dim=2).values)
        return torch.cat(outs, 1)

    def forward(self, W, C):
        return torch.cat([self.pool(self.wemb(W), W != PAD, self.wconv),
                          self.pool(self.cemb(C), C != PAD, self.cconv)], 1)


class ActTagger(nn.Module):
    def __init__(self, n_words: int, n_chars: int, n_classes: int, k: int, hidden: int = 128, dropout: float = 0.4):
        super().__init__()
        self.k = k
        self.enc = PostEncoder(n_words, n_chars)
        d = self.enc.out_dim
        self.drop = nn.Dropout(dropout)
        if k > 0:
            self.gru = nn.GRU(d + 2, hidden, batch_first=True)
            self.head = nn.Linear(d + hidden, n_classes)
        else:
            self.head = nn.Linear(d, n_classes)

    def forward(self, W, C, present=None, same_user=None):
        """W, C: (batch, k + 1, len); the last position is the current post.
        present: (batch, k + 1) bool, False for missing context. same_user: (batch, k + 1) float."""
        b, n = W.shape[:2]
        h = self.enc(W.flatten(0, 1), C.flatten(0, 1)).view(b, n, -1)
        cur = self.drop(h[:, -1])
        if self.k == 0:
            return self.head(cur)
        feats = torch.cat([h, present[..., None].float(), same_user[..., None]], -1)
        feats = feats * present[..., None]  # missing context is all zeros
        _, last = self.gru(self.drop(feats))
        return self.head(torch.cat([cur, self.drop(last[-1])], 1))


def tensors(df: pd.DataFrame, vocab: Vocab, k: int):
    n = k + 1
    texts, present, same = [], [], []
    for ctx, su, t in zip(df.context, df.context_same_user, df.text):
        ctx, su = list(ctx)[-k:] if k else [], list(su)[-k:] if k else []
        pad = k - len(ctx)
        texts += [None] * pad + ctx + [t]
        present.append([False] * pad + [True] * (len(ctx) + 1))
        same.append([0.0] * pad + [float(x) for x in su] + [1.0])
    W, C = vocab.encode(texts)
    return (W.view(len(df), n, -1), C.view(len(df), n, -1),
            torch.tensor(present), torch.tensor(same))


def train_predict(tr: pd.DataFrame, te: pd.DataFrame, labels: list[str], k: int, seed: int,
                  epochs: int = 8, batch: int = 64, lr: float = 2e-3) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    vocab = Vocab(tr.text)
    lab = {l: i for i, l in enumerate(labels)}
    y = torch.tensor([lab[l] for l in tr.label])
    Xtr, Xte = tensors(tr, vocab, k), tensors(te, vocab, k)
    model = ActTagger(len(vocab.w) + 2, len(vocab.c) + 2, len(labels), k)
    counts = torch.bincount(y, minlength=len(labels)).float().clamp(min=1)
    weight = (counts.sum() / counts) ** 0.5  # softened class weights for the imbalance
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(y)).split(batch):
            loss = F.cross_entropy(model(*(x[idx] for x in Xtr)), y[idx], weight=weight)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return np.array(labels)[model(*Xte).argmax(1).numpy()]


def loso(df: pd.DataFrame, k: int, seed: int) -> np.ndarray:
    labels = sorted(df.label.unique())
    pred = np.empty(len(df), dtype=object)
    for tr, te in LeaveOneGroupOut().split(df, df.label, df.session):
        pred[te] = train_predict(df.iloc[tr], df.iloc[te], labels, k, seed)
    return pred


def main(seeds=(0, 1, 2), ks=(0, 3)) -> None:
    torch.set_num_threads(4)
    df = load_posts()
    out = {}
    for k in ks:
        macro, resp, per = [], [], []
        t0 = time.perf_counter()
        for s in seeds:
            p = loso(df, k, s)
            macro.append(f1_score(df.label, p, average="macro", zero_division=0))
            resp.append(f1_score(df.label, p, average=None, labels=RESPONSIVE, zero_division=0).mean())
            per.append(f1_score(df.label, p, average=None, labels=sorted(df.label.unique()), zero_division=0))
        out[f"neural, last {k} posts"] = {
            "macro_f1_mean": round(float(np.mean(macro)), 4), "macro_f1_sd": round(float(np.std(macro, ddof=1)), 4),
            "responsive_acts_f1_mean": round(float(np.mean(resp)), 4),
            "per_act_f1_mean": dict(zip(sorted(df.label.unique()), np.round(np.mean(per, 0), 4).tolist())),
            "seeds": list(seeds), "cpu_minutes": round((time.perf_counter() - t0) / 60, 1)}
        print(k, out[f"neural, last {k} posts"])
    Path("results/neural.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
