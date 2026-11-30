"""Word n-gram LM (interpolated Kneser-Ney) in pure Python, plus an adapter for pyctcdecode's beam search.

kenlm does not build on Python 3.13 here (locally or on molab), and the training text is small (a few million
words), so plain dicts are enough. Text must be in the CTC target space (`normalize.tonal_target`, NFD) so LM
words and decoder words are spelled identically. Only provided transcripts may be used (competition rules).
"""
from __future__ import annotations

import math
import pickle
from collections import Counter

BOS, EOS = "<s>", "</s>"


class KneserNeyLM:
    def __init__(self, order: int = 3):
        self.order = order

    def fit(self, sentences):
        n_max = self.order
        top = Counter()
        for s in sentences:
            toks = [BOS] * (n_max - 1) + s.split() + [EOS]
            for i in range(n_max - 1, len(toks)):
                top[tuple(toks[i - n_max + 1:i + 1])] += 1
        counts = {n_max: top}
        for n in range(n_max - 1, 0, -1):            # continuation counts: distinct left extensions
            c = Counter()
            for g in counts[n + 1]:
                c[g[1:]] += 1
            counts[n] = c
        self.vocab = {g[0] for g in counts[1]} - {BOS}
        self.disc, self.total, self.types = {}, {}, {}
        for n, c in counts.items():
            coc = Counter(v for v in c.values() if v <= 2)
            n1, n2 = coc.get(1, 0), coc.get(2, 0)
            self.disc[n] = n1 / (n1 + 2 * n2) if n1 + n2 else 0.5
            tot, typ = Counter(), Counter()
            for g, v in c.items():
                tot[g[:-1]] += v
                typ[g[:-1]] += 1
            self.total[n], self.types[n] = dict(tot), dict(typ)
        self.counts = {n: dict(c) for n, c in counts.items()}
        self.uniform = 1.0 / (len(self.vocab) + 2)     # + </s> + <unk>
        self._cache = {}
        return self

    def logprob(self, word: str, hist: tuple) -> float:
        """Natural-log P(word | hist); hist holds up to order-1 previous words (BOS-padded)."""
        key = (hist, word)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        p = self.uniform
        for n in range(1, self.order + 1):
            if n - 1 > len(hist):
                break
            ctx = hist[len(hist) - (n - 1):] if n > 1 else ()
            tot = self.total[n].get(ctx)
            if not tot:
                continue
            d = self.disc[n]
            p = max(self.counts[n].get(ctx + (word,), 0) - d, 0.0) / tot + d * self.types[n][ctx] / tot * p
        lp = math.log(p)
        if len(self._cache) < 5_000_000:
            self._cache[key] = lp
        return lp

    def perplexity(self, sentences):
        lp = n = 0
        for s in sentences:
            h = (BOS,) * (self.order - 1)
            for w in s.split() + [EOS]:
                lp += self.logprob(w, h)
                h = (h + (w,))[1:] if self.order > 1 else ()
                n += 1
        return math.exp(-lp / max(1, n))

    def save(self, path):
        self._cache = {}
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            lm = pickle.load(f)
        lm._cache = {}
        return lm


def make_pyctc_lm(lm: KneserNeyLM, alpha=0.5, beta=1.0, unk_offset=-10.0):
    """pyctcdecode language model backed by KneserNeyLM (same score semantics as its kenlm LanguageModel)."""
    from pyctcdecode.language_model import AbstractLanguageModel

    class PyctcLM(AbstractLanguageModel):
        def __init__(self):
            self.lm, self.alpha, self.beta, self.unk_offset = lm, alpha, beta, unk_offset
            self.prefixes = {w[:i] for w in lm.vocab for i in range(1, len(w) + 1)}

        @property
        def order(self):
            return self.lm.order

        def get_start_state(self):
            return (BOS,) * (self.lm.order - 1)

        def score_partial_token(self, partial_token):
            s = 0.0 if partial_token in self.prefixes else self.unk_offset
            return s * len(partial_token) / 6 if len(partial_token) > 6 else s

        def score(self, prev_state, word, is_last_word=False):
            lp = self.lm.logprob(word, prev_state)
            if word not in self.lm.vocab:
                lp += self.unk_offset
            state = (prev_state + (word,))[1:] if self.lm.order > 1 else ()
            if is_last_word:
                lp += self.lm.logprob(EOS, state)
            return self.alpha * lp + self.beta, state

        def reset_params(self, **params):
            for k, v in params.items():
                setattr(self, k, v)

    return PyctcLM()


def ctc_labels(processor):
    """pyctcdecode labels in vocab-id order: blank = '', word delimiter = ' '."""
    tok = processor.tokenizer
    inv = {i: t for t, i in tok.get_vocab().items()}
    labels = []
    for i in range(len(inv)):
        t = inv[i]
        labels.append("" if t == tok.pad_token else " " if t == tok.word_delimiter_token else
                      "⁇" if t == tok.unk_token else t)
    return labels
