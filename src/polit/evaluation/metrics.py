"""Метрики качества: слова, символы, редкие слова, имена, пунктуация, выдумки и пропуски."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from rapidfuzz.distance import Levenshtein

from . import lexicon
from .normalize import Token, tokenize

# Столько лишних или пропущенных слов подряд считаем уже не ошибкой слуха, а сбоем модели.
RUN_LENGTH = 5
_SENTENCE_END = frozenset(".?!…")


@dataclass(slots=True)
class Alignment:
    """pairs[i] — номер слова гипотезы для i-го слова эталона, None если слово пропущено."""

    pairs: list[int | None]
    correct: list[bool]
    inserted_before: list[int]  # длина len(ref) + 1: сколько лишних слов перед i-м словом эталона
    inserted_words: list[int]


@dataclass(slots=True)
class Report:
    words: int
    wer: float
    wer_low: float
    wer_high: float
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    rare_total: int
    rare_correct: int
    names_total: int
    names_correct: int
    punctuation_f1: float
    invented_words: int
    skipped_words: int
    foreign_words: int
    unknown_words: int
    top_errors: list[tuple[str, str, int]] = field(default_factory=list)

    @property
    def rare_accuracy(self) -> float | None:
        return self.rare_correct / self.rare_total if self.rare_total else None

    @property
    def names_accuracy(self) -> float | None:
        return self.names_correct / self.names_total if self.names_total else None


def align(ref: list[str], hyp: list[str]) -> Alignment:
    pairs: list[int | None] = [None] * len(ref)
    correct = [False] * len(ref)
    inserted_before = [0] * (len(ref) + 1)
    inserted_words: list[int] = []
    for op in Levenshtein.opcodes(ref, hyp):
        if op.tag in ("equal", "replace"):
            for r, h in zip(range(op.src_start, op.src_end), range(op.dest_start, op.dest_end), strict=True):
                pairs[r] = h
                correct[r] = op.tag == "equal"
        elif op.tag == "insert":
            inserted_before[op.src_start] += op.dest_end - op.dest_start
            inserted_words += range(op.dest_start, op.dest_end)
    return Alignment(pairs, correct, inserted_before, inserted_words)


def names(tokens: list[Token]) -> list[bool]:
    """Имя — слово с большой буквы не в начале предложения и не в начале реплики."""
    flags, sentence_start = [], True
    for token in tokens:
        flags.append(token.raw[:1].isupper() and not sentence_start)
        sentence_start = bool(token.marks & (_SENTENCE_END | {"—", ":"}))
    return flags


def evaluate(reference: str, hypothesis: str, seed: int = 0) -> Report:
    ref, hyp = tokenize(reference), tokenize(hypothesis)
    if not ref:
        raise ValueError("Эталонный текст пуст")
    ref_words, hyp_words = [t.norm for t in ref], [t.norm for t in hyp]
    a = align(ref_words, hyp_words)

    errors = [(not ok) + a.inserted_before[i] for i, ok in enumerate(a.correct)]
    errors[-1] += a.inserted_before[len(ref)]
    low, high = _interval(errors, seed)

    rare = [lexicon.is_rare(w) for w in ref_words]
    named = names(ref)
    ref_text, hyp_text = " ".join(ref_words), " ".join(hyp_words)
    replaced = Counter(
        (ref_words[r], hyp_words[h]) for r, h in enumerate(a.pairs) if h is not None and not a.correct[r]
    )
    return Report(
        words=len(ref),
        wer=sum(errors) / len(ref),
        wer_low=low,
        wer_high=high,
        cer=Levenshtein.distance(ref_text, hyp_text) / len(ref_text),
        substitutions=sum(replaced.values()),
        deletions=sum(h is None for h in a.pairs),
        insertions=len(a.inserted_words),
        rare_total=sum(rare),
        rare_correct=sum(r and ok for r, ok in zip(rare, a.correct, strict=True)),
        names_total=sum(named),
        names_correct=sum(n and ok for n, ok in zip(named, a.correct, strict=True)),
        punctuation_f1=_punctuation_f1(ref, hyp, a),
        invented_words=sum(n for n in a.inserted_before if n >= RUN_LENGTH),
        skipped_words=_long_runs([h is None for h in a.pairs]),
        foreign_words=sum(map(lexicon.has_foreign_letters, hyp_words)),
        unknown_words=len({w for w in hyp_words if not lexicon.is_known(w)} - set(ref_words)),
        top_errors=[(r, h, n) for (r, h), n in replaced.most_common(15)],
    )


def _long_runs(flags: list[bool]) -> int:
    total = run = 0
    for flag in [*flags, False]:
        if flag:
            run += 1
        else:
            total += run if run >= RUN_LENGTH else 0
            run = 0
    return total


def _interval(errors: list[int], seed: int, block: int = 40, rounds: int = 1000) -> tuple[float, float]:
    """95%-й интервал WER: бутстреп по блокам, потому что соседние ошибки связаны."""
    blocks = [errors[i : i + block] for i in range(0, len(errors), block)]
    sums = [(sum(b), len(b)) for b in blocks]
    rng = random.Random(seed)
    rates = []
    for _ in range(rounds):
        sample = rng.choices(sums, k=len(sums))
        rates.append(sum(e for e, _ in sample) / sum(n for _, n in sample))
    rates.sort()
    return rates[int(rounds * 0.025)], rates[int(rounds * 0.975) - 1]


def _punctuation_f1(ref: list[Token], hyp: list[Token], a: Alignment) -> float:
    """F1 знаков после слов, которым нашлась пара. После пропущенных слов знаки не оцениваются."""
    hit = missed = extra = 0
    for r, h in enumerate(a.pairs):
        if h is None:
            continue
        want, got = ref[r].marks, hyp[h].marks
        hit += len(want & got)
        missed += len(want - got)
        extra += len(got - want)
    return 2 * hit / (2 * hit + missed + extra) if hit else 0.0
