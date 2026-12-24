"""Единый формат транскрипта для всех моделей распознавания."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Word:
    """Слово вместе со стоящей при нём пунктуацией, как его вернула модель.

    Время (в секундах от начала отрывка) и уверенность (0..1) есть не у всех моделей.
    """

    text: str
    start: float | None = None
    end: float | None = None
    confidence: float | None = None


@dataclass(slots=True)
class Transcript:
    model: str
    words: list[Word]
    audio_seconds: float
    elapsed_seconds: float
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def has_timings(self) -> bool:
        return any(w.start is not None for w in self.words)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Transcript:
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["words"] = [Word(**w) for w in raw["words"]]
        return cls(**raw)


def words_from_text(text: str, start: float | None = None, end: float | None = None) -> list[Word]:
    """Слова из сплошного текста; время известно только для всего куска, поэтому точность грубая."""
    tokens = text.split()
    if start is None or end is None or not tokens:
        return [Word(t) for t in tokens]
    # Время распределяется пропорционально длине слов: этого хватает, чтобы найти место на слух.
    total = sum(len(t) + 1 for t in tokens)
    words, passed = [], 0
    for token in tokens:
        left = start + (end - start) * passed / total
        passed += len(token) + 1
        words.append(Word(token, round(left, 2), round(start + (end - start) * passed / total, 2)))
    return words
