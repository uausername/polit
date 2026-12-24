"""Что известно о слове: есть ли оно в словаре и насколько редкое."""

from __future__ import annotations

import re
from functools import lru_cache

import pymorphy3
from wordfreq import zipf_frequency

# Шкала Zipf: 3 ≈ одно употребление на миллион слов. Ниже порога слово считаем редким.
RARE_BELOW = 2.5
_NOT_UKRAINIAN = re.compile(r"[ыэъё]")


@lru_cache(maxsize=1)
def _morph() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer(lang="uk")


@lru_cache(maxsize=200_000)
def is_known(word: str) -> bool:
    return _morph().word_is_known(word)


@lru_cache(maxsize=200_000)
def is_rare(word: str) -> bool:
    """Редкой должна быть и сама форма, и начальная: «обрієм» не редкое, раз «обрій» обычное."""
    if len(word) < 3:
        return False
    if zipf_frequency(word, "uk") >= RARE_BELOW:
        return False
    return all(zipf_frequency(p.normal_form, "uk") < RARE_BELOW for p in _morph().parse(word)[:3])


def has_foreign_letters(word: str) -> bool:
    return bool(_NOT_UKRAINIAN.search(word))
