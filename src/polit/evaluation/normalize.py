"""Приведение украинского текста к виду, в котором честно сравнивать слова.

Различия в регистре, пунктуации, форме апострофа, ударениях и записи чисел ошибкой
распознавания не считаются. Всё остальное, включая г/ґ и и/і, считается.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from num2words import num2words

APOSTROPHES = "'’ʼ‘`´′ʹ＇"
STRESS = "\u0301"
MARKS = frozenset(".,?!:;—…")

_APOSTROPHE = re.compile(f"[{re.escape(APOSTROPHES)}]")
_WORD = re.compile(r"\d+|[^\W\d_]+(?:'[^\W\d_]+)*")
_DASH = re.compile(r"(?<=\s)[-–−―]+(?=\s)|^[-–−―]+(?=\s)|[–—−―]")
_CYRILLIC = re.compile(r"[а-яіїєґ]", re.I)
# Латинские двойники, которые модели иногда вставляют внутрь кириллического слова.
_LOOKALIKE = str.maketrans("aceiopxyABCEHIKMOPTXY", "асеіорхуАВСЕНІКМОРТХУ")


@dataclass(frozen=True, slots=True)
class Token:
    """Нормализованное слово, его исходный вид и знаки препинания сразу после него."""

    norm: str
    raw: str
    marks: frozenset[str] = frozenset()


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace(STRESS, "").replace("\u00ad", "")
    text = _APOSTROPHE.sub("'", text)
    text = text.replace("...", "…")
    return _DASH.sub(" — ", text)


def tokenize(text: str) -> list[Token]:
    """Слова через дефис делятся: «будь-який» и «будь який» звучат одинаково."""
    text = clean(text)
    found = list(_WORD.finditer(text))
    tokens: list[Token] = []
    for i, match in enumerate(found):
        tail_end = found[i + 1].start() if i + 1 < len(found) else len(text)
        marks = frozenset(text[match.end() : tail_end]) & MARKS
        raw = match.group()
        spoken = _spoken(raw)
        tokens += [Token(w, raw) for w in spoken[:-1]]
        tokens.append(Token(spoken[-1], raw, marks))
    return tokens


def _spoken(raw: str) -> list[str]:
    if raw.isdigit():
        # Очень длинные «числа» — это не речь, а сбой; словами их не раскрываем.
        return num2words(int(raw), lang="uk").split() if len(raw) <= 12 else [raw]
    if _CYRILLIC.search(raw):
        raw = raw.translate(_LOOKALIKE)
    return [raw.lower()]


def words(text: str) -> list[str]:
    return [t.norm for t in tokenize(text)]
