"""Эталон: чтение книги и поиск в ней места, которое звучит в отрывке."""

from __future__ import annotations

import re
import statistics
import zipfile
from collections import Counter, defaultdict
from html import unescape
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

from ..errors import PolitError
from .metrics import align
from .normalize import Token, tokenize

_NGRAM = 4
_ANCHOR = 3  # столько верных слов подряд считаем надёжной границей


class _Text(HTMLParser):
    _BLOCKS = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "title", "v", "subtitle"}
    _SKIPPED = {"script", "style", "head", "binary", "description"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIPPED:
            self._hidden += 1
        elif tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIPPED:
            self._hidden = max(0, self._hidden - 1)
        elif tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._hidden:
            self.parts.append(data)


def _strip_markup(markup: str) -> str:
    parser = _Text()
    parser.feed(markup)
    parser.close()
    lines = (re.sub(r"\s+", " ", line).strip() for line in "".join(parser.parts).split("\n"))
    return "\n".join(line for line in lines if line)


def _decode(raw: bytes) -> str:
    declared = re.search(rb'encoding=["\']([\w-]+)', raw[:200])
    for encoding in ([declared.group(1).decode()] if declared else []) + ["utf-8-sig", "cp1251"]:
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    raise PolitError("Не удалось определить кодировку текста")


def _read_epub(path: Path) -> str:
    with zipfile.ZipFile(path) as book:
        container = _decode(book.read("META-INF/container.xml"))
        root = re.search(r'full-path="([^"]+)"', container)
        if not root:
            raise PolitError(f"{path.name}: повреждённый EPUB, не найдено описание книги")
        opf_path = unescape(root.group(1))
        opf = _decode(book.read(opf_path))
        items = {}
        for tag in re.findall(r"<(?:\w+:)?item\s[^>]*>", opf):
            attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', tag))
            if "id" in attrs and "href" in attrs:
                items[attrs["id"]] = unquote(unescape(attrs["href"]))
        folder = PurePosixPath(opf_path).parent
        available = set(book.namelist())
        texts = []
        for ref in re.findall(r'<(?:\w+:)?itemref\s[^>]*?idref="([^"]+)"', opf):
            name = str(folder / items[ref]) if ref in items else ""
            if name in available:
                texts.append(_strip_markup(_decode(book.read(name))))
    return "\n".join(texts)


def read_book(path: Path) -> str:
    if not path.is_file():
        raise PolitError(f"Файл не найден: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".epub":
            text = _read_epub(path)
        elif suffix in {".fb2", ".html", ".htm", ".xhtml"}:
            text = _strip_markup(_decode(path.read_bytes()))
        elif suffix in {".txt", ".md"}:
            text = _decode(path.read_bytes())
        else:
            raise PolitError(f"{path.name}: этот формат не поддерживается, нужен EPUB, FB2, HTML или TXT")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise PolitError(f"{path.name}: повреждённый EPUB") from exc
    if not text.strip():
        raise PolitError(f"{path.name}: в файле нет текста")
    return text


class Book:
    """Книга, в которой можно быстро искать услышанный отрывок."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens: list[Token] = tokenize(text)
        self._norm = [t.norm for t in self.tokens]
        self._index: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for i in range(len(self._norm) - _NGRAM + 1):
            self._index[tuple(self._norm[i : i + _NGRAM])].append(i)

    def locate(self, transcripts: list[str]) -> tuple[int, int] | None:
        """Границы отрывка в словах книги.

        Эталон должен быть один для всех моделей, поэтому берём медиану их границ:
        модель, пропустившая начало, не сможет выгодно укоротить эталон для себя.
        """
        found = [span for text in transcripts if (span := self._locate_one([t.norm for t in tokenize(text)]))]
        if not found:
            return None
        return (
            int(statistics.median_low([a for a, _ in found])),
            int(statistics.median_high([b for _, b in found])),
        )

    def _locate_one(self, heard: list[str]) -> tuple[int, int] | None:
        # Каждое совпавшее четырёхсловие голосует за сдвиг; сдвиги группируем с запасом на вставки.
        bucket = max(50, len(heard) // 5)
        votes: Counter[int] = Counter()
        for i in range(len(heard) - _NGRAM + 1):
            for position in self._index.get(tuple(heard[i : i + _NGRAM]), ()):
                votes[(position - i) // bucket] += 1
        if not votes:
            return None
        best, _ = max(votes.items(), key=lambda kv: votes[kv[0]] + votes[kv[0] + 1])
        left = max(0, best * bucket - bucket)
        right = min(len(self._norm), (best + 2) * bucket + len(heard) + bucket)
        a = align(self._norm[left:right], heard)
        solid = [
            i
            for i in range(len(a.correct) - _ANCHOR + 1)
            if all(a.correct[i : i + _ANCHOR])
            and a.pairs[i + _ANCHOR - 1] - a.pairs[i] == _ANCHOR - 1  # слова идут подряд и в речи
        ]
        if not solid:
            return None
        first, last = solid[0], solid[-1] + _ANCHOR - 1
        # Слова, расслышанные неверно на самых краях, тоже принадлежат отрывку.
        start = max(0, left + first - a.pairs[first])
        end = min(len(self._norm), left + last + (len(heard) - a.pairs[last]))
        return start, end

    def excerpt(self, start: int, end: int) -> str:
        """Текст отрывка с пунктуацией, собранный из исходных слов."""
        return render(self.tokens[start:end])


def render(tokens: list[Token]) -> str:
    out = []
    previous: Token | None = None
    for token in tokens:
        # Число раскрыто в несколько слов: исходная запись нужна один раз.
        if previous is not None and token.raw.isdigit() and token.raw == previous.raw and not previous.marks:
            out.pop()
        marks = "".join(m for m in ".,?!:;…" if m in token.marks) + (" —" if "—" in token.marks else "")
        out.append(token.raw + marks)
        previous = token
    return " ".join(out)
