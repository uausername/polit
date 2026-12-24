"""Обход длинной записи по кускам для моделей, которые не принимают её целиком."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .. import audio
from ..audio import Span


@contextmanager
def chunked(source: Path, max_length: float, suffix: str) -> Iterator[Iterator[tuple[Path, Span]]]:
    """Куски, разрезанные по паузам; временные файлы удаляются при выходе."""
    with tempfile.TemporaryDirectory(prefix="polit-") as folder:

        def walk() -> Iterator[tuple[Path, Span]]:
            for i, span in enumerate(audio.split_on_pauses(source, max_length)):
                yield audio.cut(source, Path(folder) / f"{i:05}{suffix}", span), span

        yield walk()
