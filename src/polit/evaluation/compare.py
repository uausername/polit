"""Страница слепого сравнения: звук, варианты под буквами и подсвеченные расхождения."""

from __future__ import annotations

import base64
import tempfile
from html import escape
from importlib import resources
from pathlib import Path

from .. import audio
from ..transcript import Transcript
from ..trial import Trial
from .metrics import align
from .normalize import words as normalize_words

_PAGE = resources.files(__package__).joinpath("compare.html")


def _disputed(transcripts: list[Transcript]) -> list[list[bool]]:
    """Для каждого слова каждого варианта: не согласно ли с ним большинство остальных."""
    # У слова с дефисом или числа несколько нормализованных частей, запоминаем их хозяина.
    flat: list[list[str]] = []
    owners: list[list[int]] = []
    for transcript in transcripts:
        norms, owner = [], []
        for i, word in enumerate(transcript.words):
            parts = normalize_words(word.text)
            norms += parts
            owner += [i] * len(parts)
        flat.append(norms)
        owners.append(owner)

    result = []
    for i, norms in enumerate(flat):
        against = [0] * len(norms)
        for j, other in enumerate(flat):
            if i != j:
                for k, same in enumerate(align(norms, other).correct):
                    against[k] += not same
        flags = [False] * len(transcripts[i].words)
        for k, count in enumerate(against):
            if count * 2 > len(flat) - 1:
                flags[owners[i][k]] = True
        result.append(flags)
    return result


def _paragraph(transcript: Transcript, disputed: list[bool]) -> str:
    out = []
    for word, flag in zip(transcript.words, disputed, strict=True):
        text = escape(word.text)
        if flag:
            text = f"<mark>{text}</mark>"
        out.append(f'<span data-t="{word.start:.2f}">{text}</span>' if word.start is not None else text)
    css = ' class="timed"' if transcript.has_timings else ""
    return f"<p{css}>{' '.join(out)}</p>"


def _embedded_audio(clip: Path) -> str:
    with tempfile.TemporaryDirectory(prefix="polit-") as folder:
        small = audio.cut(clip, Path(folder) / "clip.mp3", codec=("-b:a", "48k"))
        return base64.b64encode(small.read_bytes()).decode()


def build(trial: Trial) -> Path:
    sections = []
    for i, span in enumerate(trial.clips):
        transcripts = [trial.transcript(i, v) for v in trial.variants]
        articles = []
        for variant, transcript, flags in zip(
            trial.variants, transcripts, _disputed(transcripts), strict=True
        ):
            letter = trial.letters[variant]
            articles.append(
                f'<article><h3><label><input type="radio" name="clip{i}" value="{letter}"> '
                f"Вариант {letter}</label></h3>{_paragraph(transcript, flags)}</article>"
            )
        sections.append(
            f'<section><div class="player"><h2>Отрывок {i + 1}, с {audio.format_time(span.start)}</h2>'
            f'<audio controls preload="metadata" src="data:audio/mpeg;base64,'
            f'{_embedded_audio(trial.clip_path(i))}"></audio></div>'
            f'<div class="variants" lang="{escape(trial.language)}">{"".join(articles)}</div></section>'
        )
    page = trial.folder / "compare.html"
    html = _PAGE.read_text(encoding="utf-8")
    # Текст книги подставляется последним, чтобы случайные «%TITLE%» в нём остались текстом.
    html = html.replace("%COUNT%", str(len(trial.clips))).replace("%TITLE%", escape(trial.title))
    page.write_text(html.replace("%CLIPS%", "\n".join(sections)), encoding="utf-8")
    return page
