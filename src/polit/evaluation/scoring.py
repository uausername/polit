"""Таблица сравнения моделей с точным текстом книги."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from .. import asr
from ..errors import PolitError
from ..trial import TERMS_SUFFIX, Trial
from .metrics import Report, evaluate
from .reference import Book

# Ниже этой доли совпавших слов отрывок и книга, скорее всего, разные тексты или переводы.
_SAME_TEXT = 0.6


@dataclass(slots=True)
class Score:
    variant: str
    report: Report
    speed: float  # во сколько раз быстрее звучания
    usd_per_hour: float | None


def score(trial: Trial, book: Book) -> list[Score]:
    if not trial.variants:
        raise PolitError("В этом пробном запуске нет ни одного ответа модели")
    excerpts = []
    for i in range(len(trial.clips)):
        heard = [trial.transcript(i, v).text for v in trial.variants]
        span = book.locate(heard)
        if span is None:
            raise PolitError(f"Отрывок {i + 1} не найден в тексте книги. Это точно тот же перевод?")
        excerpts.append(book.excerpt(*span))
    reference = "\n".join(excerpts)
    (trial.folder / "reference.txt").write_text(reference, encoding="utf-8")

    scores = []
    for variant in trial.variants:
        parts = [trial.transcript(i, variant) for i in range(len(trial.clips))]
        spec = asr.get(variant.removesuffix(TERMS_SUFFIX))
        scores.append(
            Score(
                variant=variant,
                report=evaluate(reference, "\n".join(p.text for p in parts)),
                speed=sum(p.audio_seconds for p in parts) / max(0.01, sum(p.elapsed_seconds for p in parts)),
                usd_per_hour=spec.usd_per_hour,
            )
        )
    scores.sort(key=lambda s: s.report.wer)
    if scores[0].report.wer > 1 - _SAME_TEXT:
        raise PolitError(
            "Даже у лучшей модели с книгой не совпало больше 40% слов. Похоже, это другой перевод: "
            "для подсчёта ошибок нужен текст именно того перевода, который звучит."
        )
    (trial.folder / "scores.json").write_text(
        json.dumps([asdict(s) for s in scores], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return scores


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%".replace(".", ",")


def markdown(scores: list[Score]) -> str:
    lines = [
        "| Модель | Ошибки в словах | 95%-й интервал | Ошибки в символах | Редкие слова верно "
        "| Имена верно | Пунктуация F1 | Выдумано / пропущено подряд | Скорость | $/час |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in scores:
        r = s.report
        price = "свой компьютер" if s.usd_per_hour is None else f"{s.usd_per_hour:.2f}".replace(".", ",")
        lines.append(
            f"| {s.variant} | {_percent(r.wer)} | {_percent(r.wer_low)} – {_percent(r.wer_high)} "
            f"| {_percent(r.cer)} | {_percent(r.rare_accuracy)} из {r.rare_total} "
            f"| {_percent(r.names_accuracy)} из {r.names_total} | {_percent(r.punctuation_f1)} "
            f"| {r.invented_words} / {r.skipped_words} | ×{s.speed:.1f} | {price} |"
        )
    return "\n".join(lines)
