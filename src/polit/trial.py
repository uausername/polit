"""Пробный запуск: одни и те же отрывки распознаются несколькими моделями."""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import asr, audio
from .audio import Span
from .errors import PolitError
from .fetch import Source
from .transcript import Transcript

LETTERS = "АБВГДЕЖЗИКЛМНПРСТ"
TERMS_SUFFIX = "+terms"
_SNAP_SECONDS = 8.0


@dataclass(slots=True)
class Trial:
    """Папка с отрывками и ответами моделей; всё, что посчитано, повторно не запускается."""

    folder: Path
    title: str
    language: str
    clips: list[Span]
    letters: dict[str, str] = field(default_factory=dict)  # вариант → буква на странице сравнения

    @property
    def variants(self) -> list[str]:
        return sorted(self.letters, key=self.letters.__getitem__)

    def clip_path(self, clip: int) -> Path:
        return self.folder / f"clip-{clip + 1:02}.flac"

    def transcript_path(self, clip: int, variant: str) -> Path:
        return self.folder / f"clip-{clip + 1:02}.{variant}.json"

    def transcript(self, clip: int, variant: str) -> Transcript:
        return Transcript.load(self.transcript_path(clip, variant))

    def save(self) -> None:
        card = {
            "title": self.title,
            "language": self.language,
            "clips": [[c.start, c.end] for c in self.clips],
            "letters": self.letters,
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "trial.json").write_text(
            json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    @classmethod
    def load(cls, folder: Path) -> Trial:
        card = folder / "trial.json"
        if not card.is_file():
            raise PolitError(f"В папке {folder} нет пробного запуска")
        raw = json.loads(card.read_text(encoding="utf-8"))
        raw["clips"] = [Span(*c) for c in raw["clips"]]
        return cls(folder=folder, **raw)


def default_clips(total: float, count: int = 3, length: float = 180.0) -> list[Span]:
    """Отрывки из разных частей записи; начало и конец пропускаем: там заставки и титры."""
    if total <= count * length * 1.5:
        return [Span(0.0, min(total, count * length))]
    centres = [total * (i + 1) / (count + 1) for i in range(count)]
    return [Span(c - length / 2, c + length / 2) for c in centres]


def parse_clip(value: str, total: float) -> Span:
    """«12:30+10:00» — десять минут, начиная с 12:30."""
    start_text, plus, length_text = value.partition("+")
    if not plus:
        raise PolitError(f"Не понимаю отрывок «{value}». Пример: 12:30+10:00")
    start, length = audio.parse_time(start_text), audio.parse_time(length_text)
    if start >= total or length <= 0:
        raise PolitError(f"Отрывок «{value}» выходит за пределы записи: её длина {audio.format_time(total)}")
    return Span(start, min(total, start + length))


def _snap(source: Path, moment: float, total: float) -> float:
    """Сдвигает границу в ближайшую заметную паузу, чтобы не разрезать слово."""
    if moment <= 0 or moment >= total:
        return min(max(moment, 0.0), total)
    window = Span(max(0.0, moment - _SNAP_SECONDS), min(total, moment + _SNAP_SECONDS))
    with tempfile.TemporaryDirectory(prefix="polit-") as folder:
        pauses = audio.silences(audio.cut(source, Path(folder) / "window.wav", window))
    if not pauses:
        return moment
    best = max(pauses, key=lambda p: p.length)
    return window.start + (best.start + best.end) / 2


def prepare(source: Source, clips: list[Span], language: str, runs: Path) -> Trial:
    signature = json.dumps([[round(c.start, 1), round(c.end, 1)] for c in clips] + [language])
    folder = runs / f"{source.id}-{hashlib.sha256(signature.encode()).hexdigest()[:6]}"
    if (folder / "trial.json").is_file():
        return Trial.load(folder)
    snapped = [
        Span(_snap(source.path, c.start, source.duration), _snap(source.path, c.end, source.duration))
        for c in clips
    ]
    trial = Trial(folder=folder, title=source.title, language=language, clips=snapped)
    for i, span in enumerate(snapped):
        audio.cut(source.path, trial.clip_path(i), span)
    trial.save()
    return trial


def plan_variants(keys: list[str], terms: list[str]) -> list[str]:
    """Со словарём модель запускается дважды, чтобы было видно, помогает ли он."""
    variants = []
    for key in keys:
        variants.append(key)
        if terms and asr.get(key).accepts_terms:
            variants.append(key + TERMS_SUFFIX)
    return variants


def run(trial: Trial, variants: list[str], terms: list[str], report: Callable[[str], None]) -> list[str]:
    """Запускает недостающее и возвращает варианты, которые удалось посчитать целиком.

    Сбой одной модели не отменяет остальные: причина показывается, вариант пропускается.
    """
    ready, loaded = [], {}
    for variant in variants:
        spec = asr.get(variant.removesuffix(TERMS_SUFFIX))
        title = spec.title + (" со словарём" if variant.endswith(TERMS_SUFFIX) else "")
        missing = [i for i in range(len(trial.clips)) if not trial.transcript_path(i, variant).is_file()]
        try:
            if missing and spec.key not in loaded:
                loaded.clear()  # локальные модели занимают гигабайты, вместе держать их незачем
                loaded[spec.key] = spec.load()
            for i in missing:
                report(f"{title}: отрывок {i + 1} из {len(trial.clips)}")
                answer = loaded[spec.key].transcribe(
                    trial.clip_path(i), trial.language, terms if variant.endswith(TERMS_SUFFIX) else []
                )
                if not answer.words:
                    raise PolitError(f"{title}: модель вернула пустой текст")
                answer.model = variant
                answer.save(trial.transcript_path(i, variant))
        except PolitError as exc:
            report(f"Пропускаю. {exc}")
        except Exception as exc:  # noqa: BLE001 — чужой код: загрузка весов, сеть, нехватка памяти
            report(f"Пропускаю {title}: {type(exc).__name__}: {exc}")
        else:
            ready.append(variant)
    _assign_letters(trial, ready)
    trial.save()
    return ready


def _assign_letters(trial: Trial, variants: list[str]) -> None:
    """Буквы раздаются случайно и потом не меняются, даже если моделей стало больше."""
    fresh = [v for v in variants if v not in trial.letters]
    if len(trial.letters) + len(fresh) > len(LETTERS):
        raise PolitError(f"На одной странице помещается не больше {len(LETTERS)} вариантов")
    if not trial.letters:
        free = list(LETTERS[: len(fresh)])
    else:
        used = set(trial.letters.values())
        free = [letter for letter in LETTERS if letter not in used][: len(fresh)]
    random.shuffle(free)
    trial.letters.update(zip(fresh, free, strict=True))
