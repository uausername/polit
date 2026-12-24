"""Подготовка звука через ffmpeg: длительность, отрывки, нарезка по паузам."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .errors import PolitError

SAMPLE_RATE = 16_000


@dataclass(frozen=True, slots=True)
class Span:
    start: float
    end: float

    @property
    def length(self) -> float:
        return self.end - self.start


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    if shutil.which(args[0]) is None:
        raise PolitError(
            f"Не найдена программа {args[0]}. Установите ffmpeg: https://ffmpeg.org/download.html"
        )
    done = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        tail = done.stderr.strip().splitlines()[-1:] or ["без пояснения"]
        raise PolitError(f"{args[0]} не справился с файлом: {tail[0]}")
    return done


def duration(path: Path) -> float:
    out = _run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    ).stdout.strip()
    try:
        return float(out)
    except ValueError as exc:
        raise PolitError(f"Не удалось определить длительность файла {path.name}") from exc


def cut(source: Path, target: Path, span: Span | None = None, codec: tuple[str, ...] = ()) -> Path:
    """Вырезает отрезок в моно 16 кГц; формат определяется расширением target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-v", "error", "-y"]
    if span:
        args += ["-ss", f"{span.start:.3f}", "-t", f"{span.length:.3f}"]
    args += ["-i", str(source), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), *codec, str(target)]
    _run(args)
    return target


def silences(path: Path, noise_db: int = -35, min_length: float = 0.3) -> list[Span]:
    log = _run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path)]
        + ["-af", f"silencedetect=noise={noise_db}dB:d={min_length}", "-f", "null", "-"]
    ).stderr
    starts = [max(0.0, float(x)) for x in re.findall(r"silence_start: (-?[\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?[\d.]+)", log)]
    return [Span(a, b) for a, b in zip(starts, ends, strict=False)]


def split_points(total: float, pauses: list[Span], max_length: float) -> list[Span]:
    """Делит запись на куски не длиннее max_length, по возможности в середине самой длинной паузы.

    Ищем паузу во второй половине допустимого окна. Если её нет, режем ровно по пределу:
    слово на границе может пострадать, зато модель не получит слишком длинный кусок.
    """
    spans, start = [], 0.0
    while total - start > max_length:
        window = [p for p in pauses if start + max_length / 2 <= (p.start + p.end) / 2 <= start + max_length]
        if window:
            best = max(window, key=lambda p: p.length)
            end = (best.start + best.end) / 2
        else:
            end = start + max_length
        spans.append(Span(start, end))
        start = end
    if total - start > 0.05:
        spans.append(Span(start, total))
    return spans


def split_on_pauses(path: Path, max_length: float) -> list[Span]:
    total = duration(path)
    if total <= max_length:
        return [Span(0.0, total)]
    return split_points(total, silences(path), max_length)


def parse_time(value: str) -> float:
    """«90», «1:30» или «1:02:03» → секунды."""
    parts = value.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise PolitError(f"Не понимаю время «{value}». Пример: 1:02:03")
    try:
        seconds = 0.0
        for part in parts:
            seconds = seconds * 60 + float(part)
    except ValueError as exc:
        raise PolitError(f"Не понимаю время «{value}». Пример: 1:02:03") from exc
    return seconds


def format_time(seconds: float) -> str:
    whole = int(seconds)
    hours, minutes, secs = whole // 3600, whole % 3600 // 60, whole % 60
    return f"{hours}:{minutes:02}:{secs:02}" if hours else f"{minutes}:{secs:02}"
