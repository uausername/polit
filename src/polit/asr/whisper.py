"""Whisper и его дообученные версии через faster-whisper."""

from __future__ import annotations

import time
from pathlib import Path

from faster_whisper import WhisperModel

from .. import audio
from ..transcript import Transcript, Word
from .registry import Spec


class Whisper:
    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        # auto: видеокарта, если есть, и самая быстрая точность, которую она или процессор умеют.
        self.model = WhisperModel(spec.model, revision=spec.revision, device="auto", compute_type="auto")

    def transcribe(self, path: Path, language: str, terms: list[str]) -> Transcript:
        started = time.monotonic()
        segments, info = self.model.transcribe(
            str(path),
            language=language,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,  # на тишине и музыке Whisper склонен выдумывать текст
            condition_on_previous_text=False,  # иначе одна ошибка зацикливается на весь отрывок
            hotwords=", ".join(terms) or None,
        )
        words = [
            Word(w.word.strip(), round(w.start, 2), round(w.end, 2), round(w.probability, 4))
            for segment in segments
            for w in segment.words or []
            if w.word.strip()
        ]
        return Transcript(
            model=self.spec.key,
            words=words,
            audio_seconds=audio.duration(path),
            elapsed_seconds=time.monotonic() - started,
            meta={"language": info.language, "terms": len(terms)},
        )


def create(spec: Spec) -> Whisper:
    return Whisper(spec)
