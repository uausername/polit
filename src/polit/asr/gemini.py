"""Google Gemini Transcribe.

Точное время слов не запрашиваем: по документации Google оно может ухудшить распознавание.
Место в записи оценивается по границам кусков.
"""

from __future__ import annotations

import time
from pathlib import Path

from google import genai
from google.genai import errors, types

from .. import audio
from ..errors import PolitError
from ..transcript import Transcript, Word, words_from_text
from .chunks import chunked
from .registry import Spec

# Кусок FLAC такой длины заведомо меньше предела на вложение в запрос (20 МБ).
_CHUNK_SECONDS = 300
_MAX_TERMS = 1000


class Gemini:
    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.client = genai.Client(http_options=types.HttpOptions(timeout=600_000))

    def transcribe(self, path: Path, language: str, terms: list[str]) -> Transcript:
        config = types.GenerateContentConfig(
            audio_transcription_config=types.AudioTranscriptionConfig(
                language_codes=[language],
                custom_vocabulary=terms[:_MAX_TERMS] or None,
            )
        )
        started = time.monotonic()
        words: list[Word] = []
        with chunked(path, _CHUNK_SECONDS, ".flac") as parts:
            for part, span in parts:
                try:
                    answer = self.client.models.generate_content(
                        model=self.spec.model,
                        contents=[types.Part.from_bytes(data=part.read_bytes(), mime_type="audio/flac")],
                        config=config,
                    )
                except errors.APIError as exc:
                    raise PolitError(
                        f"{self.spec.title}: сервис ответил ошибкой {exc.code}: {exc.message}"
                    ) from exc
                words += words_from_text(_text(answer), span.start, span.end)
        return Transcript(
            model=self.spec.key,
            words=words,
            audio_seconds=audio.duration(path),
            elapsed_seconds=time.monotonic() - started,
            meta={"terms": min(len(terms), _MAX_TERMS), "timings": "estimated"},
        )


def _text(answer: types.GenerateContentResponse) -> str:
    parts = [p for c in answer.candidates or [] if c.content for p in c.content.parts or []]
    return " ".join(
        p.audio_transcription.text if p.audio_transcription and p.audio_transcription.text else p.text or ""
        for p in parts
    )


def create(spec: Spec) -> Gemini:
    return Gemini(spec)
