"""OpenAI gpt-transcribe. Время слов сервис не возвращает: оно оценивается по границам кусков."""

from __future__ import annotations

import time
from pathlib import Path

import openai

from .. import audio
from ..errors import PolitError
from ..transcript import Transcript, Word, words_from_text
from .chunks import chunked
from .registry import Spec

# Предел сервиса — 25 МБ на файл. Короткие куски ещё и делают оценку времени точнее.
_CHUNK_SECONDS = 180


class OpenAITranscribe:
    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.client = openai.OpenAI(timeout=600)

    def transcribe(self, path: Path, language: str, terms: list[str]) -> Transcript:
        extra: dict = {"keywords": terms} if terms else {}
        started = time.monotonic()
        words: list[Word] = []
        with chunked(path, _CHUNK_SECONDS, ".flac") as parts:
            for part, span in parts:
                try:
                    with part.open("rb") as handle:
                        answer = self.client.audio.transcriptions.create(
                            model=self.spec.model,
                            file=handle,
                            languages=[language],
                            response_format="json",
                            **extra,
                        )
                except openai.APIStatusError as exc:
                    raise PolitError(
                        f"{self.spec.title}: сервис ответил ошибкой {exc.status_code}: {exc.message}"
                    ) from exc
                except openai.APIConnectionError as exc:
                    raise PolitError(f"{self.spec.title}: нет связи с сервисом") from exc
                words += words_from_text(answer.text, span.start, span.end)
        return Transcript(
            model=self.spec.key,
            words=words,
            audio_seconds=audio.duration(path),
            elapsed_seconds=time.monotonic() - started,
            meta={"terms": len(terms), "timings": "estimated"},
        )


def create(spec: Spec) -> OpenAITranscribe:
    return OpenAITranscribe(spec)
