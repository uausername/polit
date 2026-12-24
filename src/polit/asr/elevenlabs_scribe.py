"""ElevenLabs Scribe."""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

from elevenlabs.client import ElevenLabs
from elevenlabs.core.api_error import ApiError

from .. import audio
from ..errors import PolitError
from ..transcript import Transcript, Word
from .registry import Spec

_FORBIDDEN = re.compile(r"[<>{}\[\]\\]")


def fit_terms(terms: list[str], limit: int = 1000) -> list[str]:
    """Ограничения сервиса: до 1000 терминов, до 50 символов и 5 слов в каждом."""
    clean = dict.fromkeys(_FORBIDDEN.sub("", t).strip() for t in terms)
    return [t for t in clean if t and len(t) <= 50 and len(t.split()) <= 5][:limit]


class Scribe:
    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.client = ElevenLabs(timeout=1800)

    def transcribe(self, path: Path, language: str, terms: list[str]) -> Transcript:
        extra: dict = {"keyterms": fitted} if (fitted := fit_terms(terms)) else {}
        started = time.monotonic()
        try:
            with path.open("rb") as handle:
                answer = self.client.speech_to_text.convert(
                    model_id=self.spec.model,
                    file=(path.name, handle),
                    language_code=language,
                    timestamps_granularity="word",
                    tag_audio_events=False,
                    numbers_format="words",  # в прозе числа читают и пишут словами
                    temperature=0,
                    **extra,
                )
        except ApiError as exc:
            raise PolitError(
                f"{self.spec.title}: сервис ответил ошибкой {exc.status_code}: {exc.body}"
            ) from exc
        words = [
            Word(w.text.strip(), w.start, w.end, round(math.exp(min(0.0, w.logprob)), 4))
            for w in answer.words
            if w.type == "word" and w.text.strip()
        ]
        return Transcript(
            model=self.spec.key,
            words=words,
            audio_seconds=audio.duration(path),
            elapsed_seconds=time.monotonic() - started,
            meta={"language": answer.language_code, "terms": len(fitted)},
        )


def create(spec: Spec) -> Scribe:
    return Scribe(spec)
